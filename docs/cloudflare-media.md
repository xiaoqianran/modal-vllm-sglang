# Cloudflare media relay

Since modal-benchmark 1.6.0, the client uses its shared verified transfer engine.
Only the explicit relay endpoint, profile, eligibility and credential callbacks
remain in runtime/utils/volume_download.py. Existing opt-ins and cache behavior
are unchanged; the private HTTP content route is still a streaming fallback.

The PC2 client has opted into automatic routing. On another trusted downloader
set MODAL_MEDIA_TRANSPORT=auto or create ~/.config/modal-vllm-sglang/enable-media-relay.
Without either, downloads stay direct. Set MODAL_MEDIA_TRANSPORT=direct to opt out,
or cloudflare for relay first with direct fallback on error or timeout.

Only verified image, video and audio outputs under /inference/model-results/
use this path. The Modal SDK still obtains block URLs. Each short-lived block
capability is sent in a POST body to https://modal-media.202820.xyz/block.
Only opt in if you trust that domain and its Cloudflare account with the media.
The Worker accepts only the fixed Modal block origin. Do not log bodies, URLs
of subrequests, or enable public CDN caching. No Modal account keys are forwarded.

Deploy cloudflare/media-blocks.js as the classic Worker modal-media-blocks.
Keep the custom domain and disable request tracing with body capture.
Use placement hostname clobber.modal-storage.com. Bind MEDIA to private R2
bucket modal-media-cache-1229 with one-day expiry and AUTH_SHA256 to the lowercase
SHA-256 hex of the client's random 64-hex-character bearer key (no newline).
Keep that key in ~/.config/modal-vllm-sglang/relay-cache.key with user-only ACLs.
Without a key, relay requests remain uncached. For authenticated clients the Worker
streams each miss and asynchronously copies it to R2 using waitUntil. This is
on-demand caching, not an upload at generation time. Modal stays authoritative.
A late or failed write can cause another miss. Cached content is addressed by
file SHA-256 and block number. Never publish the key or log request bodies.

Auto mode reuses the Modal SDK session. It remembers the winning route and
next concurrency per media type for 30 minutes. The first attempt gets 1.25 s.
After headers, single-block files keep their five-second grace period.
For multi-block files wait 0.5 s and give blocks at least 65% received
one additional second before racing the other route. First verified body wins.
The losing task is cancelled immediately. After 50 ms its cleanup is tracked
asynchronously so a slow proxy connection close cannot block file publication. Duplicate
traffic is possible. Concurrency starts at 8 (capped by block count), halves
on retry or under 1 MiB/s, doubles above 3 MiB/s, bounded at 1 and 16.
The limits apply to the next file. Other downloaders remain at SDK defaults.
Check manifest_ms, headers_ms (earliest verified response headers from start),
first_chunk_seconds (first full block after manifest), total_ms, cache_hits,
cache_misses, edge and server_timing. last_verified_ms is the last observed body verification time from start;
subtract it from total_ms to flag a long finalization delay. slowest_blocks
lists up to three responses by body time, including route and zero-based
index. Times include local scheduling; these metrics alone do not prove
packet loss. Existing SHA-256 and resume checks remain.

## PC2 field test, 2026-12-29

Same PNG (2,822,107 bytes) and 4K MP4 (42,018,714 bytes). Fresh local targets,
verified SHA-256. Interleaved new/old/old/new/new/old in one process, using
77411e2 client as control against the same Worker. New requests had warm R2.
Times include manifest and file verification. Small sample, not an SLA.

|Client|PNG seconds|MP4 seconds|
|---|---|---|
|Old|2.297, 2.938, 16.234|7.844, 7.515, 10.500|
|New|5.875, 2.016, 2.391|21.781, 4.765, 3.187|

Original default Worker before changes: PNG 2.922/16.156 s, MP4 5.688/19.234 s.
Uncached placement comparison (PNG seconds, concurrent requests):
default 4.390/2.625/1.953, hostname 4.734/1.937/2.078,
AWS east 6.203/2.156/2.093, smart 4.156/HTTP 500/2.203.

## PC2 stability retest against 44b9563

Two passes with reversed order, fresh local destinations, same verified
2,822,107-byte PNG and 42,018,714-byte MP4, warm private R2. Wall seconds
including manifest and file publication. No Argo or system proxy changes.

|Version|PNG seconds|MP4 seconds|
|---|---|---|
|Control A|4.157, 0.719, 0.687, 0.766, 0.719|21.969, 3.437, 1.907, 1.797, 2.313|
|Candidate A|2.156, 1.656, 0.781, 1.094, 1.141|4.891, 2.188, 1.922, 1.781, 2.313|
|Control B|2.062, 1.625, 0.718, 0.984, 1.391|3.594, 4.000, 2.782, 2.484, 3.406|
|Final B|7.235, 0.781, 0.891, 0.688, 0.734|7.156, 2.969, 2.391, 3.109, 2.328|

Multi-block policy identical in A and B. Final B restores the old single-block
grace after mixed image results. Each pass starts with a cold client on one
side. No stable image speedup established. Control A's slowest video finished
reading all six verified blocks by 8.652 s, leaving 13.317 s of tail latency.
The timing alone does not identify which part of cleanup or local I/O stalled.
The multi-block median fell from 3.094 to 2.360 s. Only two of ten new runs
exceeded 20 decimal MB/s. Hot cache tests cannot predict cold origin performance.

## Large-video range recovery

The private Worker accepts one bounded Range on an authenticated POST /block.
Offsets refer to the cached Modal block, not the whole movie. A miss returns
409; it never attempts to cache a partial response. The client requires 206,
the exact Content-Range, length, and a matching full-block SHA-256 after
joining the saved prefix and suffix. Range is only a rescue path on cached
multi-block transfers. Cache misses, missing digests, and range failures
retain ordinary transfer and retry paths. Deploy the Worker first.

The scheduler replaces each completed download immediately without waiting
for a whole batch. At most two windows can be outstanding for ordered hashing.
Per file, up to six extra requests fetch missing suffixes in 2 MiB slices.
A streaming block with over 20% received or saturated range slots gets
one more second before range recovery. Published files still require the
original SHA-256. range_stats counts requests, completed rescues, fallback
attempts and bytes of retained prefix. Parallel attempts can add traffic.

For files larger than eight blocks, only two backup blocks may run at once.
This also bounds duplicate full transfers when route history prefers direct.
The SDK proxy and TLS settings still apply. No Argo or global network changes.

### Field notes (PC2)

Source: 215,049,011-byte ProRes MOV transcoded from an existing five-second
3840x2160 FlashVSR clip with AAC. No padding or looping. Each transfer used a
new output directory, the same source SHA-256 and 26 Modal block references.
The initial cache fill was 10.938 s. A direct R2 byte check at offsets
1048576-2097151 returned 206 and matched the local file byte for byte.
Early uncapped range trials reached 34.585 MB/s but duplicated work.
Treat them separately from the final limited-backup tests. The trial network
later slowed substantially. WLAN bytes include unrelated applications.

PC2 opts into an IPv4 pool for the fixed Cloudflare relay on large files via
~/.config/modal-vllm-sglang/native-r2. Only use this on networks where direct
HTTPS is allowed. Remove the marker to use SDK networking on the next download.
The pool has a 24-connection cap, 60-second keepalive and SDK TLS trust settings.
The SDK continues handling the manifest and direct fallback. With native mode
enabled, Cloudflare gets first attempt on large files regardless of route history.

Measured on the same 215 MB clip during congestion, using the SDK transport:
control f1f2157 elapsed 62.938, 62.953, 62.906 s; dynamic scheduling with
limited backups elapsed 42.172, 39.140, 39.140 s. All six favored direct.
In a separate full-range diagnostic (103 slices, concurrency 16, warm R2,
without manifest or disk writes), native IPv4 / SDK / native IPv4 achieved
22.563 / 6.202 / 20.361 decimal MB/s. All hashes matched. These sequential
tests isolate a path difference, not a specific ISP or proxy rate limit.

Final PC2 client with native relay, warm R2 and fresh local files (including
manifest, transfer, hash and disk publication): 11.750, 7.547, 9.047, 8.531,
9.266 seconds or 18.302, 28.495, 23.770, 25.208, 23.208 MB/s. The first
connection missed 20 MB/s. Range completed eight slow blocks in five runs.
No sustained 50 MB/s result. The separate runs were not simultaneous.

## Cold connection and IP-family test on PC2

For opted-in large media, two IPv4 and two IPv6 Cloudflare trace GETs overlap
the Modal manifest at most once per minute per process. They send no credentials.
The response is discarded. IPv6 must beat the IPv4 sample by a factor of 1.15
to be preferred. Unfinished probes are cancelled when the manifest arrives.
This compares connection setup, not sustained goodput. A native request still
uses OS routing, so it may traverse a VPN. In this run Cloudflare reported CN
for native IPv4 and US for SDK proxy egress. Both traces reached LAX.
Modal routing_region does not change this path.

Three fresh processes, each followed by a second download in the same process.
215,049,011-byte ProRes video, R2 already populated, new destination and SHA-256
verification each time. Seconds below include the manifest and local publication.

|Client|Cold seconds|Warm seconds|Cold first verified response headers (ms)|
|---|---|---|---|
|dc08f4a|10.172, 10.266, 9.828|6.844, 9.282, 9.469|3301, 3142, 2451|
|Four probes|9.437, 9.625, 13.406|7.062, 8.531, 10.750|2117, 2243, 2152|

These are sequential samples, not an SLA. The slowest run regressed.
Neither 12 probes nor 24 concurrent blocks gave consistent gains.


## Optional private whole-object HTTP delivery

The existing block relay and SDK default are unchanged. The private tasks app
can optionally register one scale-to-zero CPU function for **original bytes**.
This is separate from the shared block cache and the HF V3 archive policy.
No first request waits for object preparation, and GET /delivery never queues
work. POST /v1/tasks/{id}/prepare-r2 explicitly asks to prepare a completed
result (up to 2 GiB). It returns promptly with a state and the old authenticated
/content fallback. Poll GET /delivery: only a verified ready receipt with a
matching current object length and ETag yields a five-minute, single-object
signed GET URL. Never forward Modal proxy credentials to that external URL.
Unknown, expired, missing, corrupt or unavailable objects retain /content.

Deployment is disabled unless all separately approved settings are supplied:

- R2_DELIVERY_ENABLED=1
- R2_DELIVERY_BUCKET=<dedicated private original-object bucket, not block cache>
- R2_DELIVERY_ENDPOINT=https://<32 hex account id>.r2.cloudflarestorage.com
- R2_DELIVERY_READER_SECRET and R2_DELIVERY_WRITER_SECRET: Modal Secret names
  containing AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY. Separate reader and
  writer credentials are recommended for least privilege. To deliberately use
  one bucket-scoped read/write credential, set both names to the same existing
  Secret (for example, cloudflare-r2). Both processes then hold its permissions.
  The writer needs listing, multipart operations and verified readback; neither
  needs account-wide privileges. Both use the fixed S3 endpoint, never caller-
  provided URLs.

The operator must independently verify the bucket has public access disabled,
set object/unfinished multipart expiry and validate provider behavior before
enabling production. No bucket or Worker is created or reconfigured by this
code. No cron or continuously warm container is registered. The worker reads
only a committed task receipt and read-only source Volume, uses one serialized
CPU pool (600s timeout), and validates the whole original during upload and
separate readback before publishing its internal receipt. Content-addressed
object reuse and 900s queue leases suppress repeat preparation; an ambiguous
submission is not automatically retried. A later explicit request may renew
an expired lease. The existing GPU task never waits for or runs this copy.
Provider-specific Range support is not advertised until it has been validated.
Modal proxy auth is the existing single trusted workspace boundary, not
additional multi-tenant isolation.
