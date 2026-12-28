# Cloudflare media relay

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
