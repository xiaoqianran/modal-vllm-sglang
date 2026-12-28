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
next concurrency per media type for 30 minutes. The first attempt gets 1.25 s,
plus 5 s if headers already arrived, before racing the other route. Duplicate
traffic is possible. Concurrency starts at 8 (capped by block count), halves
on retry or under 1 MiB/s, doubles above 3 MiB/s, bounded at 1 and 16.
The limits apply to the next file. Other downloaders remain at SDK defaults.
Check manifest_ms, headers_ms (earliest verified response headers from start),
first_chunk_seconds (first full block after manifest), total_ms, cache_hits,
cache_misses, edge and server_timing. Existing SHA-256 and resume checks remain.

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
