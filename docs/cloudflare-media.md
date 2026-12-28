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
of subrequests, or cache private results. No Modal account keys are forwarded.

Deploy cloudflare/media-blocks.js as the classic Worker modal-media-blocks.
Keep the custom domain and disable request tracing with body capture.
Automatic mode starts a direct attempt after 750 ms and cancels the loser.
This can increase transfer usage. The transport field reports winning routes.
Digest verification, whole-file SHA-256 and checkpoint recovery remain enabled.
Task status, chat and direct HTTP downloads outside this SDK path are unchanged.
