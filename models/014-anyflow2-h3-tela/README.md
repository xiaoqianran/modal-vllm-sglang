# 014-anyflow2-h3-tela

RTX PRO 6000 / Ref2VA INT8 / AnyFlow 2.0 4-step Euler / Spark. Text-to-video only.

`uv run modal run models/014-anyflow2-h3-tela/app.py --prompt "Sunrise over a quiet lake" --benchmark --count 2`

Local MP4 writes compute SHA256 incrementally. Normal runs save a .sha256 sidecar and benchmarks record sha256 per video in results.json. The SDK still returns the full video in memory.

GPU snapshots are experimental and off by default. Set ANYFLOW_GPU_SNAPSHOT=1 before deploying with cached weights. Validate Tela subprocess restoration on the target GPU before production use. In snapshot mode server_init_seconds describes initial setup, not restore latency. Unset the variable to return to normal startup.
