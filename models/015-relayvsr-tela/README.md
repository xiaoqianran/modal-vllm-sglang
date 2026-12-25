# 015-relayvsr-tela

L40S / native Tela RelayVSR INT8. Select 2 or 4 for matching DiT and Flash VAE.

`uv run modal run models/015-relayvsr-tela/app.py --input-path inputs/clip.mp4 --scale 2`

Pass a video or a directory to --input-path. For directories, --output-path is a separate directory. The default --parallel 2 runs up to two x2 renders per L40S invocation. Use --parallel 1 for large inputs or memory pressure. x4 runs serially. Each process loads its own weights. GPU readings cover the device and gpu_call_wall_seconds is shared by the group.

Each .metrics.json includes the SHA256 of the complete local MP4 computed during download. No file reread is needed.
