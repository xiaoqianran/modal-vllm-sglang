"""Original environmental effects for a single local MP4; never read a remote URL."""
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

SAMPLE_RATE = 48000
MAX_BYTES = 16 * 1024 * 1024


def load(paths):
    import torch
    from contextlib import chdir

    sys.path.insert(0, "/opt/foley")
    from infer import load_model

    # Upstream hardcodes these two HF IDs; existing local paths take precedence.
    # All models load eagerly inside this serial enter hook; cwd is then restored.
    with TemporaryDirectory() as name:
        root = Path(name)
        for model, key in (("google/siglip2-base-patch16-512", "siglip"),
                           ("laion/larger_clap_general", "clap")):
            alias = root / model
            alias.parent.mkdir()
            alias.symlink_to(Path(paths[key]).resolve(), target_is_directory=True)
        model_dir = Path(paths["model"]).resolve()
        with chdir(root):
            return load_model(str(model_dir), str(model_dir / "config_xl.yaml"),
                              torch.device("cuda:0"), enable_offload=False, model_size="xl")


def duration(path):
    # Force a self-contained MP4 demuxer, no playlist/network/external references.
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", "mov",
         "-enable_drefs", "0", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,duration,start_time,nb_frames", "-of", "json", str(path)],
        capture_output=True, timeout=15, check=False)
    if result.returncode:
        raise ValueError("Expected a self-contained MP4 with a valid video stream")
    try:
        stream = json.loads(result.stdout)["streams"][0]
        seconds = float(stream["duration"])
        start = float(stream["start_time"])
        width, height = int(stream["width"]), int(stream["height"])
        frames = int(stream["nb_frames"])
        if (not -0.12 <= start <= 0.12 or not 1 <= seconds <= 15 or not 0 < width <= 1920 or not 0 < height <= 1920
                or width * height > 1920 * 1080 or not 1 <= frames <= math.ceil(seconds * 120)):
            raise ValueError
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        raise ValueError("Expected zero-based 1..15 s MP4, up to 1080p/120 fps") from exc
    return seconds


def infer(engine, *, video, prompt):
    if type(video) is not bytes or not 0 < len(video) <= MAX_BYTES:
        raise ValueError("Provide MP4 bytes, up to 16 MiB")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 512:
        raise ValueError("Provide a 1..512 character sound-effects prompt")
    with TemporaryDirectory() as name:
        path = Path(name) / "input.mp4"
        path.write_bytes(video)
        seconds = duration(path)
        from infer import infer as generate, set_manual_seed

        set_manual_seed(1)
        samples, rate = generate(str(path), prompt.strip(), *engine)
        samples = samples.detach().float().cpu().numpy()
        if samples.ndim == 2:
            samples = samples.T
        if rate != SAMPLE_RATE or abs(len(samples) / rate - seconds) > 0.12:
            raise ValueError("Generated waveform is not synchronized to input duration")
        return samples, rate
