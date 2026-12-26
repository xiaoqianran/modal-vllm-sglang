"""Call one deployed private native audio service; never deploy or download implicitly."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.config.catalog import catalog


def publish(path, result, spec):
    data = result["wav"]
    rate = {"foley": 48000, "tts": 24000}[spec["kind"]]
    if (not isinstance(data, bytes) or not 44 < len(data) <= 24 * 1024 * 1024
            or result["revision"] != spec["revision"] or result["sample_rate"] != rate
            or not result.get("cache_fingerprint")):
        raise ValueError("Invalid WAV or deployment receipt")
    with wave.open(io.BytesIO(data), "rb") as wav:
        channels, width, actual_rate, frames, *_ = wav.getparams()
        if (actual_rate != rate or width != 2 or channels not in (1, 2)
                or not frames or len(wav.readframes(frames)) != frames * width * channels):
            raise ValueError("Invalid PCM waveform")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        try:
            f.write(data)
            f.close()
            os.link(temporary, path)  # Publish atomically; never clobber a concurrent writer.
        finally:
            temporary.unlink(missing_ok=True)
    return {"path": str(path), "seconds": frames / rate, "rate": rate,
            "model": spec["model"], "revision": spec["revision"],
            "cache_fingerprint": result["cache_fingerprint"], "sha256": hashlib.sha256(data).hexdigest()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["026", "027"])
    p.add_argument("--text", required=True, help="Foley sound-effect prompt or text to speak")
    p.add_argument("--language", choices=["en", "zh", "ja", "de", "es", "fr", "it", "ko", "pt"])
    p.add_argument("--video", type=Path, help="Local MP4, 1–15s; Foley only")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.suffix.lower() != ".wav" or args.output.exists():
        p.error("--output must be a new .wav path")
    if not args.text.strip() or len(args.text) > 512:
        p.error("--text must have 1..512 characters")
    spec = catalog(args.model)
    if args.model == "026":
        if (args.language or not args.video or not args.video.is_file()
                or not 0 < args.video.stat().st_size <= 16 * 1024 * 1024):
            p.error("Foley requires a local MP4 up to 16 MiB; omit --language")
        body = {"video": args.video.read_bytes(), "prompt": args.text}
    else:
        if args.video:
            p.error("TTS accepts text only")
        body = {"text": args.text, "language": args.language or "en"}
    import modal
    instance = modal.Cls.from_name(spec["app_name"], "NativeAudio")()
    receipt = publish(args.output, instance.generate.remote(**body), spec)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
