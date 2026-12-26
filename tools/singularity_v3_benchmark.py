"""Prepare a deterministic, offline Singularity V3 full INT8 comparison fixture.

No cloud calls or checkpoint downloads. Real run receipts must record actual
engine settings; different approximations are not an exact-arithmetic comparison.
"""
import argparse
import hashlib
import json
import struct
import zlib
from pathlib import Path

CHECKPOINT = {
    "repo": "DataifyResearch/Minimax-h3_Singularity_V3",
    "revision": "6a071b1cab44c5ace5b611644673683005d42653",
    "filename": "Minimax-h3_Singularity_ref2va_v3_int8.safetensors",
    "bytes": 34004507622,
    "sha256": "ad57a3e799d568194193c5035a0f947140b2630f0ed9125465d0b95338527c48",
}
WIDTH, HEIGHT = 864, 480
PROMPT = """subject_definitions: <Picture 1> shows a small red paper boat floating on a blue pond beside green reeds and distant hills.
summary: A continuous quiet shot of the paper boat drifting slowly across the pond.
retention_analysis: Preserve the boat's red paper shape, colors, pond and distant hills.
detailed_description: The camera gently tracks the boat from left to right; small ripples spread from the bow, reeds sway lightly, the sunlight remains soft and consistent.
overall_soundscape: Gentle water ripples and a soft breeze through reeds.
non_diegetic_music: None."""
PARAMETERS = {
    "task": "ref2va", "width": WIDTH, "height": HEIGHT, "frames": 124,
    "fps": 24, "duration_request_seconds": 5, "seed": 42, "sampler": "euler",
    "denoise_updates": 50, "flow_shift": 12, "audio_flow_shift": 3, "cfg": 1,
    "lora": None, "step_cache": False, "sparse_attention": False,
}


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)


def reference_png():
    """A fully original geometric test illustration; not a quality benchmark dataset."""
    rows = bytearray()
    for y in range(HEIGHT):
        rows.append(0)
        for x in range(WIDTH):
            hill = 165 + abs(x - 180) // 6 if x < 430 else 160 + abs(x - 640) // 7
            if y < min(hill, 245):
                rgb = (145 + y // 3, 190 + y // 5, 215 + y // 8)
            elif y < 245:
                rgb = (87, 140, 115)
            else:
                wave = (x + y * 2) % 43 < 3
                rgb = (90, 160, 185) if wave else (54, 125 + (y - 245) // 7, 163)
            # Red folded paper hull and triangular folds, entirely synthetic.
            if 309 <= y <= 349 and abs(x - 430) <= 105 - (y - 309):
                rgb = (178, 38, 43) if x < 430 else (211, 64, 51)
            if 253 <= y < 309 and abs(x - 430) <= (y - 253):
                rgb = (241, 107, 87) if x < 430 else (205, 54, 46)
            if (x < 75 or x > 795) and y > 305 and (x + 2 * y) % 23 < 4:
                rgb = (46, 99, 65)
            rows.extend(rgb)
    header = struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")


def prepare(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    image = reference_png()
    (output / "reference.png").write_bytes(image)
    (output / "prompt.txt").write_text(PROMPT, encoding="utf-8")
    manifest = {
        "checkpoint": CHECKPOINT, "gpu": "RTX-PRO-6000",
        "reference": {"file": "reference.png", "sha256": hashlib.sha256(image).hexdigest()},
        "prompt": PROMPT, "parameters": PARAMETERS,
        "engines": {k: {"status": "not_run"} for k in ("sglang", "tela", "vllm-omni")},
        "measure": ["cold_start_seconds", "weight_load_seconds", "denoise_seconds",
                    "vae_seconds", "generation_seconds", "gpu_peak_mib", "gpu_seconds",
                    "actual_frames", "actual_resolution", "audio_stream", "output_sha256"],
        "comparison_rule": "Same weights and inputs; record any engine-specific format conversion or approximations. No inferred metrics.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    print(json.dumps(prepare(p.parse_args().output), ensure_ascii=False, indent=2))
