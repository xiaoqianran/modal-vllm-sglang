"""Pinned assets and pure Tela CLI contract for Ideogram 4.6 dev."""
import hashlib
import math
import re
from pathlib import Path

APP_NAME = "016-ideogram-4.6-dev-tela"
TELA_VERSION = "v0.5.26"
TELA_URL = f"https://github.com/sfumato-ai/tela/releases/download/{TELA_VERSION}/tela-linux-x86_64-cu134.tar.gz"
TELA_SHA256 = "72379e49013b21d967f68a9345c20fce5f6837e4ef264fb8cfe7caaa52f07195"
REPO = "ideogram-ai/Ideogram-4.6-dev-Comfy"
REVISION = "d93b2476272e07ca999f8931ed950b7d8691c2ac"
ASSETS = {
    "diffusion_models/ideogram_4.6_int8_convrot.safetensors": (
        9588217306, "065b12b2ccd96cf7a79a89d8bb8bd932e7fd756b24ed249c980d1a712042d5af",
    ),
    "text_encoders/qwen3vl_8b_int8_convrot.safetensors": (
        9350798360, "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f",
    ),
    "vae/flux2-vae.safetensors": (
        336211292, "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3",
    ),
}
# Separate gated assets by immutable revision: no collisions with shared ComfyUI files.
MODEL_KEY = f"inference/models/{APP_NAME}/{REVISION}"
MODEL_ROOT = Path("/volume") / MODEL_KEY
RUN_PREFIX = "inference/ideogram-4.6-dev-tela"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
MAX_INPUT_BYTES = 32 * 1024 * 1024
MAX_TOTAL_INPUT_BYTES = 128 * 1024 * 1024


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_path(run_id):
    if not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("run_id must be a 32-character lowercase UUID hex")
    return f"{RUN_PREFIX}/{run_id}"


def source_name(name):
    if (not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+\.(png|jpe?g|webp)", name, re.I)):
        raise ValueError("Source name must be a simple PNG, JPEG, or WebP filename")
    return name


def validate_request(prompt, size, seed, steps, reference_names, canvas_name, mask_name,
                     snapback, denoise, mask_feather, facefix):
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode("utf-8")) > 32768:
        raise ValueError("A non-empty prompt of at most 32 KiB is required")
    if size:
        match = re.fullmatch(r"([0-9]{3,4})x([0-9]{3,4})", size)
        if not match:
            raise ValueError("size must be WxH")
        w, h = map(int, match.groups())
        if (not 256 <= min(w, h) <= max(w, h) <= 8192 or w % 16 or h % 16
                or w*h > 4096*4096 or max(w, h) > 6*min(w, h)):
            raise ValueError("size must obey upstream bounds: 256..8192, multiples of 16, <=16.7MP and 6:1")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative signed 64-bit integer")
    if type(steps) is not int or not 1 <= steps <= 50:
        raise ValueError("steps must be 1..50")
    if reference_names is None:
        reference_names = []
    if not isinstance(reference_names, list) or len(reference_names) > 16:
        raise ValueError("reference_names must be a list of at most 16 filenames")
    names = [source_name(name) for name in reference_names]
    canvas_name = source_name(canvas_name) if canvas_name else ""
    mask_name = source_name(mask_name) if mask_name else ""
    if names and canvas_name:
        raise ValueError("Choose reference-conditioned editing or the canvas editing mode")
    if mask_name and (not canvas_name or Path(mask_name).suffix.lower() != ".png"):
        raise ValueError("A PNG mask requires a canvas image")
    if type(snapback) is not bool or type(facefix) is not bool:
        raise ValueError("snapback and facefix must be booleans")
    if (type(denoise) not in (int, float) or not math.isfinite(denoise)
            or not 0 < denoise <= 1 or (denoise != 1 and not canvas_name)):
        raise ValueError("denoise must be in (0, 1] and requires canvas when below 1")
    if type(mask_feather) is not int or not 0 <= mask_feather <= 256 or (mask_feather and not mask_name):
        raise ValueError("mask_feather must be 0..256 and requires mask when nonzero")
    if facefix and not mask_name:
        raise ValueError("facefix requires canvas and mask")
    return names, canvas_name, mask_name


def image_info(path):
    """Verify complete decodable input/output rather than accepting a filename or header."""
    from PIL import Image
    path = Path(path)
    with Image.open(path) as image:
        if image.format not in ("PNG", "JPEG", "WEBP") or getattr(image, "is_animated", False):
            raise ValueError(f"Only static PNG/JPEG/WebP images are supported: {path.name}")
        if image.width * image.height > 4096**2:
            raise ValueError(f"Image exceeds the integration's 16.7 MP safety limit: {path.name}")
        info = (image.size, image.format)
        image.verify()
    with Image.open(path) as image:
        image.load()
    return info


def validate_images(directory, refs, canvas, mask):
    directory = Path(directory)
    source_paths = [directory / item for item in refs + [n for n in (canvas, mask) if n]]
    sizes = [p.stat().st_size for p in source_paths]
    if any(not 0 < n <= MAX_INPUT_BYTES for n in sizes) or sum(sizes) > MAX_TOTAL_INPUT_BYTES:
        raise ValueError("Each source is capped at 32 MiB and total inputs at 128 MiB")
    info = {p.name: image_info(p) for p in source_paths}
    if mask and (info[mask][1] != "PNG" or info[mask][0] != info[canvas][0]):
        raise ValueError("Mask must be PNG and match canvas dimensions")
    validate_reference_budget(info, refs)
    return info


def validate_reference_budget(info, refs):
    if sum(math.ceil(info[n][0][0]/32) * math.ceil(info[n][0][1]/32) for n in refs) > 20480:
        raise ValueError("Total reference tokens exceed upstream 20,480-token limit")


def build_command(model_root, directory, prompt_file, output_file, *, size="", seed=42, steps=12,
                  reference_names=None, canvas_name="", mask_name="", snapback=True, denoise=1.0,
                  mask_feather=0, facefix=False):
    model_root, directory = Path(model_root), Path(directory)
    names = list(ASSETS)
    command = ["tela", "render", "--checkpoint", str(model_root / names[0]),
               "--text-encoder", str(model_root / names[1]), "--vae", str(model_root / names[2]),
               "--quant", "dit=int8", "--quant", "text=int8", "--steps", str(steps),
               "--sampler", "euler", "--cfg", "1.0", "--frames", "1", "--seed", str(seed),
               "--prompt", "@" + str(prompt_file), "--preview", "off", "--metadata", "none"]
    if size:
        command.extend(["--size", size])
    for name in reference_names or []:
        command.extend(["--ref", str(directory / name)])
    if reference_names:
        command.extend(["--snapback", "on" if snapback else "off"])
    if canvas_name:
        command.extend(["--canvas", str(directory / canvas_name), "--denoise", str(denoise)])
    if mask_name:
        value = str(directory / mask_name) + (f":feather={mask_feather}" if mask_feather else "")
        command.extend(["--mask", value])
        if facefix:
            command.extend(["--facefix", "on"])
    return command + ["-o", str(output_file)]


def prepared_manifest():
    return {"repo": REPO, "revision": REVISION, "assets": {
        name: {"bytes": expected_size, "sha256": expected_hash}
        for name, (expected_size, expected_hash) in ASSETS.items()}}


def check_prepared(model_root):
    """Preparation verifies SHA-256; fast GPU startup checks its receipt and exact sizes."""
    import json
    model_root = Path(model_root)
    manifest = model_root / "prepared.json"
    expected = prepared_manifest()
    try:
        receipt = json.loads(manifest.read_text(encoding="utf-8"))
        if receipt == expected and all(
                (model_root / name).stat().st_size == size
                for name, (size, _) in ASSETS.items()):
            return expected
    except (OSError, ValueError):
        pass
    raise FileNotFoundError("Ideogram weights not prepared; run the explicit download_model.py first")
