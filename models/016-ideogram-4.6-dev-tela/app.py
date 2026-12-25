"""Standalone Modal/Tela integration for Ideogram 4.6 dev (INT8)."""
import json
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ideogram_contract import (
    APP_NAME, MODEL_KEY, MODEL_ROOT, TELA_SHA256, TELA_URL, IMAGE_SUFFIXES,
    MAX_INPUT_BYTES, MAX_TOTAL_INPUT_BYTES, build_command, check_prepared, image_info,
    prepared_manifest, run_path, sha256_file, validate_images, validate_reference_budget, validate_request,
)

VOLUME = modal.Volume.from_name("model-store", create_if_missing=False, version=2)
IMAGE = (
    modal.Image.from_registry("python:3.12-slim-trixie")
    .apt_install("curl", "ca-certificates", "ffmpeg", "libstdc++6", "libgcc-s1", "libgomp1",
                 "libnuma1", "libatomic1", "libcurl4t64", "libssl3t64", "zlib1g", "libzstd1")
    .pip_install("modal==1.7.1", "pillow>=11,<14")
    .run_commands(
        "mkdir -p /opt/tela",
        f"curl -fL --retry 5 --retry-delay 2 -o /tmp/tela.tar.gz {TELA_URL}",
        f"echo '{TELA_SHA256}  /tmp/tela.tar.gz' | sha256sum -c -",
        "tar -xzf /tmp/tela.tar.gz -C /opt/tela",
        'TELA_BIN=$(find /opt/tela -type f -name tela | head -1); test -n "$TELA_BIN"; '
        'chmod +x "$TELA_BIN"; ln -sf "$TELA_BIN" /usr/local/bin/tela; rm /tmp/tela.tar.gz',
    )
    .env({
        "PATH": "/opt/tela/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
        "LD_LIBRARY_PATH": "/opt/tela/lib:/opt/tela/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib64",
        "TELA_MODELS": str(MODEL_ROOT),
        "COMFYUI_MODELS": str(MODEL_ROOT),
        "TELA_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": "/opt/ideogram",
    })
    .add_local_dir(str(Path(__file__).resolve().parent), "/opt/ideogram", ignore=["__pycache__/**"])
)
app = modal.App(APP_NAME)


@app.function(image=IMAGE, gpu="L40S", cpu=8, memory=49152, volumes={"/volume": VOLUME},
              timeout=1200, startup_timeout=600, retries=0, min_containers=0, max_containers=1,
              buffer_containers=0, single_use_containers=True, scaledown_window=10)
def render_image(run_id: str, prompt: str, size: str = "", seed: int = 42, steps: int = 12,
                 reference_names: list[str] | None = None, canvas_name: str = "", mask_name: str = "",
                 snapback: bool = True, denoise: float = 1.0, mask_feather: int = 0,
                 facefix: bool = False):
    refs, canvas, mask = validate_request(
        prompt, size, seed, steps, reference_names, canvas_name, mask_name,
        snapback, denoise, mask_feather, facefix,
    )
    key = run_path(run_id)
    directory = Path("/volume") / key
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "output.png").exists() or (directory / "receipt.json").exists():
        raise FileExistsError("Run already published; use a new run_id")
    validate_images(directory, refs, canvas, mask)
    check_prepared(MODEL_ROOT)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        text=True, timeout=30).strip()
    log_path = directory / "render.log"
    with tempfile.TemporaryDirectory(prefix="ideogram-") as working:
        working = Path(working)
        prompt_file = working / "prompt.txt"
        prompt_file.write_text(prompt, encoding="utf-8")
        output = working / "output.png"
        command = build_command(MODEL_ROOT, directory, prompt_file, output,
                                size=size, seed=seed, steps=steps, reference_names=refs,
                                canvas_name=canvas, mask_name=mask, snapback=snapback,
                                denoise=denoise, mask_feather=mask_feather, facefix=facefix)
        started = time.perf_counter()
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=1100, check=False)
        elapsed = time.perf_counter() - started
        if result.returncode or not output.is_file() or not output.stat().st_size:
            VOLUME.commit()
            raise RuntimeError(f"Tela Ideogram failed (exit={result.returncode}); log: {key}/render.log")
        (width, height), fmt = image_info(output)
        if fmt != "PNG":
            raise RuntimeError("Tela output is not PNG")
        if size and (width, height) != tuple(map(int, size.split("x"))):
            raise RuntimeError(f"Unexpected output dimensions: {width}x{height}")
        temp = directory / "output.png.partial"
        shutil.copyfile(output, temp)
        temp.replace(directory / "output.png")
    final = directory / "output.png"
    receipt = {"backend": "Tela Ideogram 4.6 dev INT8", "run_id": run_id, "gpu": gpu,
               "render_wall_seconds": round(elapsed, 3), "output_key": key + "/output.png",
               "log_key": key + "/render.log", "output_bytes": final.stat().st_size,
               "sha256": sha256_file(final), "width": width, "height": height}
    tmp = directory / "receipt.json.tmp"
    tmp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    tmp.replace(directory / "receipt.json")
    VOLUME.commit()
    return receipt


@app.local_entrypoint()
def main(prompt: str, size: str = "", seed: int = 42, steps: int = 12, references: str = "",
         canvas: str = "", mask: str = "", snapback: bool = True, denoise: float = 1.0,
         mask_feather: int = 0, facefix: bool = False, output_path: str = ""):
    """Use | to delimit reference paths (keeps spaces/commas intact)."""
    run_id = uuid.uuid4().hex
    prefix = run_path(run_id)
    destination = (Path(output_path).expanduser() if output_path else
                   Path(__file__).resolve().parents[2] / "outputs" / APP_NAME / (run_id + ".png"))
    if destination.suffix.lower() != ".png":
        raise ValueError("output_path must end in .png")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    files = {}

    def stage(source, label):
        path = Path(source).expanduser().resolve()
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Invalid image: {source}")
        name = label + path.suffix.lower()
        files[name] = path
        return name

    ref_names = [stage(p.strip(), f"ref{i}") for i, p in enumerate(references.split("|"))] if references else []
    canvas_name = stage(canvas, "canvas") if canvas else ""
    mask_name = stage(mask, "mask") if mask else ""
    validate_request(prompt, size, seed, steps, ref_names, canvas_name, mask_name,
                     snapback, denoise, mask_feather, facefix)
    # Validate uploads before allocating GPU.
    sizes = [p.stat().st_size for p in files.values()]
    if any(not 0 < n <= MAX_INPUT_BYTES for n in sizes) or sum(sizes) > MAX_TOTAL_INPUT_BYTES:
        raise ValueError("Each source is capped at 32 MiB and total inputs at 128 MiB")
    info = {name: image_info(path) for name, path in files.items()}
    if mask_name and (info[mask_name][1] != "PNG" or info[mask_name][0] != info[canvas_name][0]):
        raise ValueError("Mask must be PNG and match canvas dimensions")
    validate_reference_budget(info, ref_names)
    # Read the committed preparation receipt on the local control plane; no GPU
    # is started if the gated checkpoint is not prepared.
    try:
        receipt = json.loads(b"".join(VOLUME.read_file(MODEL_KEY + "/prepared.json")))
    except (OSError, ValueError, modal.exception.NotFoundError) as exc:
        raise FileNotFoundError("Run explicit download_model.py first") from exc
    if receipt != prepared_manifest():
        raise RuntimeError("Prepared model receipt does not match the pinned assets")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if files:
        with VOLUME.batch_upload() as batch:
            for name, path in files.items():
                batch.put_file(str(path), prefix + "/" + name)
    print(f"Run ID: {run_id}", flush=True)
    result = render_image.remote(run_id, prompt, size, seed, steps, ref_names, canvas_name,
                                 mask_name, snapback, denoise, mask_feather, facefix)
    temp = destination.with_name(destination.name + f".{run_id}.partial")
    try:
        with temp.open("xb") as stream:
            for chunk in VOLUME.read_file(result["output_key"]):
                stream.write(chunk)
        if temp.stat().st_size != result["output_bytes"] or sha256_file(temp) != result["sha256"]:
            raise RuntimeError("Output readback integrity mismatch")
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite {destination}")
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)
    print(json.dumps(result, indent=2))
    print(f"Output: {destination}")
