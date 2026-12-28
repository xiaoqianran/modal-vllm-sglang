"""Native WorldCrafter offline acceptance. No model loading on CPU."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time

SOURCE = "01b36b305bd69269dc3c4c9b77b0339c26cc52e5"
RUNTIME_PATCH = "offline-local-lora-v1"
UPSTREAM = Path("/opt/worldcrafter")
PYTHON = UPSTREAM / "uvenv/.venv/bin/python"
SHARED_COMPONENTS = ("repencoder", "scheduler", "text_encoder", "tokenizer", "vae")
GPU_CHOICES = ("RTX-PRO-6000", "B200")
MAX_IMAGE_BYTES = 10 * 1024 * 1024


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_request(request, image):
    if request["variant"] not in ("base", "fast") or request["mode"] not in ("i2v", "t2v"):
        raise ValueError("Unsupported WorldCrafter variant/mode")
    if request["gpu"] not in GPU_CHOICES:
        raise ValueError("Only single PRO6000 or B200 may be selected")
    if not 1 <= request["chunks"] <= 8 or not 0 <= request["seed"] < 2**32:
        raise ValueError("Use 1..8 chunks and a uint32 seed")
    for key in ("prompt", "negative_prompt"):
        value = request[key]
        if not value.strip() or len(value) > 4096 or "\0" in value:
            raise ValueError("Explicit bounded text prompts required")
        if value.strip().lower().endswith(".txt") or value in ("auto-first-person", "auto-third-person"):
            raise ValueError("Implicit prompt file/caption model is not supported")
    # Limit to ordinary single-axis action tokens, never execute user arguments.
    actions = request["actions"].split()
    if not 1 <= len(actions) <= 8:
        raise ValueError("Provide 1..8 camera action tokens")
    count = 0
    for token in actions:
        match = re.fullmatch(r"([a-z_]+)(\d{1,3}(?:\.\d{1,3})?)(?:x([1-8]))?", token)
        if not match or float(match[2]) > 360:
            raise ValueError(f"Unsupported bounded camera action: {token}")
        count += int(match[3] or 1)
    if count != request["chunks"]:
        raise ValueError("Camera action chunks must match --chunks")
    if request["mode"] == "i2v":
        if not isinstance(image, bytes) or not 0 < len(image) <= MAX_IMAGE_BYTES:
            raise ValueError("I2V requires a PNG/JPEG of at most 10 MiB")
    elif image is not None:
        raise ValueError("T2V must not receive an image")
    return digest({"request": request, "image_sha256": hashlib.sha256(image).hexdigest() if image else None,
                   "source": SOURCE, "runtime_patch": RUNTIME_PATCH})


def create_view(root, shared, variant_path, variant):
    """Join verified immutable cache directories using symlinks, without weight copies."""
    fast = root / "WorldCrafter-Fast"
    fast.mkdir()
    for name in SHARED_COMPONENTS:
        source = shared / name
        if not source.is_dir():
            raise RuntimeError(f"Missing shared component {name}")
        (fast / name).symlink_to(source.resolve(), target_is_directory=True)
    target = root / "WorldCrafter-Base" if variant == "base" else fast
    if target != fast:
        target.mkdir()
    for source in variant_path.iterdir():
        if source.name == ".cache":
            continue
        link = target / source.name
        if link.exists():
            raise RuntimeError(f"Unexpected duplicate component {source.name}")
        link.symlink_to(source.resolve(), target_is_directory=source.is_dir())
    return target


def verified_view(root, variant):
    from runtime.config.model_cache import verify_cache
    from runtime.config.model_spec import validate
    from runtime.utils.files import read_json

    specs = {part: validate(read_json(f"/opt/model.{part}.candidate.json"))
             for part in ("shared", variant)}
    if specs["shared"]["model"] != "TencentARC/WorldCrafter-Fast" or not all(
            s.get("research_only") for s in specs.values()):
        raise RuntimeError("Invalid research-only model identity")
    if variant == "fast" and specs["shared"]["revision"] != specs[variant]["revision"]:
        raise RuntimeError("Shared and Fast revisions differ")
    paths = {}
    fingerprints = {}
    for part, spec in specs.items():
        result, fingerprints[part] = verify_cache(spec, phase="worldcrafter_" + part)
        paths[part] = result["model"]
    view = create_view(root, paths["shared"], paths[variant], variant)
    check_native_layout(view, variant)
    return view, digest(fingerprints)


def check_native_layout(view, variant):
    config = json.loads((view / "inference_config.json").read_text(encoding="utf-8"))
    shared = view / config["shared_components"]
    wanted = view if variant == "fast" else view.parent / "WorldCrafter-Fast"
    if shared.resolve() != wanted.resolve():
        raise RuntimeError("Unexpected native shared component layout")
    vae = json.loads((shared / "vae/config.json").read_text(encoding="utf-8"))
    if 2 ** sum(vae["temperal_downsample"]) != 4:
        raise RuntimeError("Unsupported native temporal scale")
    if variant == "fast":
        manifest = json.loads((view / "manifest.json").read_text(encoding="utf-8"))
        for row in manifest["files"]:
            relative = Path(row["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError("Invalid official checkpoint manifest path")
            path = view / relative
            if not path.is_file() or path.stat().st_size != row["bytes"]:
                raise RuntimeError("Incomplete official checkpoint: " + row["path"])
            if path.stat().st_size < 1024 * 1024 and file_digest(path) != row["sha256"]:
                raise RuntimeError("Official checkpoint metadata digest mismatch")


def expected_video_frames(variant, chunks):
    """Pinned upstream Base trims to 4n+1; Fast keeps every RGB frame."""
    frames = 33 * chunks
    return frames if variant == "fast" else (frames - 1) // 4 * 4 + 1


def native_args(request, model, output, image=None):
    args = ["--model-type", request["variant"], "--mode", request["mode"],
            "--model-path", str(model), "--prompt=" + request["prompt"],
            "--negative-prompt=" + request["negative_prompt"], "--actions=" + request["actions"],
            "--no-gravity-align", "--num-chunks", str(request["chunks"]), "--output-path", str(output),
            "--device", "cuda:0", "--height", "384", "--width", "640", "--seed", str(request["seed"]),
            "--fps", "16", "--attention-backend", "native"]
    if image is not None:
        args += ["--image-path", str(image)]
    return args


def make_input(root, image):
    if image is None:
        return None
    path = root / "input.image"
    path.write_bytes(image)
    subprocess.run([str(PYTHON), "-c",
                    "from PIL import Image; import sys; "
                    "im=Image.open(sys.argv[1]); "
                    "assert im.format in ('PNG','JPEG') and max(im.size)<=4096 and min(im.size)>=32; im.verify()",
                    str(path)], check=True, timeout=20)
    return path


def preflight_remote(request, image):
    identity = validate_request(request, image)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        model, fingerprint = verified_view(root, request["variant"])
        args = native_args(request, model, root / "video.mp4", make_input(root, image))
        script = ("import sys, torch; from worldcrafter.cli import parse_args, prepare_camera; "
                  "from worldcrafter.caption import prepare_prompt; "
                  "from worldcrafter.inference import WorldCrafter, WorldCrafterPipeline, load_camera, validate_weights; "
                  "assert torch.__version__ == '2.10.0+cu128' and torch.version.cuda == '12.8'; "
                  "assert not torch.cuda.is_available(); "
                  "a=parse_args(sys.argv[1:]); prepare_camera(a); prepare_prompt(a); "
                  "assert load_camera(a.camera_path,a.num_chunks).shape[1] == 33*a.num_chunks; "
                  "validate_weights(a.model_path) if a.model_type == 'base' else "
                  "__import__('worldcrafter.model_loading'); "
                  "adapters=['adapter'] if a.model_type == 'base' else ['adapter_high_noise','adapter_low_noise']; "
                  "assert all(any(k.startswith('transformer.') for k in "
                  "WorldCrafterPipeline.lora_state_dict(str(a.model_path / name), "
                  "weight_name='pytorch_lora_weights.safetensors',local_files_only=True)) for name in adapters); "
                  "print('NATIVE_PREFLIGHT_OK')")
        subprocess.run([str(PYTHON), "-c", script, *args], cwd=UPSTREAM, check=True, timeout=180)
    return {"status": "passed", "request_digest": identity, "fingerprint": fingerprint,
            "source": SOURCE, "runtime_patch": RUNTIME_PATCH, "gpu": request["gpu"]}


def gpu_sample(choice):
    output = subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.used,memory.total,driver_version",
                                       "--format=csv,noheader,nounits"], text=True, timeout=10)
    rows = [line.strip().split(",") for line in output.splitlines()]
    name_prefix = "RTX PRO 6000" if choice == "RTX-PRO-6000" else "B200"
    if len(rows) != 1 or len(rows[0]) != 4 or name_prefix not in rows[0][0]:
        raise RuntimeError("Unexpected GPU: " + output)
    name, used, total, driver = (item.strip() for item in rows[0])
    return {"name":name,"used_mib":int(used),"total_mib":int(total),"driver":driver}


def sampled_native_run(args, choice):
    gpu = gpu_sample(choice)
    samples = [gpu["used_mib"]]
    stopped = threading.Event()
    def poll():
        while not stopped.wait(1):
            try:
                samples.append(gpu_sample(choice)["used_mib"])
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
                break
    sampler = threading.Thread(target=poll, daemon=True)
    sampler.start()
    started = time.perf_counter()
    try:
        subprocess.run([str(PYTHON), str(UPSTREAM / "inference.py"), *args],
                       cwd=UPSTREAM, check=True, timeout=1500)
    finally:
        stopped.set()
        sampler.join(timeout=12)
        metrics = {"gpu":gpu, "sampled_peak_vram_mib":max(samples),"gpu_samples":len(samples),
                   "seconds":time.perf_counter()-started}
        print("GPU_SAMPLE_RESULT", json.dumps(metrics), flush=True)
    return metrics


def render_remote(run_id, request, image, expected_fingerprint):
    from runtime.serving.modal_setup import model_volume
    from runtime.utils.outputs import validate_path_component

    validate_path_component(run_id)
    identity = validate_request(request, image)
    destination = Path("/data/model-results/worldcrafter") / run_id
    if destination.exists():
        raise FileExistsError("Run ID already exists")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        model, fingerprint = verified_view(root, request["variant"])
        if fingerprint != expected_fingerprint:
            raise RuntimeError("Cache changed after CPU preflight")
        output = root / "video.mp4"
        args = native_args(request, model, output, make_input(root, image))
        metrics = sampled_native_run(args, request["gpu"])
        summary = output.with_suffix(".json")
        result = json.loads(summary.read_text(encoding="utf-8"))
        video_hash = file_digest(output)
        camera = root / "video_trajectory/camera.npy"
        input_hash = hashlib.sha256(image).hexdigest() if image else None
        if (result["output_sha256"] != video_hash or result["completed_through_chunk"] != request["chunks"] - 1
                or result["camera_sha256"] != file_digest(camera) or result["image_sha256"] != input_hash
                or result["mode"] != request["mode"] or result["seed"] != request["seed"]):
            raise RuntimeError("Incomplete upstream generation")
        probe = json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
                           "-count_frames","-show_entries","stream=width,height,avg_frame_rate,nb_read_frames",
                           "-of","json",str(output)], text=True))["streams"][0]
        if (probe["width"], probe["height"], probe["avg_frame_rate"], int(probe["nb_read_frames"])) != (640,384,"16/1",expected_video_frames(request["variant"], request["chunks"])):
            raise RuntimeError(f"Unexpected video geometry/frame count: {probe}")
        subprocess.run(["ffmpeg","-v","error","-xerror","-i",str(output),"-f","null","-"],
                       check=True, timeout=120)
        destination.mkdir(parents=True, exist_ok=False)
        artifacts = {}
        for source, name in ((output,"video.mp4"), (summary,"video.json"),
                             (camera,"camera.npy")):
            shutil.copyfile(source, destination / name)
            artifacts[name] = file_digest(destination / name)
        receipt = {"status": "passed", "source": SOURCE, "runtime_patch": RUNTIME_PATCH, "fingerprint": fingerprint,
                   "request_digest": identity, "probe": probe,
                   **metrics, "artifacts": artifacts}
        (destination / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        model_volume().commit()
        return receipt
