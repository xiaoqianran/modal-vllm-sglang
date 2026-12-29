"""Bounded resident LightX2V native X4 A/B acceptance, source and weights shared."""
import hashlib
import json
import os
import subprocess
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path
import modal

APP_NAME = "relayvsr-ab-lightx2v-x4-1228"
COMMIT = "a013679eae617b47e5db207b253d8f018297e172"
MODEL_ROOT = Path("/volume/sr-models/relayvsr-x4")
BASE = Path("/volume/inference/model-results/relayvsr-ab-1228")
SOURCE = BASE / "source"
OUTPUT = BASE / "lightx2v"
CORRECTED_SOURCE = BASE / "source-pika-t2va-encoder50-corrected"
CORRECTED_OUTPUT = BASE / "lightx2v-encoder50-corrected"
LX_ROOT = "/opt/LightX2V"
GPU = "RTX-PRO-6000"
WEIGHTS = {
    "wan.safetensors": (10066399024, "638acb6a27c17ba87b2e66a1770f17e61a99ad87cfff6fa3d3e05c2d57f2eb98"),
    "flash.safetensors": (127759784, "7b8b8c99275fd5c4501b0589cc7b4c4506456a5df83160ef4e207e147b30f714"),
}
STORE = modal.Volume.from_name("model-store", create_if_missing=False, version=2)
# The pinned, previously validated 012 image recipe; do not change official image layers.
IMAGE = (
    modal.Image.from_registry("lightx2v/lightx2v:26062001-cu130")
    .apt_install("git", "ffmpeg", "ca-certificates")
    .pip_install("modal==1.7.1")
    .run_commands(
        f"git clone --depth 1 https://github.com/ModelTC/LightX2V.git {LX_ROOT}",
        f"cd {LX_ROOT} && git fetch --depth 1 origin {COMMIT} && git checkout {COMMIT}",
        f"python -m pip install -e {LX_ROOT} --no-deps",
        "python -m pip install 'huggingface_hub>=0.34,<2' 'av>=17' decord imageio-ffmpeg 'pillow-heif>=1.0'",
        f"cd {LX_ROOT} && python -c 'import torch, lightx2v; from lightx2v.utils.cli import parse_cli_inputs; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda)'",
    )
    .env({
        "PYTHONPATH": LX_ROOT,
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "DTYPE": "BF16",
        "SENSITIVE_LAYER_DTYPE": "None",
        "PROFILING_DEBUG_LEVEL": "2",
    })
)
app = modal.App(APP_NAME)

def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)

def probe(path):
    data = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(path)],
        text=True, timeout=120))
    video = next(s for s in data["streams"] if s["codec_type"] == "video")
    frames = video.get("nb_read_frames", video.get("nb_frames"))
    return {"width": video["width"], "height": video["height"], "frames": int(frames),
            "fps": str(Fraction(video["avg_frame_rate"])), "codec": video["codec_name"],
            "pix_fmt": video["pix_fmt"], "duration": float(video.get("duration", data["format"]["duration"])),
            "audio": any(s["codec_type"] == "audio" for s in data["streams"])}

def verify_weights():
    result = []
    for name, (size, digest) in WEIGHTS.items():
        path = MODEL_ROOT / name
        if path.stat().st_size != size or sha256(path) != digest:
            raise ValueError(f"Weight integrity failed: {name}")
        result.append({"file": name, "bytes": size, "sha256": digest})
    return result

def read_sources(source_root=SOURCE, expected_manifest_sha256=""):
    manifest = source_root / "manifest.json"
    manifest_sha = sha256(manifest)
    if expected_manifest_sha256 and manifest_sha != expected_manifest_sha256:
        raise ValueError(f"Source manifest hash mismatch: {manifest_sha}")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    files = data["files"]
    if data["status"] != "passed" or len(files) != 10:
        raise ValueError("Source batch is not complete")
    if sorted(item["index"] for item in files) != list(range(1, 11)):
        raise ValueError("Source indexes are not unique and complete")
    seen = set()
    for row in files:
        filename = row["filename"]
        if Path(filename).name != filename or not filename.endswith(".mp4") or filename in seen:
            raise ValueError("Unsafe or duplicate source path")
        seen.add(filename)
        path = source_root / filename
        if path.stat().st_size != row["bytes"] or sha256(path) != row["sha256"]:
            raise ValueError(f"Source integrity mismatch: {filename}")
        if (row["width"], row["height"]) != (1344, 768):
            raise ValueError(f"Expected native size 1344x768: {filename}")
    return manifest_sha, sorted(files, key=lambda row:row["index"])

def config_file(root):
    cfg = json.loads((Path(LX_ROOT) / "configs/relayvsr/relayvsr_x4.json").read_text(encoding="utf-8"))
    cfg.update({"clip_len": 16, "queue_size": 8, "encoder_threads": 16,
                "video_codec": "libx264", "video_crf": 0, "ffmpeg_preset": "ultrafast",
                "use_compile": True, "warmup": False})
    path = root / "relay-config.json"
    write_json(path, cfg)
    return path, cfg

def parse_request(config_path, src, target):
    from lightx2v.utils.cli import parse_cli_inputs
    return parse_cli_inputs(["--model_cls", "relayvsr_x4", "--task", "sr",
        "--model_path", str(MODEL_ROOT), "--config_json", str(config_path),
        "--video_path", str(src), "--sr_ratio", "4", "--save_result_path", str(target), "--seed", "42"])

def final_encode(source, target, fps, expected_frames):
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
        "-i", str(source), "-map", "0:v:0", "-map", "0:a?",
        "-vf", "crop=5376:3024:0:24,scale=3840:2160:flags=lanczos",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-threads", "16", "-c:a", "copy", "-movflags", "+faststart", str(target)],
        check=True, timeout=300)
    final = probe(target)
    if (final["width"], final["height"], final["frames"], final["fps"]) != (3840, 2160, expected_frames, fps):
        raise ValueError(f"UHD final verification failed: {final}")
    return final

@app.function(image=IMAGE, volumes={"/volume": STORE}, cpu=4, memory=8192,
    timeout=600, startup_timeout=900, retries=0, min_containers=0, max_containers=1, scaledown_window=2)
def preflight():
    import av, torch, lightx2v
    from safetensors import safe_open
    from lightx2v.models.runners.registry import get_model_spec
    STORE.reload()
    weights = verify_weights()
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        cfg, effective = config_file(work)
        args, startup, req = parse_request(cfg, work/"input.mp4", work/"native.mp4")
        assert req["sr_ratio"] == 4
        assert get_model_spec("relayvsr_x4").get_tasks(startup) == ("sr",) or "sr" in get_model_spec("relayvsr_x4").get_tasks(startup)
        with safe_open(str(MODEL_ROOT/"wan.safetensors"), framework="pt", device="cpu") as f:
            keys = len(f.keys())
        assert av.Codec("libx264", "w").name == "libx264"
        # Actual encoder path smoke on one synthetic 5376x3072 frame. No GPU.
        subprocess.run(["ffmpeg","-v","error","-y","-f","lavfi","-i","color=red:s=5376x3072:r=24",
            "-frames:v","1","-c:v","libx264","-preset","ultrafast","-crf","0","-pix_fmt","yuv420p","-threads","4",
            str(work/"native.mp4")], check=True, timeout=120)
        final = final_encode(work/"native.mp4", work/"uhd.mp4", "24", 1)
        assert final["pix_fmt"] == "yuv420p"
    result = {"status":"passed","torch":str(torch.__version__),"cuda_build":str(torch.version.cuda),"av":str(av.__version__),
              "weights":weights,"wan_tensors":keys,"effective_config":effective,"ffmpeg_smoke":final,
              "lightx2v_commit":COMMIT}
    print(json.dumps(result), flush=True)
    return json.dumps(result)

@app.function(image=IMAGE, volumes={"/volume": STORE}, gpu=GPU, cpu=12, memory=65536,
    timeout=720, startup_timeout=900, retries=0, min_containers=0, max_containers=1,
    buffer_containers=0, scaledown_window=2, single_use_containers=True)
def run_batch(corrected: bool = False, expected_manifest_sha256: str = ""):
    import torch
    from lightx2v.models.runners.runner_factory import build_runner
    from lightx2v.models.runners.registry import get_model_spec
    from lightx2v.utils.parallel import configure_nccl_graph
    from lightx2v.utils.utils import validate_config_paths
    STORE.reload()
    result_start = time.perf_counter()
    weight_receipt = verify_weights()
    source_root = CORRECTED_SOURCE if corrected else SOURCE
    output_root = CORRECTED_OUTPUT if corrected else OUTPUT
    if corrected and (len(expected_manifest_sha256) != 64 or any(c not in "0123456789abcdef" for c in expected_manifest_sha256)):
        raise ValueError("Corrected batch requires the approved source manifest SHA-256")
    source_hash, sources = read_sources(source_root, expected_manifest_sha256)
    if corrected and any((row["width"],row["height"],row["frames"],int(row["fps"]),row["audio"]) != (1344,768,124,24,False) for row in sources):
        raise ValueError("Corrected source geometry, fps, frame count or audio mismatch")
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError("Output lane is not empty; refusing overwrite/retry")
    output_root.mkdir(parents=True, exist_ok=True)
    gpu = subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader"],
                                 text=True,timeout=15).strip()
    if "RTX PRO 6000" not in gpu or torch.cuda.device_count()!=1:
        raise ValueError(f"Unexpected GPU: {gpu}")
    print("actual_gpu="+gpu, flush=True)
    samples = []
    stop = threading.Event()
    def sample():
        while not stop.is_set():
            try:
                val = subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True,timeout=5)
                mem, util = map(int,val.strip().split(","))
                samples.append((time.monotonic(),mem,util))
            except Exception:
                pass
            stop.wait(0.5)
    thread = threading.Thread(target=sample,daemon=True)
    thread.start()
    records = []
    runner = None
    startup_seconds = None
    config = None
    fingerprint = None
    try:
        with tempfile.TemporaryDirectory(prefix="relayvsr-light-") as temp:
            work = Path(temp)
            cfg, config = config_file(work)
            fingerprint = sha256(cfg)
            config_path = output_root / "effective-config.json"
            write_json(config_path, config)
            write_json(output_root/"intent.json", {"status":"running","source_manifest_sha256":source_hash,
                "lightx2v_commit":COMMIT,"weights":weight_receipt,"config_sha256":fingerprint,"gpu":gpu})
            STORE.commit()
            start = time.perf_counter()
            args,startup,_ = parse_request(cfg,source_root/sources[0]["filename"],work/"first-native.mp4")
            configure_nccl_graph(startup)
            validate_config_paths(startup)
            runner = build_runner(startup)
            get_model_spec("relayvsr_x4").prepare_runner(runner,args)
            torch.cuda.synchronize()
            startup_seconds = time.perf_counter()-start
            print(f"Resident model startup {startup_seconds:.3f}s",flush=True)
            for row in sources:
                filename = row["filename"]
                src = source_root / filename
                target = output_root / filename
                native = work / (Path(filename).stem+".native.mp4")
                source_probe = probe(src)
                if (source_probe["width"],source_probe["height"],source_probe["frames"],source_probe["fps"]) != (1344,768,row["frames"],str(Fraction(str(row["fps"])))):
                    raise ValueError(f"Unexpected source decode: {source_probe}")
                clip_start = time.monotonic()
                _,_,req=parse_request(cfg,src,native)
                req_info=runner.prepare_request(req)
                runner.run_request(req_info)
                torch.cuda.synchronize()
                infer_seconds=time.monotonic()-clip_start
                native_probe=probe(native)
                if (native_probe["width"],native_probe["height"],native_probe["frames"],native_probe["fps"]) != (5376,3072,row["frames"],source_probe["fps"]):
                    raise ValueError(f"Native output verification failed: {native_probe}")
                if native_probe["codec"] != "h264" or native_probe["pix_fmt"] != "yuv420p":
                    raise ValueError(f"Native encoder configuration mismatch: {native_probe}")
                convert_start=time.monotonic()
                final=final_encode(native,target,source_probe["fps"],row["frames"])
                if final["audio"] != source_probe["audio"]:
                    raise ValueError("Source audio presence changed")
                convert_seconds=time.monotonic()-convert_start
                record={"index":row["index"],"filename":filename,"source_sha256":row["sha256"],
                    "sha256":sha256(target),"bytes":target.stat().st_size,"native_sha256":sha256(native),
                    "native_bytes":native.stat().st_size,"native":native_probe,"output":final,
                    "render_seconds":round(infer_seconds,3),"final_encode_seconds":round(convert_seconds,3),
                    "peak_gpu_memory_mib":max((x[1] for x in samples if x[0]>=clip_start),default=None)}
                records.append(record)
                native.unlink()
                write_json(output_root/"progress.json",{"status":"running","files":records})
                STORE.commit()
                print(json.dumps(record),flush=True)
    finally:
        try:
            if runner is not None:
                runner.close()
        finally:
            stop.set()
            thread.join(timeout=5)
            if len(records)!=10:
                write_json(output_root/"failure.json",{"status":"failed","completed":len(records),"files":records,
                   "startup_seconds":startup_seconds,"gpu":gpu,"peak_gpu_memory_mib":max((x[1] for x in samples),default=None)})
                STORE.commit()
    report={"schema_version":1,"status":"passed","backend":"LightX2V","lightx2v_commit":COMMIT,
            "precision":"BF16","native_scale":4,"source_manifest_sha256":source_hash,
            "weights":weight_receipt,"gpu":gpu,"torch":str(torch.__version__),"cuda_build":str(torch.version.cuda),
            "startup_seconds":round(startup_seconds,3),"total_seconds":round(time.perf_counter()-result_start,3),
            "config_sha256":fingerprint,"config":config,"peak_gpu_memory_mib":max((x[1] for x in samples),default=None),
            "gpu_samples":len(samples),"files":records}
    write_json(output_root/"manifest.json",report)
    STORE.commit()
    print(json.dumps(report),flush=True)
    return json.dumps(report)

@app.local_entrypoint()
def main(execute: bool=False, corrected: bool=False, source_manifest_sha256: str=""):
    if execute:
        if corrected and (len(source_manifest_sha256) != 64 or any(c not in "0123456789abcdef" for c in source_manifest_sha256)):
            raise ValueError("Corrected batch requires the approved source manifest SHA-256")
        print(run_batch.remote(corrected, source_manifest_sha256))
    else:
        print(preflight.remote())
