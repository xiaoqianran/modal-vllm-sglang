import base64, hashlib, json, math, os, re, subprocess, tempfile, time, urllib.request, urllib.error, uuid
from fractions import Fraction
from pathlib import Path
import modal

VOLUME = modal.Volume.from_name("model-store", create_if_missing=False, version=2)
TAG = "v0.5.26"
ASSET = "https://github.com/sfumato-ai/tela/releases/download/v0.5.26/tela-linux-x86_64-cu134.tar.gz"
SHA256 = "72379e49013b21d967f68a9345c20fce5f6837e4ef264fb8cfe7caaa52f07195"
IMAGE = (
    modal.Image.from_registry("python:3.12-slim-trixie")
    .apt_install("curl", "ca-certificates", "ffmpeg", "libstdc++6", "libgcc-s1", "libgomp1", "libnuma1", "libatomic1", "libcurl4t64", "libssl3t64", "zlib1g", "libzstd1")
    .pip_install("modal==1.7.1")
    .run_commands(
        "mkdir -p /opt/tela",
        f"curl -fL --retry 5 --retry-delay 2 -o /tmp/tela.tar.gz {ASSET}",
        f"echo '{SHA256}  /tmp/tela.tar.gz' | sha256sum -c -",
        "tar -xzf /tmp/tela.tar.gz -C /opt/tela",
        "find /opt/tela -type f -name tela -print",
        "TELA_BIN=$(find /opt/tela -type f -name tela | head -1); test -n $TELA_BIN; chmod +x $TELA_BIN; ln -sf $TELA_BIN /usr/local/bin/tela",
    )
    .env({
        "PATH": "/opt/tela/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
        "LD_LIBRARY_PATH": "/opt/tela/lib:/opt/tela/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib64",
    })
)
PREP_IMAGE = IMAGE.pip_install("huggingface_hub>=0.34,<2")
app = modal.App("010-minimax-h3-tela")
MODELS = Path("/volume/comfyui/models")
CACHE = Path("/volume/comfyui/hf")
BASE = "Comfy-Org/MiniMax-H3"
STILL = BASE + "-Image"
URL = "http://127.0.0.1:8765"


def assets(kind):
    if kind == "image":
        return STILL, ["diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
                       "vae/minimax_h3_image_vae_fp16.safetensors"]
    if kind == "video":
        return BASE, ["diffusion_models/minimax_h3_fl2va_bf16.safetensors",
                      "vae/minimax_h3_video_vae_fp16.safetensors",
                      "vae/minimax_h3_audio_vae_fp32.safetensors"]
    raise ValueError("kind must be video or image")


def basic_assets(kind, *, download=False):
    repo, names = assets(kind)
    revision = STILL_REV if kind == "image" else BASE_REV
    weights = [asset_path((repo, revision, name, "", "model", ""), download=download) for name in names]
    return weights, advanced_encoder({"plato": "off"}, download=download)


@app.function(image=PREP_IMAGE, volumes={"/volume": VOLUME}, timeout=7200)
def prepare(kind: str):
    basic_assets(kind, download=True)
    VOLUME.commit()


def request(path, data=None, timeout=1800, binary=False, method=None):
    payload = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(URL + path, data=payload, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(exc.read(2048).decode(errors="replace")) from exc
    return raw if binary else json.loads(raw)


@app.cls(image=IMAGE.add_local_python_source("runtime"), gpu="RTX-PRO-6000", memory=49152, cpu=4,
         volumes={"/volume": VOLUME}, timeout=3600, scaledown_window=60, max_containers=1)
class H3:
    kind: str = modal.parameter()

    @modal.enter()
    def start(self):
        started = time.perf_counter()
        weights, encoder = basic_assets(self.kind)
        checkpoint = weights[0]
        cmd = ["tela", "serve", "--listen", "127.0.0.1:8765", "--checkpoint", str(checkpoint),
               "--text-encoder", str(encoder), "--quant", "text=bf16", "--lora", "none",
               "--preview", "off"]
        if self.kind == "image":
            cmd += ["--quant", "dit=int8", "--image-vae", str(weights[1])]
        else:
            cmd += ["--video-vae", str(weights[1]), "--video-vae-decode", str(weights[1]), "--audio-vae", str(weights[2]),
                    "--quant", "dit=bf16", "--quant", "vae-video-dec=fp16", "--spark", "off",
                    "--sampler", "euler", "--steps", "25", "--shift", "6/3", "--cfg", "4.5"]
        hub = CACHE if any(CACHE.glob("models--*")) else CACHE / "hub"
        env = dict(os.environ, TELA_MODELS=str(MODELS), COMFYUI_MODELS=str(MODELS),
                   HF_HUB_CACHE=str(hub), HF_HOME=str(CACHE), TELA_OFFLINE="1", HF_HUB_OFFLINE="1")
        self.proc = subprocess.Popen(cmd, env=env)
        deadline = time.monotonic() + 1200
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Tela exited with {self.proc.returncode}")
            try:
                health = request("/health", timeout=5)
                if health.get("ready", health.get("status") in ("ready", "ok")):
                    self.startup_seconds = time.perf_counter() - started
                    print(f"{self.kind} ready in {self.startup_seconds:.3f}s", flush=True)
                    return
            except (OSError, RuntimeError, ValueError):
                pass
            time.sleep(0.5)
        self.stop()
        raise TimeoutError("Tela startup timed out")

    @modal.web_server(8766, label="010-minimax-h3-tela-serve",
                      startup_timeout=1500, requires_proxy_auth=True)
    def serve(self):
        import threading
        from runtime.serving.inference_gateway import make_server

        # Modal parameters select separate image and video engine pools.
        self.http_server = make_server({"kind": self.kind, "port": 8765,
                                        "proxy_port": 8766, "tela": True})
        self.http_thread = threading.Thread(target=self.http_server.serve_forever, daemon=True)
        self.http_thread.start()

    @modal.exit()
    def stop(self):
        server = getattr(self, "http_server", None)
        thread = getattr(self, "http_thread", None)
        if server is not None:
            if thread is not None and thread.is_alive():
                server.shutdown()
                thread.join(timeout=5)
            server.server_close()
        proc = getattr(self, "proc", None)
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    def _generate(self, prompt: str, size: str, seed: int, frames: int = 124):
        body = dict(prompt=prompt, size=size, seed=seed)
        if self.kind == "image":
            result = request("/v1/images/generations", dict(body, response_format="b64_json",
                                                           output_format="png", n=1))
            return base64.b64decode(result["data"][0]["b64_json"], validate=True)
        job = request("/v1/videos", dict(body, frames=frames, audio="generate"))
        path = "/v1/videos/" + job["id"]
        deadline = time.monotonic() + 3000
        try:
            while time.monotonic() < deadline:
                status = request(path, timeout=60)
                if status["status"] == "completed":
                    return request(path + "/content", binary=True)
                if status["status"] in ("failed", "error", "cancelled", "canceled"):
                    raise RuntimeError(status.get("error") or status["status"])
                time.sleep(0.25)
            raise TimeoutError(path)
        finally:
            try:
                request(path, method="DELETE", binary=True, timeout=10)
            except (OSError, RuntimeError) as exc:
                print("Tela cleanup failed", exc)

    @modal.method()
    def generate(self, prompt: str, size: str, seed: int, frames: int = 124):
        return self._generate(prompt, size, seed, frames)

    @modal.method()
    def benchmark(self, prompt: str, size: str, seed: int, frames: int = 124, count: int = 2):
        import threading
        samples = []
        stop = threading.Event()
        def sample():
            while not stop.is_set():
                try:
                    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                                                   "--format=csv,noheader,nounits"], text=True, timeout=5)
                    samples.append(tuple(map(int, raw.strip().split(","))))
                except Exception:
                    pass
                stop.wait(0.5)
        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
        records = []
        try:
            for n in range(count):
                prompt_n = prompt if n == 0 else prompt + " A small white bird flies past the distant trees."
                started = time.perf_counter()
                data = self._generate(prompt_n, size, seed+n, frames)
                elapsed = time.perf_counter()-started
                record = dict(index=n, inference_seconds=elapsed, seed=seed+n, bytes=len(data))
                print(json.dumps(dict(kind=self.kind, **record)), flush=True)
                records.append((record, data))
        finally:
            stop.set()
            thread.join(timeout=6)
        return dict(startup_seconds=self.startup_seconds, records=records,
                    peak_memory_mib=max((x[0] for x in samples), default=None),
                    mean_gpu_utilization_pct=(sum(x[1] for x in samples)/len(samples) if samples else None),
                    peak_gpu_utilization_pct=max((x[1] for x in samples), default=None),
                    sample_count=len(samples))



# Exact files and revisions verified against the upstream v0.5.26 source and HF API.
BASE_REV = "7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e"
STILL_REV = "bacff39403ac8e4a4cb6e34d5a130455b3da3bf2"
NVFP4_REPO = "sfumato-ai/MiniMax-H3-NVFP4"
NVFP4_REV = "35c176c2770d47b11598f28b639203665d6769e4"
PLATO_REPO = "sfumato-ai/tela-showcase"
PLATO_REV = "31f4e97ca83e9b800a7abc89badd358f4a84aa16"
PLATO = {
    "2b": ("89644892e4d85e24eaac8bacfd4f463576704203",
           "1e54784aa33dff3dfbef02a1722ada1e32a488aa6ddfdf8bfacaaeb792c7b85f"),
    "4b": ("ebb281ec70b05090aa6165b016eac8ec08e71b17",
           "b32b9d8dfc277b7cfa3f98b25f382e1a90b9146f0f944540dac54dfc267bd4aa"),
    "8b": ("0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
           "a6f785d9ea219da6afff681029672d595da376ff27d046b00ae96dc811f60cc3"),
}
P_SPEC = "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"
EXTEND_SPEC = "1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0"
MAX_MEDIA_BYTES = 512 * 1024 * 1024
RUN_ROOT = "inference/minimax-h3-tela-advanced"
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
ANYFLOW_REPO = "sfumato-ai/AnyFlow2-H3-safetensors"
ANYFLOW_REV = "307aed09492004934638de633180ac1b718b82fb"
ANYFLOW_SHA256 = "edd7064a18d9d491be483fae8474800cd3d9a60ef6295c9b2d46493448251262"
ANYFLOW_ROOT = Path("/volume/inference/models/010-minimax-h3-tela/anyflow2") / ANYFLOW_REV
SINGULARITY_REPO = "DataifyResearch/Minimax-h3_Singularity_V3"
SINGULARITY_REV = "6a071b1cab44c5ace5b611644673683005d42653"
SINGULARITY_SHA256 = "ad57a3e799d568194193c5035a0f947140b2630f0ed9125465d0b95338527c48"
SINGULARITY_FILE = "Minimax-h3_Singularity_ref2va_v3_int8.safetensors"
SINGULARITY_BYTES = 34004507622
SINGULARITY_BF16_FILE = "Minimax-h3_Singularity_ref2va_v3_bf16.safetensors"
SINGULARITY_BF16_SHA256 = "e518adb99f77b51317bc97a39c96f521b270d873712c0c060bc7e423a03466fa"
SINGULARITY_BF16_BYTES = 66280502560
SINGULARITY_ROOT = Path("/volume/inference/shared-hf") / SINGULARITY_REPO / SINGULARITY_REV / "model"
SINGULARITY_REGION = "ap-southeast"
SINGULARITY_GPU_TIMEOUT = 1200
SINGULARITY_OP = "singularity-v3"
OPERATIONS = {"generate", "extend", "dub", "shots", "inpaint", "facefix", "pi-h3", "anyflow2", SINGULARITY_OP}


def read_shots(path):
    if Path(path).stat().st_size > 1024 * 1024:
        raise ValueError("Storyboard JSON exceeds 1 MiB")
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def validate_shots(value):
    if isinstance(value, dict) and set(value) == {"shots"}:
        value = value["shots"]
    if not isinstance(value, list) or not 1 <= len(value) <= 64:
        raise ValueError("Storyboard needs 1..64 shots")
    allowed = {"prompt", "prompt_neg", "frames", "seconds", "seed", "cfg", "chain", "continue"}
    total = 0
    for shot in value:
        if not isinstance(shot, dict) or set(shot) - allowed:
            raise ValueError("Shot only accepts prompt/prompt_neg/frames/seconds/seed/cfg/chain (no remote paths)")
        if not isinstance(shot.get("prompt"), str) or not shot["prompt"].strip():
            raise ValueError("Each shot needs a prompt")
        if "prompt_neg" in shot and not isinstance(shot["prompt_neg"], str):
            raise ValueError("prompt_neg must be text")
        if "seed" in shot and type(shot["seed"]) is not int:
            raise ValueError("seed must be an integer")
        if "cfg" in shot and (type(shot["cfg"]) not in (int, float) or not math.isfinite(shot["cfg"]) or not 1 <= shot["cfg"] <= 5):
            raise ValueError("cfg must be 1..5")
        if any(type(shot[k]) is not bool for k in ("chain", "continue") if k in shot):
            raise ValueError("chain/continue must be booleans")
        if "frames" in shot and "seconds" in shot:
            raise ValueError("Use frames or seconds per shot, not both")
        if "seconds" in shot:
            seconds = shot["seconds"]
            if type(seconds) not in (int, float) or not math.isfinite(seconds) or not 0 < seconds <= 15:
                raise ValueError("Shot seconds must be in (0,15]")
            total += math.ceil(seconds * 24) + 17
        else:
            frames = shot.get("frames", 124)
            if type(frames) is not int or not 5 <= frames <= 362 or (frames - 5) % 17:
                raise ValueError("Shot frames must be 5+17k, up to 362")
            total += frames
    if total > 1024:
        raise ValueError("Storyboard exceeds the bounded 1024-frame budget")
    return value


def validate_advanced(spec):
    """Validate before CPU preparation or a paid worker; repeat inside RPC."""
    kind, operation = spec["kind"], spec["operation"]
    assets(kind)
    warm = spec.get("warm_benchmark", False)
    if type(warm) is not bool or (warm and (operation != SINGULARITY_OP or spec["dit"] != "bf16")):
        raise ValueError("Warm benchmark is restricted to full Singularity V3 BF16")
    if operation not in OPERATIONS:
        raise ValueError(f"Unknown operation: {operation}")
    if operation in {"extend", "dub", "shots", "pi-h3", "anyflow2", SINGULARITY_OP} and kind != "video":
        raise ValueError(f"{operation} requires kind=video")
    if operation == "shots":
        validate_shots(spec["shots"])
    elif not normalize_tela_prompt_file_text(spec["prompt"]).strip():
        raise ValueError("Prompt is required")
    if spec["size"]:
        m = re.fullmatch(r"(\d+)x(\d+)", spec["size"])
        if not m or not all(32 <= int(n) <= 8192 and int(n) % 32 == 0 for n in m.groups()) or math.prod(map(int, m.groups())) > (17_000_000 if kind == "image" else 4_200_000):
            raise ValueError("size must be WxH in multiples of 32, up to 8192 per side, 17 MP still or 4.2 MP video")
        if operation == "dub":
            raise ValueError("Dub preserves source geometry; omit --size")
    if kind == "video" and operation in {"generate", "extend", "pi-h3", "anyflow2", SINGULARITY_OP}:
        frames = spec["frames"]
        if type(frames) is not int or not 5 <= frames <= 362 or (frames - 5) % 17:
            raise ValueError("Video frames must be 5+17k, up to 362")
    if operation == "extend":
        n = spec["extend_frames"]
        if n <= 0 or ((n - 5) % 17 and (n - 39) % 51) or n >= spec["frames"]:
            raise ValueError("Extend lock must follow 5+17k or 39+51k and be shorter than output")
    if spec["plato"] not in {"off", *PLATO} or spec["step_cache"] not in {"off", "tea", "liteca"}:
        raise ValueError("Invalid Plato encoder or step cache")
    if spec["spectral"] not in {"off", "on", "speed"} or spec["dit"] not in {"auto", "int8", "bf16", "nvfp4", "nvfp4a8"}:
        raise ValueError("Invalid spectral or DiT precision")
    if spec["attention"] not in {"auto", "fp8", "int8", "fp4"}:
        raise ValueError("Invalid attention precision")
    if spec["image_vae"] not in {"minimax", "ostris"} or (kind != "image" and spec["image_vae"] != "minimax"):
        raise ValueError("Ostris VAE is a single-frame image option")
    if not 0 <= spec["steps"] <= 50:
        raise ValueError("steps must be 0 (upstream default) or 1..50")
    if operation != "generate":
        if spec["spectral"] != "off" or spec["step_cache"] != "off":
            raise ValueError("Spectral/step-cache are exposed only for plain generation; masks/continuation/DWD can disable them upstream")
        allowed_dit = {"auto", "int8", "bf16"} if operation == SINGULARITY_OP else {"auto", "int8"}
        if spec["dit"] not in allowed_dit:
            raise ValueError("Unsupported DiT precision for advanced video task")
        if operation not in {"pi-h3", "anyflow2", SINGULARITY_OP} and spec["steps"]:
            raise ValueError("This task uses its verified distilled schedule; don't override steps")
    if spec["step_cache"] != "off" and spec["spectral"] != "off":
        raise ValueError("Step cache and spectral tracing are mutually exclusive in Tela")
    if spec["step_cache"] == "liteca" and (spec["steps"] or (6 if kind == "image" else 25)) < 10:
        raise ValueError("LiteCa requires at least 10 deterministic Euler steps")
    if operation == "pi-h3" and spec["steps"] not in {0, 2, 4}:
        raise ValueError("pi-H3 1.5 DWD supports verified 2/4-step adapters only")
    if operation == "anyflow2" and (spec["steps"] not in {0, 4} or spec["plato"] != "off"):
        raise ValueError("AnyFlow2 uses the 4-step Ref2VA adapter and original text encoder")
    if operation == SINGULARITY_OP and (
        spec["steps"] not in {0, 50} or spec["size"] not in {"", "864x480"} or spec["frames"] != 124
        or spec["plato"] != "off" or spec["spark"] or spec["attention"] != "auto" or spec["seed"] != 42
        or spec["shots"] or spec["denoise"] != 0.65 or spec["feather"] != 12
    ):
        raise ValueError("Singularity V3 benchmark candidate requires 864x480, 124 frames, 50 steps, seed 42, original encoder and no acceleration overrides")
    if not 0 <= spec["denoise"] <= 1 or not 0 <= spec["feather"] <= 256:
        raise ValueError("denoise must be 0..1; feather 0..256 pixels")
    # The worker is exclusively RTX PRO 6000 Blackwell; no misleading FP4-on-Ada fallback.
    if spec["dit"] == "bf16" and kind == "image":
        raise ValueError("H3-Image BF16 checkpoint is not provided by this adapter")


def singularity_artifact(dit):
    """Select one immutable full checkpoint; auto continues to mean INT8."""
    if dit in {"auto", "int8"}:
        return SINGULARITY_FILE, SINGULARITY_BYTES, SINGULARITY_SHA256
    if dit == "bf16":
        return SINGULARITY_BF16_FILE, SINGULARITY_BF16_BYTES, SINGULARITY_BF16_SHA256
    raise ValueError("Singularity V3 supports full INT8 or full BF16")


def singularity_checkpoint_receipt(dit):
    filename, size, digest = singularity_artifact(dit)
    return dict(dit="int8" if dit == "auto" else dit, checkpoint_filename=filename,
                checkpoint_bytes=size, checkpoint_sha256=digest)


def advanced_assets(spec):
    """Role -> (repo, revision, filename, destination-prefix, repo-type, optional SHA)."""
    validate_advanced(spec)
    kind, op = spec["kind"], spec["operation"]
    only_still = kind == "image"
    model = "image" if only_still else ("ref2va" if op in {"dub", "shots", "inpaint", "facefix", "anyflow2"} else "fl2va")
    dit = spec["dit"]
    dit = ("int8" if only_still or op != "generate" else "bf16") if dit == "auto" else dit
    if op == SINGULARITY_OP:
        filename, _, digest = singularity_artifact(dit)
        ckpt = (SINGULARITY_REPO, SINGULARITY_REV, filename, "", "model", digest)
    elif dit in {"nvfp4", "nvfp4a8"}:
        ckpt = (NVFP4_REPO, NVFP4_REV, f"dit/minimax-h3-{model}-nvfp4.safetensors", "", "model", "")
    else:
        name = f"minimax_h3_{model}_{'bf16' if dit == 'bf16' else 'pruned_int8_convrot'}.safetensors"
        ckpt = (STILL if only_still else BASE, STILL_REV if only_still else BASE_REV,
                "diffusion_models/" + name, "", "model", "")
    def base(name):
        return (BASE, BASE_REV, name, "", "model", "")
    files = {"checkpoint": ckpt}
    if (not only_still and op != "pi-h3") or op in {"inpaint", "facefix"}:
        files["video_vae"] = base("vae/minimax_h3_video_vae_fp16.safetensors")
    if not only_still:
        files["audio_vae"] = base("vae/minimax_h3_audio_vae_fp32.safetensors")
    if only_still:
        if spec["image_vae"] == "ostris":
            files["image_vae"] = ("ostris/ostris_h3_image_vae", "98d01c458011fb20f48c27a81ec260729daf4a3f",
                                  "ostris_h3_image_vae_fp16.safetensors", "vae", "model", "")
        else:
            files["image_vae"] = (STILL, STILL_REV, "vae/minimax_h3_image_vae_fp16.safetensors", "", "model", "")
    if op == "extend":
        files["lora"] = base("loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors")
    elif not only_still and op in {"dub", "shots", "inpaint", "facefix"}:
        files["lora"] = base("loras/pika_h3_flex_ref2va_v1_bf16.safetensors")
    elif op == "anyflow2":
        files["lora"] = (ANYFLOW_REPO, ANYFLOW_REV,
                         "anyflow2_h3_ref2va_33b_4step_bf16.safetensors", "", "model", ANYFLOW_SHA256)
    elif op == "pi-h3":
        steps = spec["steps"] or 4
        files["dwd"] = ("Lakonik/pi-H3", "dc5e89e06d898f014f705e6b1108fa5b25f3b396",
                        f"pi_h3_1_5_{steps}step_dwd_adapter_int8_convrot.safetensors", "loras", "model", "")
    if spec["plato"] != "off":
        size = spec["plato"]
        files["plato_key"] = (PLATO_REPO, PLATO_REV, f"plato-keys/keys/qwen3vl_{size}_to_h3_32b_ridge.safetensors",
                              "", "dataset", PLATO[size][1])
    return dit, files


def pinned_asset(repo, revision, name, prefix, repo_type):
    # Every snapshot path names its immutable revision; never glob for a
    # similarly named file under a different commit.
    key = f"{repo_type}s--{repo.replace('/', '--')}"
    for root in (CACHE, CACHE / "hub"):
        path = root / key / "snapshots" / revision / name
        if path.is_file():
            return path
    # Older CPU preparations used HF local_dir. Reuse its flat file only if
    # the HF download receipt still identifies this commit and file version.
    flat = MODELS / prefix / name
    if flat.is_file():
        receipt = MODELS / prefix / ".cache/huggingface/download" / (name + ".metadata")
        try:
            commit, etag, when = receipt.read_text(encoding="utf-8").splitlines()[:3]
            if commit == revision and etag and flat.stat().st_mtime - 1 <= float(when):
                return flat
        except (OSError, ValueError, UnicodeError):
            pass
    return None


def asset_path(item, *, download=False):
    repo, rev, name, prefix, repo_type, digest = item
    if repo == SINGULARITY_REPO:
        # Keep the INT8 shared manifest inventory stable: adding the larger BF16
        # file to its verified model directory would invalidate other readers.
        root = SINGULARITY_ROOT.parent / "bf16" if name == SINGULARITY_BF16_FILE else SINGULARITY_ROOT
    else:
        root = ANYFLOW_ROOT if repo == ANYFLOW_REPO else MODELS
    path = root / prefix / name
    found = (path if path.is_file() else None) if digest else pinned_asset(repo, rev, name, prefix, repo_type)
    if found is None:
        if not download:
            raise FileNotFoundError(f"Missing {repo}@{rev}/{name}; run CPU preparation first")
        from huggingface_hub import hf_hub_download
        storage = {"local_dir": str(root / prefix)} if digest else {"cache_dir": str(CACHE / "hub")}
        found = Path(hf_hub_download(repo, filename=name, revision=rev, repo_type=repo_type, **storage))
    if repo == SINGULARITY_REPO:
        sizes = {SINGULARITY_FILE: SINGULARITY_BYTES, SINGULARITY_BF16_FILE: SINGULARITY_BF16_BYTES}
        if name not in sizes or found.stat().st_size != sizes[name]:
            raise ValueError(f"Singularity asset byte count mismatch: {found}")
    if digest:
        with found.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Asset SHA-256 mismatch: {found}")
    if found.stat().st_size <= 0:
        raise ValueError(f"Empty asset: {found}")
    return found


def read_singularity_header(stream):
    length = int.from_bytes(stream.read(8), "little")
    if not 2 <= length <= 16 * 1024 * 1024:
        raise ValueError("Invalid Singularity safetensors header")
    return length, json.loads(stream.read(length))


def check_singularity_bf16_layout(path):
    """Gate the exact unpruned BF16/F32 header without reading tensor data."""
    from collections import Counter
    with path.open("rb") as stream:
        _, header = read_singularity_header(stream)
    tensors = {key: val for key, val in header.items() if key != "__metadata__"}
    counts = Counter(t["dtype"] for t in tensors.values())
    if counts != {"BF16": 522, "F32": 13}:
        raise ValueError("Expected full Singularity BF16 layout (522 BF16 and 13 F32 tensors)")
    prefix = "model.diffusion_model."
    required = {
        "audio_patch_proj.weight": ("F32", [5376, 32]),
        "time_embedder.proj_in.weight": ("F32", [5376, 256]),
        "time_embedder.proj_out.weight": ("F32", [2688, 5376]),
        "final_layer.adaln_proj.linear.weight": ("BF16", [10752, 2688]),
        "token_refiner.blocks.0.attn.qkv_proj.weight": ("BF16", [21504, 5376]),
    }
    for i in range(50):
        required[f"blocks.{i}.adaln_proj.linear.weight"] = ("BF16", [96768, 2688])
        required[f"blocks.{i}.attn.qkv_proj.weight"] = ("BF16", [21504, 5376])
    for key, (dtype, shape) in required.items():
        tensor = tensors.get(prefix + key, {})
        if tensor.get("dtype") != dtype or tensor.get("shape") != shape:
            raise ValueError(f"Unexpected full Singularity BF16 tensor layout: {key}")
    if any(key.endswith(("adaln_t_table", ".comfy_quant", ".weight_scale")) for key in tensors):
        raise ValueError("Unexpected pruned or quantized tensor in full Singularity BF16 artifact")
    return dict(counts)


def check_singularity_quant_layout(path):
    """Read only metadata from the verified file; gate the pinned Tela ConvRot loader."""
    with path.open("rb") as stream:
        length, header = read_singularity_header(stream)
        matrices = [k[:-7] for k, t in header.items() if k.endswith(".weight") and t.get("dtype") == "I8"]
        if len(matrices) != 250:
            raise ValueError("Expected 250 full Singularity INT8 matrices")
        for stem in matrices:
            rows, cols = header[stem + ".weight"]["shape"]
            adaln = stem.endswith("adaln_proj.linear")
            marker = header.get(stem + ".comfy_quant", {})
            scale = header.get(stem + ".weight_scale", {})
            if scale.get("dtype") != "F32" or scale.get("shape") != [rows, 1] or marker.get("dtype") != "U8":
                raise ValueError(f"Tela requires row-wise F32 scales and U8 ConvRot metadata: {stem}")
            start, end = marker["data_offsets"]
            if not 0 <= start < end <= path.stat().st_size - 8 - length or not 1 <= end - start <= 4096:
                raise ValueError(f"Invalid ConvRot metadata span: {stem}")
            stream.seek(8 + length + start)
            meta = json.loads(stream.read(end - start))
            groupsize = meta.get("convrot_groupsize")
            if (meta.get("format") != "int8_tensorwise" or meta.get("convrot") is not True
                or type(groupsize) is not int or not 4 <= groupsize <= cols
                or groupsize & (groupsize - 1) or (groupsize.bit_length() - 1) % 2
                or cols % groupsize or (not adaln and groupsize != 256)):
                raise ValueError(f"Pinned Tela loader does not support this ConvRot metadata: {stem}: {meta}")
        return len(matrices)


SHARED_PIKA_ENCODER = Path("/volume/inference/models/002-pika-h3-flex/sglang/materialized_models/"
                          "Pika-Labs__Pika-H3-Flex-f4ad197ea25b1ad1/FL2VA/text_encoder")


H3_ENCODER_FILE = "text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors"
H3_ENCODER_BYTES = 51_506_295_256
H3_ENCODER_SHA = "600d567f6a9629c8574e8e7041b199bdd9c59a986afa7906910a81919610607d"
H3_ENCODER_HEADER_SHA = "2edb07c43300fa26c24260af487f959b20c77aa86120750ede1c844320c129e0"
H3_ENCODER_SOURCE_INDEX_SHA = "06c952c569285870b811989b794b9766493e280fb77fbcb957fc4e5fcf25403a"
SHARED_HF_ROOT = Path("/volume/inference/shared-hf")
H3_ENCODER_DERIVED = SHARED_HF_ROOT / "derived/pika-qwen3vl50-600d567f6a9629c8"
H3_ENCODER_VIEW = Path("/tmp/tela-h3-encoder50-600d567f6a9629c8")
H3_ENCODER_BASE_REV = "42ed227ee7df40d41602854ae760620d6eb651fe"
H3_ENCODER_MIXED_SHARDS = {
    "model-00011-of-00014.encoder50.safetensors",
    "model-00014-of-00014.encoder50.safetensors",
}


def validate_h3_encoder_file(path, *, verify_payload=False):
    """The H3 conditioner consumes unnormalized layer 50, not Qwen3-VL's layer 64."""
    if path.stat().st_size != H3_ENCODER_BYTES:
        raise ValueError("Expected the official 50-layer MiniMax-H3 encoder byte count")
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if length != 103408 or hashlib.sha256(stream.read(length)).hexdigest() != H3_ENCODER_HEADER_SHA:
            raise ValueError("MiniMax-H3 encoder must be the official pre-norm 50-layer checkpoint")
    if verify_payload and file_sha(path) != H3_ENCODER_SHA:
        raise ValueError("Official MiniMax-H3 50-layer encoder SHA-256 mismatch")
    return path


def encoder50_view(*, verify_payload=False):
    """Reuse only the verified derived cache, with a local read-only sharded view.

    Tela scans entire physical shards, not just their HF index. Validate those
    headers as well, so no later Qwen layers can be silently exposed.
    """
    root, dest, view = SHARED_PIKA_ENCODER, H3_ENCODER_DERIVED, H3_ENCODER_VIEW
    manifest = dest / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError("No verified derived 50-layer encoder")
    receipt = json.loads(manifest.read_text(encoding="utf-8"))
    expected = ("verified", H3_ENCODER_SHA, H3_ENCODER_BYTES, 50, 902,
                H3_ENCODER_BASE_REV, BASE_REV, H3_ENCODER_SOURCE_INDEX_SHA)
    actual = tuple(receipt.get(key) for key in ("status", "canonical_file_sha256", "canonical_file_bytes",
        "layer_count", "tensor_count", "base_revision", "comfy_revision", "source_index_sha256"))
    if actual != expected or file_sha(root / "model.safetensors.index.json") != H3_ENCODER_SOURCE_INDEX_SHA:
        raise ValueError("Invalid 50-layer encoder derivation receipt")
    source_names = {f"model-{i:05d}-of-00014.safetensors" for i in (*range(1, 12), 14)}
    pure_names = {f"model-{i:05d}-of-00014.safetensors" for i in range(1, 11)}
    if set(receipt["source_files"]) != source_names or set(receipt["derived_files"]) != H3_ENCODER_MIXED_SHARDS:
        raise ValueError("Unexpected source/derived encoder shard names")
    for base, files in ((root, receipt["source_files"]), (dest, receipt["derived_files"])):
        for name, ident in files.items():
            path = base / name
            stat = path.stat()
            if stat.st_size != ident["bytes"] or stat.st_mtime_ns != ident["mtime_ns"]:
                raise ValueError(f"Verified encoder shard changed: {name}")
            if verify_payload and base == dest and file_sha(path) != ident["sha256"]:
                raise ValueError(f"Verified derived encoder shard SHA-256 mismatch: {name}")

    config, idx = dest / "config.json", dest / "model.safetensors.index.json"
    if file_sha(config) != receipt["config_sha256"] or file_sha(idx) != receipt["index_sha256"]:
        raise ValueError("Verified encoder metadata changed")
    if json.loads(config.read_text())["text_config"]["num_hidden_layers"] != 50:
        raise ValueError("Expected a 50-layer encoder configuration")
    index = json.loads(idx.read_text())["weight_map"]
    if set(index.values()) != pure_names | H3_ENCODER_MIXED_SHARDS:
        raise ValueError("Incorrect 50-layer physical shard set")
    targets = {name: root / name if name in pure_names else dest / name for name in set(index.values())}
    seen = {}
    for name, path in targets.items():
        with path.open("rb") as stream:
            _, header = read_singularity_header(stream)
        for key in header:
            if key == "__metadata__":
                continue
            if key in seen:
                raise ValueError("Duplicate 50-layer encoder tensor")
            seen[key] = name
    layers = sorted(int(k.split(".")[3]) for k in seen if re.fullmatch(
        r"model.language_model.layers.\d+.input_layernorm.weight", k))
    if (seen != index or len(seen) != 902 or layers != list(range(50))
            or any(k in seen for k in ("lm_head.weight", "model.language_model.norm.weight"))):
        raise ValueError("H3 requires exactly the official 50-layer, pre-norm encoder tensors")
    targets.update({"config.json": config, "model.safetensors.index.json": idx})
    view.mkdir(parents=True, exist_ok=True)
    for name, target in targets.items():
        link = view / name
        if not link.is_symlink():
            if link.exists():
                raise ValueError("Unexpected existing file in local encoder view")
            try:
                link.symlink_to(target)
            except FileExistsError:
                pass
        if not link.is_symlink() or link.resolve() != target.resolve():
            raise ValueError("Unexpected local encoder view target")
    if {path.name for path in view.iterdir()} != set(targets):
        raise ValueError("Unexpected extra files in local encoder view")
    return view


def complete_sharded_encoder(root):
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        return False
    try:
        shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        return bool(shards) and all((root / name).is_file() and (root / name).stat().st_size > 0 for name in shards)
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        return False


def advanced_encoder(spec, *, download=False):
    size = spec["plato"]
    if size != "off":
        rev = PLATO[size][0]
        donor = MODELS / "text_encoders" / f"Qwen3-VL-{size.upper()}-Instruct-{rev[:12]}"
        if download:
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=f"Qwen/Qwen3-VL-{size.upper()}-Instruct", revision=rev,
                              local_dir=str(donor), allow_patterns=["*.safetensors", "*.json"])
        if not (donor / "config.json").is_file() or not (
            (donor / "model.safetensors").is_file() or (donor / "model.safetensors.index.json").is_file()
        ):
            raise FileNotFoundError(f"Missing donor encoder at {donor}")
        if (donor / "model.safetensors.index.json").is_file() and not complete_sharded_encoder(donor):
            raise FileNotFoundError(f"Incomplete donor encoder shard set: {donor}")
        return donor
    item = (BASE, BASE_REV, H3_ENCODER_FILE, "", "model", "")
    try:
        original = asset_path(item)
    except FileNotFoundError:
        original = None
    if original is not None:
        return validate_h3_encoder_file(original, verify_payload=download)
    # The manifest namespace is separate from the legacy flat/cache paths.
    for candidate in sorted((SHARED_HF_ROOT / "full").glob(f"*/{BASE}/{BASE_REV}/model/{H3_ENCODER_FILE}")):
        if candidate.is_file():
            return validate_h3_encoder_file(candidate, verify_payload=download)
    if (H3_ENCODER_DERIVED / "manifest.json").is_file():
        return encoder50_view(verify_payload=download)
    # Never fall back to the full 64-layer Pika encoder: matching dimensions
    # alone are insufficient because Tela encodes every visible layer.
    if not download:
        raise FileNotFoundError("Missing verified 50-layer MiniMax-H3 encoder; run CPU preparation first")
    return validate_h3_encoder_file(asset_path(item, download=True), verify_payload=True)


@app.function(image=PREP_IMAGE, volumes={"/volume": VOLUME}, timeout=7200, startup_timeout=600, retries=0)
def prepare_advanced(spec: dict):
    dit, files = advanced_assets(spec)
    resolved = {k: str(asset_path(v, download=True)) for k, v in files.items()}
    if spec["operation"] == SINGULARITY_OP:
        checkpoint = Path(resolved["checkpoint"])
        if dit == "bf16":
            counts = check_singularity_bf16_layout(checkpoint)
            print(f"Singularity CPU layout preflight: {counts} unpruned tensors accepted", flush=True)
        else:
            count = check_singularity_quant_layout(checkpoint)
            print(f"Singularity CPU quant-layout preflight: {count} INT8 matrices accepted", flush=True)
    resolved["encoder"] = str(advanced_encoder(spec, download=True))
    if spec.get("warm_benchmark"):
        checkpoint = Path(resolved["checkpoint"])
        resolved["warm_preflight"] = {
            **singularity_checkpoint_receipt("bf16"),
            "mtime_ns": checkpoint.stat().st_mtime_ns,
        }
    VOLUME.commit()
    return resolved


def advanced_command(spec, paths, output, prompt_file, source=None, mask=None, storyboard=None, source_has_audio=False):
    dit, _ = advanced_assets(spec)
    kind, op = spec["kind"], spec["operation"]
    image = kind == "image"
    cmd = ["tela", "render", "--checkpoint", str(paths["checkpoint"]), "--text-encoder", str(paths["encoder"]),
           "--quant", f"dit={dit}", "--quant", "text=bf16", "--preview", "off", "--lora", "none",
           "--spark", "on" if spec["spark"] else "off", "--seed", str(spec["seed"])]
    for key, flag in (("image_vae", "image-vae"), ("video_vae", "video-vae"), ("audio_vae", "audio-vae"),
                      ("plato_key", "plato-key"), ("dwd", "dwd-adapter")):
        if key in paths:
            cmd += ["--" + flag, str(paths[key])]
    if "video_vae" in paths:
        cmd += ["--video-vae-decode", str(paths["video_vae"]), "--quant", "vae-video-dec=fp16", "--quant", "vae-video-enc=fp16"]
    if "lora" in paths:
        cmd += ["--lora", str(paths["lora"]) + ":1.0:fold"]
    if spec["attention"] != "auto":
        cmd += ["--quant", "attn=" + spec["attention"]]
    if spec["step_cache"] != "off":
        cmd += ["--step-cache", spec["step_cache"]]
    if spec["spectral"] != "off":
        cmd += ["--spectral", spec["spectral"]]
    if op == "pi-h3":
        cmd += ["--sampler", "piflow", "--steps", str(spec["steps"] or 4), "--shift", "12/3", "--cfg", "1.0"]
    elif op == SINGULARITY_OP:
        cmd += ["--sampler", "euler", "--steps", "50", "--shift", "12/3", "--cfg", "1.0",
                "--quant", "attn-dense=f16", "--step-cache", "off", "--spectral", "off",
                "--ref-cache", "off", "--ref-tokens", "full"]
    elif op == "anyflow2":
        cmd += ["--sampler", "euler", "--steps", "4", "--shift", "12/3", "--cfg", "1.0"]
    elif op == "extend":
        cmd += ["--sampler", "euler", "--shift", "6/3", "--cfg", "1.0", "--knots", EXTEND_SPEC]
    elif "lora" in paths:
        cmd += ["--sampler", "lcm", "--cfg", "1.0", "--knots", P_SPEC]
    elif image:
        cmd += ["--sampler", "euler", "--cfg", "1.0"]
        if spec["steps"]:
            cmd += ["--steps", str(spec["steps"])]
    else:
        cmd += ["--sampler", "euler", "--steps", str(spec["steps"] or 25), "--shift", "6/3",
                "--cfg", "4.5", "--prompt-neg", "blurry, distorted, low quality"]
    if image:
        cmd += ["--frames", "1", "--audio", "none"]
    elif op not in {"dub", "inpaint", "facefix", "shots"}:
        cmd += ["--frames", str(spec["frames"]), "--audio", "generate"]
    if spec["size"]:
        cmd += ["--size", spec["size"]]
    elif op in {"generate", "pi-h3", "shots", "anyflow2", SINGULARITY_OP}:
        cmd += ["--size", "2048x1152" if image else "864x480"]
    if op == "shots":
        cmd += ["--shots", "@" + str(storyboard), "--frames", "124", "--audio", "generate"]
    else:
        cmd += ["--prompt", "@" + str(prompt_file)]
    if op == SINGULARITY_OP:
        if source is None:
            raise ValueError("Singularity V3 requires one image reference")
        cmd += ["--ref", str(source) + ":match"]
    elif op == "extend":
        cmd += ["--extend", f"{source}:{spec['extend_frames']}"]
    elif op == "dub":
        cmd += ["--dub", str(source)]
    elif op in {"inpaint", "facefix"}:
        cmd += ["--canvas", str(source), "--mask", f"{mask}:feather={spec['feather']}",
                "--denoise", str(spec["denoise"])]
        if op == "facefix":
            cmd += ["--facefix", "on"]
        # Tela auto resolves canvas audio; explicit preservation avoids silent edits.
        if not image:
            cmd += ["--audio", str(source) if source_has_audio else "none"]
    return cmd + ["-o", str(output)]



def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def media_receipt(value, extensions):
    path = Path(value).expanduser().resolve()
    suffix, size = path.suffix.lower(), path.stat().st_size
    if not path.is_file() or suffix not in extensions or not 0 < size <= MAX_MEDIA_BYTES:
        raise ValueError(f"Expected a nonempty supported media file <=512 MiB: {path}")
    return path, {"suffix": suffix, "bytes": size, "sha256": file_sha(path)}


def validate_media(spec, source, mask):
    kind, op = spec["kind"], spec["operation"]
    need_source = op in {"extend", "dub", "inpaint", "facefix", SINGULARITY_OP}
    need_mask = op in {"inpaint", "facefix"}
    if bool(source) != need_source or bool(mask) != need_mask:
        raise ValueError(f"{op}: source={need_source}, mask={need_mask}")
    source_extensions = IMAGE_SUFFIXES if kind == "image" or op == SINGULARITY_OP else VIDEO_SUFFIXES
    mask_extensions = IMAGE_SUFFIXES | (VIDEO_SUFFIXES if kind == "video" else set())
    total = 0
    for item, extensions in ((source, source_extensions), (mask, mask_extensions)):
        if not item:
            continue
        if (not isinstance(item, dict) or set(item) != {"suffix", "bytes", "sha256"}
                or item["suffix"] not in extensions or type(item["bytes"]) is not int
                or not 0 < item["bytes"] <= MAX_MEDIA_BYTES
                or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])):
            raise ValueError("Invalid media receipt")
        total += item["bytes"]
    if total > MAX_MEDIA_BYTES:
        raise ValueError("Combined input media exceed 512 MiB")


def run_key(run_id):
    if not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("Invalid H3 run ID")
    return f"{RUN_ROOT}/{run_id}"


def verify_input(directory, name, receipt):
    if not receipt:
        return None
    path = directory / (name + receipt["suffix"])
    if path.stat().st_size != receipt["bytes"] or file_sha(path) != receipt["sha256"]:
        raise ValueError(f"Staged {name} differs from local upload")
    return path


def check_media_geometry(path, kind):
    """Check actual video/image streams; bound source duration and decode size."""
    result = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                             "stream=codec_type,width,height:format=duration", "-of", "json", str(path)],
                            capture_output=True, text=True, check=True, timeout=30)
    info = json.loads(result.stdout)
    video = next((x for x in info.get("streams", []) if x.get("codec_type") == "video"), None)
    if not video or video["width"] <= 0 or video["height"] <= 0:
        raise ValueError(f"No readable image/video stream in {path.name}")
    if video["width"] * video["height"] > (17_000_000 if kind == "image" else 4_200_000):
        raise ValueError("Source resolution exceeds image/video budget")
    if kind == "video" and path.suffix in VIDEO_SUFFIXES:
        duration = float(info.get("format", {}).get("duration", "nan"))
        if not math.isfinite(duration) or not 0 < duration <= 45:
            raise ValueError("Source video must have a bounded duration <=45 s")
    return any(x.get("codec_type") == "audio" for x in info.get("streams", []))


def video_packet_hash(path):
    """FFmpeg hash muxer hashes encoded packets with stream copy, not decoded pixels."""
    return subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
                           "-c", "copy", "-f", "hash", "-hash", "sha256", "-"],
                          capture_output=True, text=True, check=True, timeout=120).stdout.strip()


def singularity_video_metrics(path):
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,width,height,nb_frames,avg_frame_rate,duration,sample_rate,channels:format=duration",
         "-of", "json", str(path)], capture_output=True, text=True, check=True, timeout=30).stdout)
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    audio = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    if not video or not audio:
        raise RuntimeError("Singularity V3 must emit a video and generated audio")
    frames = video.get("nb_frames")
    metrics = dict(width=video["width"], height=video["height"],
                   actual_frames=int(frames) if frames and frames.isdecimal() else None,
                   fps=video.get("avg_frame_rate"), duration=float(info["format"]["duration"]),
                   audio_sample_rate=audio.get("sample_rate"), audio_channels=audio.get("channels"))
    try:
        fps = Fraction(metrics["fps"])
    except (ValueError, TypeError, ZeroDivisionError):
        fps = None
    # Only this fixed Singularity benchmark has this delivery contract; H3
    # editing and normal generation retain their own frame/audio settings.
    if ((metrics["width"], metrics["height"], metrics["actual_frames"], fps,
         metrics["audio_sample_rate"], metrics["audio_channels"]) != (864, 480, 124, 24, "32000", 2)
        or not math.isfinite(metrics["duration"]) or not 0 < metrics["duration"] <= 45):
        raise RuntimeError(f"Unexpected Singularity benchmark media: {metrics}")
    return metrics


def run_singularity_command(command, env, log_path):
    import threading
    stop, samples = threading.Event(), []
    def sample():
        while not stop.is_set():
            try:
                raw = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                               "--format=csv,noheader,nounits"], text=True, timeout=5)
                samples.append(int(raw.strip()))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            stop.wait(0.5)
    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    start = time.perf_counter()
    try:
        with log_path.open("xb") as log:
            subprocess.run(command, env=env, check=True, timeout=1050, stdout=log, stderr=subprocess.STDOUT)
    finally:
        stop.set()
        monitor.join(timeout=6)
    return dict(cli_wall_seconds=time.perf_counter() - start, peak_gpu_memory_mib=max(samples, default=None),
                gpu_sample_count=len(samples), gpu_sample_interval_seconds=0.5)


def normalize_tela_prompt_file_text(text):
    """Match Tela CLI @file normalization before the raw HTTP prompt is sent."""
    if "\0" in text:
        raise ValueError("Prompt must not contain NUL")
    text.encode("utf-8")
    return text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n").rstrip(" \t\r\n")


def singularity_warm_request(spec, paths, source, work_dir):
    """Keep CLI model options; put only request-specific fields into the native HTTP job."""
    validate_advanced(spec)
    if not spec.get("warm_benchmark") or not source:
        raise ValueError("Warm benchmark requires BF16 and one image reference")
    # advance_command is the single source for precision, codec and scheduler flags.
    cli = advanced_command(spec, paths, "unused.mp4", "unused.txt", source)
    request_fields = {"--seed", "--size", "--frames", "--audio", "--prompt", "--ref", "-o"}
    command = ["tela", "serve"]
    for index in range(2, len(cli), 2):
        if cli[index] not in request_fields:
            command.extend(cli[index:index + 2])
    command += ["--listen", "127.0.0.1:8765", "--allow-local-paths", "--preload-codecs", "on",
                "--work-dir", str(work_dir), "--max-queue", "2"]
    body = dict(prompt=normalize_tela_prompt_file_text(spec["prompt"]), refs=[str(source) + ":match"], size="864x480",
                frames=124, seed=42, audio="generate", preview=False, steps=50, cfg=1.0,
                sampler="euler", shift="12/3")
    return command, body


def checked_warm_checkpoint(verification):
    """CPU prepare already hashed; re-check the exact revision file's metadata on mount."""
    path = SINGULARITY_ROOT.parent / "bf16" / SINGULARITY_BF16_FILE
    expected = singularity_checkpoint_receipt("bf16")
    if not isinstance(verification, dict) or any(verification.get(k) != v for k, v in expected.items()):
        raise ValueError("Warm benchmark is missing successful BF16 CPU preflight")
    stat = path.stat()
    if stat.st_size != expected["checkpoint_bytes"] or stat.st_mtime_ns != verification.get("mtime_ns"):
        raise ValueError("BF16 checkpoint changed since CPU preflight; do not render")
    return path


def resource_snapshot():
    """Container observations, not estimates from the Modal resource request."""
    values = {}
    for name, v2, v1 in (("host_current_bytes", "memory.current", "memory.usage_in_bytes"),
                           ("host_peak_bytes", "memory.peak", "memory.max_usage_in_bytes"),
                           ("host_limit_bytes", "memory.max", "memory.limit_in_bytes")):
        values[name] = None
        for path in (Path("/sys/fs/cgroup") / v2, Path("/sys/fs/cgroup/memory") / v1):
            try:
                raw = path.read_text().strip()
                values[name] = int(raw) if raw.isdecimal() else raw
                break
            except OSError:
                pass
    return values


def run_singularity_warm(spec, paths, src, source, run_id, key, run_directory,
                         worker_started, asset_verify_seconds):
    """One local server, two sequential identical jobs, bounded by the same Modal worker."""
    import threading
    log_path = run_directory / "tela.log"
    deadline = worker_started + SINGULARITY_GPU_TIMEOUT - 60
    stop, samples = threading.Event(), []

    def sample():
        while not stop.is_set():
            try:
                raw = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                               "--format=csv,noheader,nounits"], text=True, timeout=5)
                samples.append((time.perf_counter(), int(raw.strip())))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            stop.wait(0.5)

    def call(path, data=None, binary=False, method=None):
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            raise TimeoutError("Warm Tela benchmark deadline exceeded")
        if proc.poll() is not None:
            raise RuntimeError(f"Tela server exited with {proc.returncode}")
        return request(path, data, timeout=min(30, remaining), binary=binary, method=method)

    outcomes = []
    startup = time.perf_counter()
    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    proc = None
    try:
        with tempfile.TemporaryDirectory(prefix="tela-warm-") as d, log_path.open("xb") as log:
            command, body = singularity_warm_request(spec, paths, src, d)
            hub = CACHE if any(CACHE.glob("models--*")) else CACHE / "hub"
            env = dict(os.environ, TELA_MODELS=str(MODELS), COMFYUI_MODELS=str(MODELS),
                       HF_HUB_CACHE=str(hub), HF_HOME=str(CACHE), TELA_OFFLINE="1", HF_HUB_OFFLINE="1")
            proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            while True:
                try:
                    ready = call("/readyz")
                    if ready.get("ready"):
                        break
                except (OSError, RuntimeError):
                    if proc.poll() is not None or time.perf_counter() >= deadline:
                        raise
                if time.perf_counter() >= deadline:
                    raise TimeoutError("Tela server startup exceeded deadline")
                time.sleep(0.5)
            startup_seconds = time.perf_counter() - startup
            startup_health = call("/health")
            startup_resource = resource_snapshot()
            if not startup_health.get("residency", {}).get("preload_requested"):
                raise RuntimeError("Tela server did not accept codec preload setting")
            for index in (1, 2):
                output = run_directory / f"result-{index}.mp4"
                partial = run_directory / f"result-{index}.part.mp4"
                if output.exists() or partial.exists():
                    raise FileExistsError("Warm benchmark run output already exists")
                started = time.perf_counter()
                log_start = log_path.stat().st_size
                job = call("/v1/videos", body)
                job_id = job.get("id")
                if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", job_id):
                    raise RuntimeError("Tela HTTP returned invalid job ID")
                route = "/v1/videos/" + job_id
                while True:
                    status = call(route)
                    if status["status"] == "completed":
                        break
                    if status["status"] in {"failed", "error", "cancelled", "canceled"}:
                        raise RuntimeError(status.get("error") or status["status"])
                    time.sleep(0.5)
                completed = time.perf_counter()
                if status.get("model") != SINGULARITY_BF16_FILE:
                    raise RuntimeError("Warm Tela job did not use the pinned BF16 model")
                data = call(route + "/content", binary=True)
                downloaded = time.perf_counter()
                if not 0 < len(data) <= MAX_MEDIA_BYTES:
                    raise RuntimeError("Warm Tela output exceeds media bounds")
                partial.write_bytes(data)
                receipt = output_receipt(partial, "video")
                receipt.update(singularity_video_metrics(partial))
                partial.replace(output)
                health = call("/health")
                if health.get("renders") != startup_health.get("renders", 0) + index:
                    raise RuntimeError("Warm Tela server did not report exactly one render per HTTP job")
                result = dict(receipt, index=index, job_id=job_id, output_key=f"{key}/{output.name}",
                              generation_wall_seconds=completed - started,
                              request_elapsed_seconds=status.get("elapsed_s"),
                              native_stage_ms=status.get("tela"), native_model=status["model"],
                              content_download_seconds=downloaded - completed,
                              health=health, resource=resource_snapshot(),
                              log_start=log_start, log_end=log_path.stat().st_size,
                              peak_gpu_memory_mib=max((m for t, m in samples if started <= t <= completed), default=None))
                (run_directory / f"result-{index}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
                outcomes.append(result)
                call(route, binary=True, method="DELETE")
            # explicitly terminate inside temporary dir before cleaning server artifacts
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        stop.set()
        monitor.join(timeout=6)
    result = dict(status="completed", run_id=run_id, operation=SINGULARITY_OP, version=TAG,
                  warm_benchmark=True, **singularity_checkpoint_receipt("bf16"),
                  reference_sha256=source["sha256"],
                  effective_prompt_sha256=hashlib.sha256(normalize_tela_prompt_file_text(spec["prompt"]).encode("utf-8")).hexdigest(),
                  seed=42, steps=50, cfg=1.0, shift="12/3",
                  sampler="euler", requested_frames=124, requested_size="864x480",
                  loader_note="Tela synthesizes rank-8 AdaLN for unpruned H3 checkpoints",
                  asset_verify_seconds=asset_verify_seconds,
                  modal_region=os.getenv("MODAL_REGION"), memory_request_mib=49152,
                  memory_cap_explicit=None, cpu_request=4, startup_seconds=startup_seconds,
                  startup_health=startup_health, startup_resource=startup_resource,
                  final_resource=resource_snapshot(), peak_gpu_memory_mib=max((m for _, m in samples), default=None),
                  gpu_sample_count=len(samples), gpu_sample_interval_seconds=0.5,
                  log_key=f"{key}/tela.log", records=outcomes,
                  worker_elapsed_before_commit_seconds=time.perf_counter() - worker_started)
    (run_directory / "receipt.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    VOLUME.commit()
    return result


def persist_singularity_failure(run_directory, error):
    """Best effort on native/validation failure; never mask the original error."""
    try:
        log_path = run_directory / "tela.log"
        if log_path.is_file():
            with log_path.open("rb") as stream:
                stream.seek(max(0, log_path.stat().st_size - 16384))
                print("Tela native log tail (up to 16 KiB):", stream.read(16384).decode("utf-8", errors="replace"), flush=True)
        result = {"status": "failed", "error_type": type(error).__name__,
                  "error": str(error)[:2048], "log": "tela.log" if log_path.is_file() else None}
        (run_directory / "failure.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    except Exception as diagnostic_error:
        print(f"Could not save Tela failure diagnostics: {diagnostic_error}", flush=True)
    try:
        VOLUME.commit()
    except Exception as commit_error:
        print(f"Could not commit Tela failure diagnostics: {commit_error}", flush=True)


def output_receipt(path, kind):
    size = path.stat().st_size
    if not 0 < size <= MAX_MEDIA_BYTES:
        raise RuntimeError(f"H3 output is empty or exceeds 512 MiB: {size}")
    with path.open("rb") as f:
        header = f.read(12)
    if kind == "image" and not header.startswith(b"\x89PNG\r\n\x1a\n"):
        raise RuntimeError("Invalid PNG output")
    if kind == "video" and header[4:8] != b"ftyp":
        raise RuntimeError("Invalid MP4 output")
    return {"bytes": size, "sha256": file_sha(path)}


@app.function(image=IMAGE, gpu="RTX-PRO-6000", memory=49152, cpu=4,
              volumes={"/volume": VOLUME}, timeout=3600, startup_timeout=600,
              scaledown_window=10, max_containers=1, min_containers=0,
              buffer_containers=0, single_use_containers=True, retries=0)
def render_advanced(spec: dict, run_id: str, source: dict, mask: dict):
    worker_started = time.perf_counter()
    validate_advanced(spec)
    validate_media(spec, source, mask)
    key = run_key(run_id)
    run_directory = Path("/volume") / key
    run_directory.mkdir(parents=True, exist_ok=True)
    try:
        return _render_advanced_worker(spec, run_id, source, mask, worker_started, key, run_directory)
    except Exception as error:
        if spec["operation"] == SINGULARITY_OP:
            persist_singularity_failure(run_directory, error)
        raise


def _render_advanced_worker(spec, run_id, source, mask, worker_started, key, run_directory):
    src = verify_input(run_directory, "source", source)
    msk = verify_input(run_directory, "mask", mask)
    source_has_audio = check_media_geometry(src, "image" if spec["operation"] == SINGULARITY_OP else spec["kind"]) if src else False
    if msk:
        check_media_geometry(msk, spec["kind"])
    asset_started = time.perf_counter()
    dit, files = advanced_assets(spec)
    warm = spec.get("warm_benchmark", False)
    paths = {k: (checked_warm_checkpoint(spec.get("warm_preflight")) if warm and k == "checkpoint" else asset_path(item))
             for k, item in files.items()}
    paths["encoder"] = advanced_encoder(spec)
    asset_verify_seconds = time.perf_counter() - asset_started
    if warm:
        return run_singularity_warm(spec, paths, src, source, run_id, key, run_directory,
                                    worker_started, asset_verify_seconds)
    suffix = ".png" if spec["kind"] == "image" else ".mp4"
    output = run_directory / ("result" + suffix)
    temporary = run_directory / ("result.part" + suffix)
    if output.exists() or temporary.exists():
        raise FileExistsError("H3 run ID already has an output; choose a fresh run")
    with tempfile.TemporaryDirectory(prefix="tela-h3-") as d:
        directory = Path(d)
        prompt_file = directory / "prompt.txt"
        prompt_file.write_text(spec["prompt"], encoding="utf-8")
        storyboard = directory / "storyboard.json"
        if spec["operation"] == "shots":
            storyboard.write_text(json.dumps(validate_shots(spec["shots"]), ensure_ascii=False), encoding="utf-8")
        command = advanced_command(spec, paths, temporary, prompt_file, src, msk, storyboard, source_has_audio)
        hub = CACHE if any(CACHE.glob("models--*")) else CACHE / "hub"
        env = dict(os.environ, TELA_MODELS=str(MODELS), COMFYUI_MODELS=str(MODELS),
                   HF_HUB_CACHE=str(hub), HF_HOME=str(CACHE), TELA_OFFLINE="1", HF_HUB_OFFLINE="1")
        start = time.perf_counter()
        benchmark = {}
        if spec["operation"] == SINGULARITY_OP:
            log_path = run_directory / "tela.log"
            benchmark = run_singularity_command(command, env, log_path)
            benchmark.update(singularity_video_metrics(temporary), **singularity_checkpoint_receipt(dit),
                             reference_sha256=source["sha256"], seed=42, steps=50, cfg=1.0, shift="12/3",
                             effective_prompt_sha256=hashlib.sha256(normalize_tela_prompt_file_text(spec["prompt"]).encode("utf-8")).hexdigest(),
                             asset_verify_seconds=asset_verify_seconds, modal_region=os.getenv("MODAL_REGION"),
                             sampler="euler", requested_frames=124, requested_size="864x480",
                             loader_note="Tela synthesizes rank-8 AdaLN for unpruned H3 checkpoints",
                             log_key=f"{key}/tela.log")
        else:
            subprocess.run(command, env=env, check=True, timeout=3300)
        receipt = output_receipt(temporary, spec["kind"])
        output_has_audio = check_media_geometry(temporary, spec["kind"])
        if spec["operation"] == "dub":
            if not output_has_audio or video_packet_hash(src) != video_packet_hash(temporary):
                raise RuntimeError("Dubbing did not preserve the encoded video or did not produce audio")
        elif spec["operation"] in {"inpaint", "facefix"} and spec["kind"] == "video":
            if output_has_audio != source_has_audio:
                raise RuntimeError("Video edit unexpectedly changed audio track presence")
        temporary.replace(output)
        result = dict(receipt, seconds=time.perf_counter() - start, run_id=run_id,
                      output_key=f"{key}/{output.name}", operation=spec["operation"], version=TAG, **benchmark)
        if spec["operation"] == SINGULARITY_OP:
            result["worker_elapsed_before_commit_seconds"] = time.perf_counter() - worker_started
        (run_directory / "receipt.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        VOLUME.commit()
        return result


def download_verified(volume, receipt, output, kind):
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".", suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            for chunk in volume.read_file(receipt["output_key"]):
                stream.write(chunk)
        actual = output_receipt(temporary, kind)
        if actual != {k: receipt[k] for k in ("sha256", "bytes")}:
            raise RuntimeError("H3 output failed SHA-256/size verification")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def run_advanced_local(spec, source_path, mask_path, *, prepare_only=False):
    validate_advanced(spec)
    candidate = spec["operation"] == SINGULARITY_OP
    if prepare_only:
        if not candidate or source_path or mask_path:
            raise ValueError("--prepare-only requires Singularity V3; omit source and mask")
        started = time.perf_counter()
        paths = prepare_advanced.with_options(region=SINGULARITY_REGION, retries=0,
                                              volumes={"/volume": VOLUME}).remote(spec)
        result = dict(status="prepared", region=SINGULARITY_REGION, prepare_seconds=time.perf_counter() - started,
                      gpu_called=False, assets=paths, **singularity_checkpoint_receipt(spec["dit"]))
        print(json.dumps(result), flush=True)
        return result
    extensions = IMAGE_SUFFIXES if spec["kind"] == "image" or spec["operation"] == SINGULARITY_OP else VIDEO_SUFFIXES
    source_file, source = media_receipt(source_path, extensions) if source_path else (None, {})
    mask_file, mask = media_receipt(mask_path, IMAGE_SUFFIXES | VIDEO_SUFFIXES) if mask_path else (None, {})
    validate_media(spec, source, mask)
    run_id = uuid.uuid4().hex
    key = run_key(run_id)
    print(f"H3 advanced run ID: {run_id}", flush=True)
    preparation = prepare_advanced.with_options(region=SINGULARITY_REGION, retries=0, volumes={"/volume": VOLUME}) if candidate else prepare_advanced
    prepare_started = time.perf_counter()
    prepared = preparation.remote(spec)
    prepare_seconds = time.perf_counter() - prepare_started
    if spec.get("warm_benchmark"):
        spec = dict(spec, warm_preflight=prepared["warm_preflight"])
    if source or mask:
        with VOLUME.batch_upload() as batch:
            if source:
                batch.put_file(str(source_file), f"{key}/source{source['suffix']}")
            if mask:
                batch.put_file(str(mask_file), f"{key}/mask{mask['suffix']}")
    renderer = render_advanced.with_options(region=SINGULARITY_REGION, timeout=SINGULARITY_GPU_TIMEOUT,
                                            retries=0, volumes={"/volume": VOLUME}) if candidate else render_advanced
    remote_started = time.perf_counter()
    result = renderer.remote(spec, run_id, source, mask)
    if candidate:
        result.update(prepare_seconds=prepare_seconds, remote_wall_seconds=time.perf_counter() - remote_started)
    directory = Path(__file__).resolve().parents[2] / "outputs" / "minimax-h3-tela" / spec["operation"]
    directory.mkdir(parents=True, exist_ok=True)
    if spec.get("warm_benchmark"):
        records = result.get("records", [])
        if result.get("run_id") != run_id or len(records) != 2 or not result.get("warm_benchmark"):
            raise RuntimeError("Warm benchmark receipt does not match submitted run")
        for index, record in enumerate(records, 1):
            if record.get("index") != index or record.get("output_key") != f"{key}/result-{index}.mp4":
                raise RuntimeError("Warm benchmark media receipt does not match submitted run")
            output = directory / f"{run_id}-{index}.mp4"
            download_verified(VOLUME, record, output, "video")
            output.with_suffix(".metrics.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        (directory / f"{run_id}.metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)
        return result
    output = directory / (run_id + (".png" if spec["kind"] == "image" else ".mp4"))
    expected = f"{key}/result{output.suffix}"
    if result.get("run_id") != run_id or result.get("output_key") != expected:
        raise RuntimeError("H3 receipt does not match submitted run")
    download_verified(VOLUME, result, output, spec["kind"])
    output.with_suffix(".metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(dict(result, output=str(output))), flush=True)


@app.local_entrypoint()
def main(prompt: str = "", kind: str = "video", size: str = "", seed: int = 1101,
         frames: int = 124, benchmark: bool = False, count: int = 2, operation: str = "generate",
         source: str = "", mask: str = "", shots: str = "", extend_frames: int = 39,
         denoise: float = 0.65, feather: int = 12, plato: str = "off", step_cache: str = "off",
         spectral: str = "off", spark: bool = False, dit: str = "auto", attention: str = "auto",
         steps: int = 0, image_vae: str = "minimax", prepare_only: bool = False, warm_benchmark: bool = False):
    if warm_benchmark and (operation != SINGULARITY_OP or dit != "bf16" or count != 2):
        raise ValueError("--warm-benchmark requires full Singularity V3 BF16, exactly two requests")
    if prepare_only and operation != SINGULARITY_OP:
        raise ValueError("--prepare-only is available for the Singularity V3 candidate")
    if operation not in {"inpaint", "facefix"} and (denoise != 0.65 or feather != 12):
        raise ValueError("--denoise and --feather are edit-only")
    if operation != "extend" and extend_frames != 39:
        raise ValueError("--extend-frames requires --operation extend")
    advanced = (operation != "generate" or source or mask or shots or plato != "off" or step_cache != "off"
                or spectral != "off" or spark or dit != "auto" or attention != "auto" or steps or image_vae != "minimax")
    if advanced:
        if benchmark:
            raise ValueError("benchmark is for the original warm-server path, not standalone advanced render")
        if shots and operation != "shots":
            raise ValueError("--shots requires --operation shots")
        if operation == "shots" and not shots:
            raise ValueError("--operation shots requires --shots path.json")
        spec = dict(kind=kind, operation=operation, prompt=prompt or ("CPU preparation only" if prepare_only else ""),
                    size=size, seed=seed, frames=frames,
                    shots=read_shots(shots) if shots else [], extend_frames=extend_frames, denoise=denoise,
                    feather=feather, plato=plato, step_cache=step_cache, spectral=spectral, spark=spark,
                    dit=dit, attention=attention, steps=steps, image_vae=image_vae, warm_benchmark=warm_benchmark)
        return run_advanced_local(spec, source, mask, prepare_only=prepare_only)
    assets(kind)
    if benchmark and (type(count) is not int or count < 1):
        raise ValueError("Benchmark count must be positive")
    if not prompt.strip():
        raise ValueError("Prompt is required")
    print(f"Preparing {kind}", flush=True)
    t0 = time.perf_counter()
    prepare.remote(kind)
    prepare_seconds = time.perf_counter()-t0
    print(f"Prepare completed in {prepare_seconds:.3f}s", flush=True)
    image = kind == "image"
    size = size or ("2048x1152" if image else "864x480")
    directory = Path(__file__).resolve().parents[2] / "outputs" / "minimax-h3-tela" / kind
    directory.mkdir(parents=True, exist_ok=True)
    if benchmark:
        directory = directory / uuid.uuid4().hex[:12]
        directory.mkdir()
        t0 = time.perf_counter()
        result = H3(kind=kind).benchmark.remote(prompt, size, seed, frames, count)
        result["sdk_total_seconds"] = time.perf_counter()-t0
        result.update(kind=kind, size=size, frames=1 if image else frames, prepare_seconds=prepare_seconds, steps=6 if image else 25, cfg=1.0 if image else 4.5)
        records = []
        for record, data in result.pop("records"):
            dest = directory / (str(record["index"]) + (".png" if image else ".mp4"))
            dest.write_bytes(data)
            records.append(dict(record, file=dest.name))
        result["records"] = records
        (directory / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)
        print(directory, flush=True)
        return
    data = H3(kind=kind).generate.remote(prompt, size, seed, frames)
    output = directory / (uuid.uuid4().hex + (".png" if image else ".mp4"))
    output.write_bytes(data)
    print(output)
