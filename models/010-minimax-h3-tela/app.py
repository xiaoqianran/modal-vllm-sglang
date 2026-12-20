import base64, json, os, subprocess, time, urllib.request, urllib.error, uuid
from pathlib import Path
import modal

VOLUME = modal.Volume.from_name("model-store", create_if_missing=False, version=2)
TAG = "v0.5.25"
ASSET = "https://github.com/sfumato-ai/tela/releases/download/v0.5.25/tela-linux-x86_64-cu134.tar.gz"
SHA256 = "62d5e86b78e9e5e2c40c1a6c0acdfcefac2e2d70e2834cec06b63f621abf3a59"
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


def cached(repo, name):
    direct = MODELS / name
    if direct.is_file():
        return direct
    for root in (CACHE, CACHE / "hub"):
        for path in sorted(root.glob("models--" + repo.replace("/", "--") + "/snapshots/*/" + name)):
            if path.is_file():
                return path
    return None


@app.function(image=PREP_IMAGE, volumes={"/volume": VOLUME}, timeout=7200)
def prepare(kind: str):
    from huggingface_hub import hf_hub_download
    repo, names = assets(kind)
    for name in names:
        found = cached(repo, name)
        if found:
            print(f"Cached: {found}", flush=True)
        else:
            print(f"Downloading {repo}/{name}", flush=True)
            hf_hub_download(repo, name, local_dir=str(MODELS))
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


@app.cls(image=IMAGE, gpu="RTX-PRO-6000", memory=49152, cpu=4,
         volumes={"/volume": VOLUME}, timeout=3600, scaledown_window=60, max_containers=1)
class H3:
    kind: str = modal.parameter()

    @modal.enter()
    def start(self):
        started = time.perf_counter()
        repo, names = assets(self.kind)
        checkpoint = cached(repo, names[0])
        encoder = MODELS / "text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors"
        if not encoder.is_file():
            encoder = Path("/volume/inference/models/002-pika-h3-flex/sglang/materialized_models/Pika-Labs__Pika-H3-Flex-f4ad197ea25b1ad1/FL2VA/text_encoder")
            if not (encoder / "model.safetensors.index.json").is_file():
                raise FileNotFoundError("Missing shared Qwen3-VL H3 BF16 text encoder")
        if not checkpoint or any(not cached(repo, name) for name in names[1:]):
            raise FileNotFoundError(f"Run prepare for {self.kind} before inference")
        cmd = ["tela", "serve", "--listen", "127.0.0.1:8765", "--checkpoint", str(checkpoint),
               "--text-encoder", str(encoder), "--quant", "text=bf16", "--lora", "none",
               "--preview", "off"]
        if self.kind == "image":
            cmd += ["--quant", "dit=int8", "--image-vae", str(cached(repo, names[1]))]
        else:
            cmd += ["--quant", "dit=bf16", "--quant", "vae-video-dec=fp16", "--spark", "off",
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

    @modal.exit()
    def stop(self):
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


@app.local_entrypoint()
def main(prompt: str, kind: str = "video", size: str = "", seed: int = 1101, frames: int = 124, benchmark: bool = False, count: int = 2):
    assets(kind)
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
