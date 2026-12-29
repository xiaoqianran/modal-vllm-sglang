"""Corrected ten-country source set: reuse the accepted Iceland sample, render nine new videos."""
from pathlib import Path
import argparse
import hashlib
import gzip
import importlib.util
import json
import os
import subprocess
import tempfile
import shutil
import threading
import time
import modal

SOURCE = Path(__file__).with_name("app.py") if modal.is_local() else Path("/opt/tela_support.py")
loader = importlib.util.spec_from_file_location("tela_support", SOURCE)
h3 = importlib.util.module_from_spec(loader)
loader.loader.exec_module(h3)
ENCODER_SOURCE = Path(__file__).with_name("pika_encoder50.py") if modal.is_local() else Path("/opt/pika_encoder50.py")
ENCODER_REF = Path(__file__).with_name("pika_encoder50.reference.json.gz") if modal.is_local() else Path("/opt/pika_encoder50.reference.json.gz")
encoder_loader = importlib.util.spec_from_file_location("pika_encoder50",ENCODER_SOURCE)
encoder50 = importlib.util.module_from_spec(encoder_loader)
encoder_loader.loader.exec_module(encoder50)
VERSION = "v0.6.1"
RELEASE_SHA = "f98abb5fc3c8865473b71198e2b5e3337b21c600a2b50ee260498bc363d81b42"
RELEASE = f"https://github.com/sfumato-ai/tela/releases/download/{VERSION}/tela-linux-x86_64-cu134.tar.gz"
IMAGE = (
    modal.Image.from_registry("python:3.12-slim-trixie")
    .apt_install("curl", "ca-certificates", "ffmpeg", "libstdc++6", "libgcc-s1", "libgomp1", "libnuma1",
                 "libatomic1", "libcurl4t64", "libssl3t64", "zlib1g", "libzstd1")
    .pip_install("modal==1.7.1")
    .run_commands(
        "mkdir -p /opt/tela", f"curl -fL --retry 3 -o /tmp/tela.tar.gz {RELEASE}",
        f"echo '{RELEASE_SHA}  /tmp/tela.tar.gz' | sha256sum -c -",
        "tar -xzf /tmp/tela.tar.gz -C /opt/tela",
        'TELA_BIN=$(find /opt/tela -type f -name tela | head -1); test -n "$TELA_BIN"; chmod +x "$TELA_BIN"; ln -sf "$TELA_BIN" /usr/local/bin/tela',
        "rm /tmp/tela.tar.gz",
    ).env({"PATH": "/opt/tela/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
           "LD_LIBRARY_PATH": "/opt/tela/lib:/opt/tela/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib64"})
)
if modal.is_local():
    IMAGE = (IMAGE.add_local_file(str(SOURCE), "/opt/tela_support.py")
             .add_local_file(str(ENCODER_SOURCE), "/opt/pika_encoder50.py")
             .add_local_file(str(ENCODER_REF), "/opt/pika_encoder50.reference.json.gz"))
app = modal.App("relayvsr-pika-fl2va-encoder50-corrected")
RESULT_DIR = "/inference/model-results/relayvsr-ab-1228/source-pika-t2va-encoder50-corrected"
OUTPUT = Path("/volume" + RESULT_DIR)
WIDTH, HEIGHT, FRAMES, FPS = 1344, 768, 124, 24
SECONDS_LIMIT = 720
ACCEPTED = Path("/volume/inference/model-results/relayvsr-ab-1228/source-pika-t2va-encoder50-sample")
ACCEPTED_MANIFEST_SHA = "20e8b4288458ce742b778e1c154a10ac3da6af22a459277dd3913668c1d1d0df"
ACCEPTED_VIDEO_SHA = "f209e43c72808cc87daa6022c6f7fec50d59b9be328f3cfda36d3a16eeaaad60"
FIXED = "Authentic photorealistic travel nature cinematography, slow stabilized camera, consistent physical movement, finely resolved natural textures, realistic daylight and color, no people, no animals in foreground, no text or watermark. Silent visual scene, no voice, no music, no soundtrack."
PLACES = [
    ("is-iceland", "Iceland", "Iceland Reynisfjara black volcanic beach, jagged basalt columns, white ocean surf rolling onto glittering black sand below coastal cliffs, slow lateral movement under overcast silver daylight."),
    ("jp-japan", "Japan", "Japan Yakushima ancient cedar forest, dense emerald moss-covered roots and tree bark, delicate ferns, thin mist drifting between enormous trees, slow forward movement through the forest."),
    ("ch-switzerland", "Switzerland", "Switzerland alpine lake beneath jagged snow-covered peaks, crystalline blue water ripples, tiny alpine wildflowers in the foreground, slow panoramic camera at sunrise."),
    ("nz-new-zealand", "New Zealand", "New Zealand Milford Sound, steep forested fjord mountains, thin waterfalls falling into deep blue-green water, low moving clouds, slow smooth camera tracking along the shore."),
    ("no-norway", "Norway", "Norway Lofoten coastal mountain landscape, sharp snow-dusted peaks towering above deep blue sea and rugged granite shore, golden late-afternoon sunlight, slow lateral cinematic movement."),
    ("cl-chile", "Chile", "Chile Atacama desert Valle de la Luna, undulating rust and ochre mineral ridges, wind-shaped rock layers and distant volcanic peaks, clean desert daylight, slow elevated forward camera."),
    ("na-namibia", "Namibia", "Namibia Sossusvlei Namib Desert, enormous sculpted red sand dunes, fine parallel wind ripples in foreground sand, contrasting shaded slopes, long dawn shadows, gentle camera glide."),
    ("ca-canada", "Canada", "Canada Moraine Lake in the Rocky Mountains, glacial turquoise water with subtle reflections, detailed conifer forest and gray mountain rocks, calm morning light, slow forward camera."),
    ("id-indonesia", "Indonesia", "Indonesia Raja Ampat tropical limestone karst islands rising from translucent turquoise ocean, green tropical vegetation, sunlight sparkling on small waves, slow aerial coastal pass."),
    ("us-united-states", "United States", "United States Zion National Park, towering reddish sandstone canyon walls, layered rock strata, a clear shallow river with ripples and scattered desert plants, slow ground-level forward camera in natural sunlight."),
]
SHOTS = [
    {"index": i, "filename": f"{i:02}-{slug}.mp4", "country": country,
     "prompt": prompt + " " + FIXED, "seed": 31000+i}
    for i, (slug,country,prompt) in enumerate(PLACES,1)
]
AMBIENCE = ("Natural ocean and wind ambience only.", "Natural forest wind and leaf rustle only.",
            "Natural gentle water ripples and alpine wind only.", "Natural waterfall and fjord ambience only.",
            "Natural coastal wind and ocean ambience only.", "Natural quiet desert wind only.",
            "Natural desert wind and sand movement only.", "Natural lake and forest wind ambience only.",
            "Natural tropical coastal waves and breeze only.", "Natural flowing river and canyon wind only.")
for shot, ambience in zip(SHOTS, AMBIENCE):
    shot["prompt"] = ("integrated_multimodal_description: [Shot 1] " + shot["prompt"] +
                      "\n\noverall_soundscape: " + ambience + " No speech." +
                      "\n\nnon_diegetic_music: N/A")
SPEC = dict(kind="video", operation="generate", prompt=SHOTS[0]["prompt"], size=f"{WIDTH}x{HEIGHT}",seed=31001,
            frames=FRAMES, shots=[],
            extend_frames=39,denoise=0.65,feather=12,plato="off",step_cache="off",
            spectral="off",spark=False,dit="auto",attention="auto",steps=0,
            image_vae="minimax",warm_benchmark=False)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def config(precision):
    return {"engine":VERSION,"release_sha256":RELEASE_SHA,"model_revision":h3.BASE_REV,"variant":"Pika FL2VA t2va","encoder_layers":50,"encoder_canonical_sha256":encoder50.REF_FILE_SHA,
            "dit_precision":precision,"dit_pruned":precision=="int8",
            "text_precision":"bf16","adapter_precision":"bf16","video_vae_precision":"fp16",
            "sampler":"lcm","knots":h3.P_SPEC,"steps":6,"cfg":1.0,"spark":False,
            "width":WIDTH,"height":HEIGHT,"frames":FRAMES,"fps":FPS,
            "audio":"silent delivery", "native_audio":"generate","crf":12,"codec":"libx264","native_resolution":True}


def full_bf16_layout(path):
    with path.open("rb") as f:
        _,header=h3.read_singularity_header(f)
    tensors={k:v for k,v in header.items() if k!="__metadata__"}
    if path.stat().st_size < 60_000_000_000 or not tensors:
        raise ValueError("BF16 candidate too small for full 33B checkpoint")
    if any(v["dtype"] not in {"BF16","F32"} or k.endswith(("adaln_t_table",".comfy_quant",".weight_scale"))
           for k,v in tensors.items()):
        raise ValueError("BF16 candidate contains quantized/pruned tensors")
    for i in range(50):
        for suffix,shape in (("adaln_proj.linear.weight",[96768,2688]),("attn.qkv_proj.weight",[21504,5376])):
            key=f"blocks.{i}.{suffix}"
            if tensors.get(key,tensors.get("model.diffusion_model."+key,{})).get("shape")!=shape:
                raise ValueError("Missing complete BF16 block: "+key)
    return len(tensors)


ASSET_SIZES = {
    "diffusion_models/minimax_h3_fl2va_bf16.safetensors":66280487368,
    "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors":20970379616,
    "loras/pika_h3_flex_fl2va_v1_bf16.safetensors":1956172304,
    "vae/minimax_h3_audio_vae_fp32.safetensors":605254808,
    "vae/minimax_h3_video_vae_fp16.safetensors":5207808496,
    "text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors":51506295256,
}


def sized_asset(path, name):
    if path.stat().st_size!=ASSET_SIZES[name]:
        raise ValueError("Pinned HF file size mismatch: "+name)
    return path


def cached_asset(item):
    try:
        return sized_asset(h3.asset_path(item),item[2])
    except FileNotFoundError:
        repo,rev,name,*_=item
        # Same immutable snapshot may already be published by modal-benchmark.
        candidates=sorted(Path("/volume/inference/shared-hf/full").glob(f"*/{repo}/{rev}/model/{name}"))
        candidates += [Path("/volume/inference/shared-hf")/repo/rev/"model"/name]
        for path in candidates:
            if path.is_file() and path.stat().st_size>0:
                return sized_asset(path,name)
        raise


def resolve_assets():
    _,files=h3.advanced_assets(dict(SPEC,dit="int8"))
    files["lora"]=(h3.BASE,h3.BASE_REV,"loras/pika_h3_flex_fl2va_v1_bf16.safetensors","","model","")
    paths={}
    precision="int8"
    reason="Matched Pika FL2VA pruned INT8 ConvRot candidate (not GPU-verified)"
    item=(h3.BASE,h3.BASE_REV,"diffusion_models/minimax_h3_fl2va_bf16.safetensors","","model","")
    try:
        candidate=cached_asset(item)
        full_bf16_layout(candidate)
    except (FileNotFoundError,ValueError) as exc:
        reason += "; full BF16 unavailable or invalid in existing cache: " + str(exc)
    else:
        precision="bf16"
        paths["checkpoint"]=candidate
        reason="Exact pinned full unpruned BF16 FL2VA candidate in cache (Pika combination not GPU-verified)"
    missing=[]
    for k,item in files.items():
        if k in paths:
            continue
        try: paths[k]=cached_asset(item)
        except FileNotFoundError: missing.append({"role":k,"repo":item[0],"revision":item[1],"file":item[2]})
    # No fallback to the 64-layer full HF text encoder. H3 requires layer 50
    # pre-norm, and Tela's regular encoder runs every physically visible layer.
    paths["encoder"]=encoder50.open_view(encoder50.SOURCE,encoder50.DEST,encoder50.VIEW)
    if missing:
        print("SOURCE_CACHE_MISSING",json.dumps({"missing":missing,"present":{k:str(v) for k,v in paths.items()},"precision":precision,"reason":reason}),flush=True)
        raise FileNotFoundError("Required immutable source assets missing: "+json.dumps(missing))
    validate_lora_layout(paths["checkpoint"],paths["lora"])
    inventory={}
    for k,p in paths.items():
        files=[p] if p.is_file() else sorted(x for x in p.iterdir() if x.is_file())
        if not files:
            raise RuntimeError("Empty asset "+k)
        inventory[k]=[{"path":str(x),"bytes":x.stat().st_size,"mtime_ns":x.stat().st_mtime_ns} for x in files]
    return precision,reason,paths,inventory

def validate_lora_layout(checkpoint, adapter):
    with checkpoint.open("rb") as base_file, adapter.open("rb") as lora_file:
        _,base=h3.read_singularity_header(base_file)
        _,lora=h3.read_singularity_header(lora_file)
    meta=lora.pop("__metadata__",{})
    if meta.get("converted_layout")!="comfyui_minimax_h3" or meta.get("baked_scale")!="1.0":
        raise ValueError("Wrong converted Pika adapter layout")
    targets=[]
    for key,a in lora.items():
        if not key.endswith(".lora_A.weight"):
            continue
        b=lora[key.replace(".lora_A.weight",".lora_B.weight")]
        target=key.removeprefix("diffusion_model.").replace(".lora_A.weight",".weight")
        rank,inp=a["shape"]
        out,rk=b["shape"]
        if rank!=rk or base.get(target,{}).get("shape")!=[out,inp] or a["dtype"]!="BF16" or b["dtype"]!="BF16":
            raise ValueError("Pika FL2VA adapter/checkpoint matrix mismatch: "+target)
        targets.append(target)
    if len(lora)!=416 or len(set(targets))!=208:
        raise ValueError("Incomplete Pika FL2VA adapter")


def serve_command(paths,precision,workdir):
    if "fl2va" not in paths["checkpoint"].name or paths["lora"].name!="pika_h3_flex_fl2va_v1_bf16.safetensors":
        raise ValueError("T2VA requires both the FL2VA checkpoint and FL2VA Pika adapter")
    return ["tela","serve","--listen","127.0.0.1:8765",
            "--checkpoint",str(paths["checkpoint"]),"--text-encoder",str(paths["encoder"]),
            "--quant","dit="+precision,"--quant","text=bf16","--preview","off",
            "--lora","none","--lora",str(paths["lora"])+":1.0:fold",
            "--video-vae",str(paths["video_vae"]),"--video-vae-decode",str(paths["video_vae"]),
            "--audio-vae",str(paths["audio_vae"]),"--quant","vae-video-dec=fp16",
            "--quant","vae-video-enc=fp16","--sampler","lcm","--shift","12/3",
            "--cfg","1.0","--knots",h3.P_SPEC,"--spark","off","--preload-codecs","on",
            "--work-dir",str(workdir),"--max-queue","1"]


def silence_if_needed(path):
    rows=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries","stream=codec_type","-of","json",
                                    str(path)],text=True,timeout=30))["streams"]
    if not any(r["codec_type"]=="audio" for r in rows):
        return path,False
    silent=path.with_suffix(".silent.mp4")
    subprocess.run(["ffmpeg","-v","error","-xerror","-i",str(path),"-map","0:v:0","-c:v","copy",
                    "-an","-movflags","+faststart",str(silent)],check=True,timeout=90)
    return silent,True


def probe(path):
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-show_entries",
        "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_read_frames,duration:format=duration",
        "-of","json",str(path)],text=True,timeout=90))
    streams=info["streams"]
    if len(streams)!=1 or streams[0]["codec_type"]!="video":
        raise RuntimeError("Source must contain one silent video stream")
    v=streams[0]
    if (v["width"],v["height"],v["avg_frame_rate"],int(v["nb_read_frames"])) != (WIDTH,HEIGHT,"24/1",FRAMES):
        raise RuntimeError("Unexpected source geometry/frames: "+str(v))
    subprocess.run(["ffmpeg","-v","error","-xerror","-i",str(path),"-f","null","-"],
                   check=True,timeout=120)
    return {"width":WIDTH,"height":HEIGHT,"fps":FPS,"frames":FRAMES,"duration":float(info["format"]["duration"]),
            "codec":v["codec_name"],"audio":False}


@app.function(image=IMAGE,volumes={"/volume":h3.VOLUME},cpu=4,memory=8192,timeout=1200,
              startup_timeout=300,min_containers=0,max_containers=1,buffer_containers=0,
              retries=0,scaledown_window=2,single_use_containers=True)
def prepare_encoder():
    result=encoder50.prepare(encoder50.SOURCE,encoder50.DEST,gzip.decompress(ENCODER_REF.read_bytes()))
    h3.VOLUME.commit()
    view=encoder50.open_view(encoder50.SOURCE,encoder50.DEST,encoder50.VIEW)
    print("ENCODER50_PREPARED",json.dumps({k:v for k,v in result.items() if k!="slice_sha256"}),flush=True)
    return {"status":"passed","physical_layers":50,"physical_tensors":902,"canonical_sha256":result["canonical_file_sha256"],
            "copied_tensor_bytes":result["copied_tensor_bytes"],"seconds":result["seconds"],
            "manifest_sha256":h3.file_sha(encoder50.DEST/"manifest.json")}


def existing_ice():
    manifest=OUTPUT/"ice-receipt.json"
    if not manifest.is_file() or {p.name for p in OUTPUT.iterdir()}!={"01-is-iceland.mp4","ice-receipt.json"}:
        raise RuntimeError("Expected only the verified reused Iceland video")
    rec=json.loads(manifest.read_text())
    if (rec["sha256"]!=ACCEPTED_VIDEO_SHA or rec["prompt"]!=SHOTS[0]["prompt"] or
            rec["seed"]!=SHOTS[0]["seed"] or h3.file_sha(OUTPUT/rec["filename"])!=ACCEPTED_VIDEO_SHA):
        raise RuntimeError("Accepted Iceland sample identity changed")
    return rec


@app.function(image=IMAGE,volumes={"/volume":h3.VOLUME},cpu=2,memory=4096,timeout=180,
              startup_timeout=300,min_containers=0,max_containers=1,buffer_containers=0,
              retries=0,scaledown_window=2,single_use_containers=True)
def reuse_ice():
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError("Corrected output directory already exists")
    if h3.file_sha(ACCEPTED/"manifest.json")!=ACCEPTED_MANIFEST_SHA:
        raise RuntimeError("Accepted source manifest changed")
    old=json.loads((ACCEPTED/"manifest.json").read_text())
    rec=old["files"][0]
    if len(old["files"])!=1 or rec["prompt"]!=SHOTS[0]["prompt"] or rec["seed"]!=SHOTS[0]["seed"]:
        raise RuntimeError("Accepted Iceland is not exactly the same planned source")
    src=ACCEPTED/rec["filename"]
    if h3.file_sha(src)!=ACCEPTED_VIDEO_SHA or probe(src)["audio"]:
        raise RuntimeError("Accepted Iceland payload changed")
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with src.open("rb") as inp, (OUTPUT/rec["filename"]).open("xb") as out:
        shutil.copyfileobj(inp,out,8*1024*1024)
    rec=dict(rec,path=RESULT_DIR+"/"+rec["filename"],reused_visual_sample=True)
    with (OUTPUT/"ice-receipt.json").open("x",encoding="utf-8") as f:
        json.dump(rec,f,indent=2)
    existing_ice()
    h3.VOLUME.commit()
    return {"status":"passed","reused_sha256":rec["sha256"],"bytes":rec["bytes"],
            "transferred_by_cpu":True,"path":rec["path"]}


@app.function(image=IMAGE,volumes={"/volume":h3.VOLUME},cpu=2,memory=4096,timeout=240,
              startup_timeout=300,min_containers=0,max_containers=1,buffer_containers=0,
              retries=0,scaledown_window=2,single_use_containers=True)
def preflight():
    existing_ice()
    precision,reason,paths,inventory=resolve_assets()
    command=serve_command(paths,precision,"/tmp/tela-source")
    subprocess.run(["tela","--help"],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT,timeout=30)
    # Native dry-run checks the exact corrected route without allocating a GPU.
    opts=command[4:command.index("--preload-codecs")]
    dry=["tela","render",*opts,"--size",f"{WIDTH}x{HEIGHT}","--frames",str(FRAMES),
         "--audio","generate","--prompt",SHOTS[0]["prompt"],"--dry-run"]
    dry += ["--seed",str(SHOTS[0]["seed"])]
    result=subprocess.run(dry,check=True,capture_output=True,text=True,timeout=90)
    plan=json.loads(result.stdout)
    if (plan.get("dry_run"), plan.get("preset_auto"), plan.get("seed"),plan.get("prompt"),
        plan.get("width"),plan.get("height"),plan.get("frames"),plan.get("refs"),plan.get("shots_count")) != (
        True,False,SHOTS[0]["seed"],SHOTS[0]["prompt"],WIDTH,HEIGHT,FRAMES,[],0):
        raise RuntimeError("Native dry-run differs from intended semantic sample")
    if "text-encoder="+str(paths["encoder"]) not in plan["options"]:
        raise RuntimeError("Native dry-run did not select verified 50-layer encoder")
    encoder_manifest=json.loads((encoder50.DEST/"manifest.json").read_text())
    for name,ident in encoder_manifest["derived_files"].items():
        if h3.file_sha(encoder50.DEST/name)!=ident["sha256"]:
            raise RuntimeError("Independent readback SHA mismatch: "+name)
    print("NATIVE_DRY_RUN",json.dumps(plan),flush=True)
    subprocess.run(["ffprobe","-version"],check=True,stdout=subprocess.DEVNULL,timeout=30)
    result={"status":"passed","precision":precision,"reason":reason,"configuration":config(precision),
            "fingerprint":digest(inventory),"request_digest":digest(SHOTS),"asset_inventory":inventory,
            "command":command}
    print("SOURCE_PREFLIGHT",json.dumps(result),flush=True)
    return result


@app.function(image=IMAGE,gpu="RTX-PRO-6000",volumes={"/volume":h3.VOLUME},cpu=8,memory=98304,
              timeout=SECONDS_LIMIT,startup_timeout=300,min_containers=0,max_containers=1,
              buffer_containers=0,retries=0,scaledown_window=2,single_use_containers=True)
def generate(expected):
    start=time.perf_counter()
    precision,reason,paths,inventory=resolve_assets()
    if expected["fingerprint"]!=digest(inventory) or expected["request_digest"]!=digest(SHOTS) or expected["configuration"]!=config(precision):
        raise RuntimeError("CPU preflight identity changed")
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader,nounits"],text=True).strip()
    if "\n" in gpu or "RTX PRO 6000" not in gpu:
        raise RuntimeError("Unexpected GPU "+gpu)
    results=[existing_ice()]; samples=[]; stop=threading.Event()
    def monitor():
        while not stop.is_set():
            try:
                samples.append(int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True,timeout=8).strip()))
            except (OSError,ValueError,subprocess.SubprocessError):
                pass
            stop.wait(1)
    thread=threading.Thread(target=monitor,daemon=True); thread.start()
    proc=None
    try:
        with tempfile.TemporaryDirectory(prefix="pika-source-") as tmp, (OUTPUT/"tela.log").open("xb") as log:
            command=serve_command(paths,precision,tmp)
            hub=h3.CACHE if any(h3.CACHE.glob("models--*")) else h3.CACHE/"hub"
            env=dict(os.environ,TELA_OFFLINE="1",HF_HUB_OFFLINE="1",TELA_MODELS=str(h3.MODELS),
                     COMFYUI_MODELS=str(h3.MODELS),HF_HUB_CACHE=str(hub),HF_HOME=str(h3.CACHE))
            proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
            while time.perf_counter()-start<360:
                if proc.poll() is not None: raise RuntimeError("Tela startup exited")
                try:
                    if h3.request("/readyz",timeout=2).get("ready"): break
                except (OSError,RuntimeError,ValueError): pass
                time.sleep(.5)
            else: raise TimeoutError("Tela startup deadline")
            startup=time.perf_counter()-start
            print("SOURCE_READY",json.dumps({"gpu":gpu,"precision":precision,"seconds":startup}),flush=True)
            for shot in SHOTS[1:]:
                if time.perf_counter()-start>SECONDS_LIMIT-90:
                    raise TimeoutError("Batch budget exhausted")
                t=time.perf_counter()
                job=h3.request("/v1/videos",dict(prompt=shot["prompt"],size=f"{WIDTH}x{HEIGHT}",
                    seed=shot["seed"],frames=FRAMES,audio="generate",preview=False,crf=12,video_codec="libx264"),timeout=40)
                if job.get("prompt")!=shot["prompt"] or not job.get("id"):
                    raise RuntimeError("Tela prompt echo or job identity mismatch")
                path="/v1/videos/"+job["id"]
                try:
                    while time.perf_counter()-t<240 and time.perf_counter()-start<SECONDS_LIMIT-60:
                        if proc.poll() is not None: raise RuntimeError("Tela exited during render")
                        status=h3.request(path,timeout=15)
                        if status["status"]=="completed":
                            if status.get("prompt")!=shot["prompt"] or status.get("id")!=job["id"]:
                                raise RuntimeError("Tela completed job prompt/id mismatch")
                            raw=h3.request(path+"/content",binary=True,timeout=45)
                            break
                        if status["status"] in {"failed","error","cancelled","canceled"}:
                            raise RuntimeError(str(status.get("error",status["status"]))[:1000])
                        time.sleep(.4)
                    else: raise TimeoutError("Shot deadline "+shot["filename"])
                    if not 0<len(raw)<=h3.MAX_MEDIA_BYTES: raise RuntimeError("Invalid MP4 payload")
                    request_seconds=time.perf_counter()-t
                    staged=Path(tmp)/shot["filename"]; staged.write_bytes(raw)
                    staged,audio_stripped=silence_if_needed(staged)
                    meta=probe(staged)
                    raw=staged.read_bytes()
                    dest=OUTPUT/shot["filename"]
                    with dest.open("xb") as out: out.write(raw)
                    result=dict(shot,path=RESULT_DIR+"/"+shot["filename"], job_id=job["id"], prompt_sha256=hashlib.sha256(shot["prompt"].encode()).hexdigest(),
                                bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),render_seconds=time.perf_counter()-t,
                                request_wall_seconds=request_seconds,native_audio_stripped=audio_stripped,**meta)
                    results.append(result)
                    h3.VOLUME.commit()
                    print("SOURCE_DONE",json.dumps(result,ensure_ascii=False),flush=True)
                finally:
                    try: h3.request(path,method="DELETE",binary=True,timeout=5)
                    except (OSError,RuntimeError): pass
            # Close log writer and server before publishing manifest.
            proc.terminate()
            try: proc.wait(10)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
        stop.set(); thread.join(10)
        manifest={"schema_version":1,"status":"visual_review_required","configuration":config(precision),"files":results,
                  "gpu":gpu,"startup_seconds":startup,"total_seconds":time.perf_counter()-start,
                  "sampled_peak_vram_mib":max(samples) if samples else None,"gpu_samples":len(samples),
                  "cache_fingerprint":expected["fingerprint"],"request_digest":expected["request_digest"]}
        if len(results)!=10: raise RuntimeError("Expected accepted Iceland and nine new outputs")
        temporary_manifest=OUTPUT/"candidate-manifest.json.part"
        with temporary_manifest.open("x",encoding="utf-8") as f:
            json.dump(manifest,f,indent=2,ensure_ascii=False)
            f.flush(); os.fsync(f.fileno())
        os.replace(temporary_manifest,OUTPUT/"candidate-manifest.json")
        h3.VOLUME.commit()
        return {"status":"visual_review_required","manifest_path":RESULT_DIR+"/candidate-manifest.json",
                "manifest_sha256":h3.file_sha(OUTPUT/"candidate-manifest.json"),"files":results,
                "gpu":gpu,"startup_seconds":startup,"total_seconds":manifest["total_seconds"],
                "sampled_peak_vram_mib":manifest["sampled_peak_vram_mib"],"configuration":manifest["configuration"]}
    except BaseException as exc:
        (OUTPUT/"failure.json").write_text(json.dumps({"status":"failed","completed":results,"error":str(exc)[:2000],
            "gpu":gpu,"sampled_peak_vram_mib":max(samples) if samples else None},indent=2),encoding="utf-8")
        h3.VOLUME.commit()
        raise
    finally:
        stop.set(); thread.join(10)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try: proc.wait(10)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("reuse-ice","preflight","gpu","encoder-prepare"),required=True)
    p.add_argument("--receipt",type=Path,required=True)
    p.add_argument("--execute",action="store_true")
    args=p.parse_args()
    if not args.execute:
        print(json.dumps({"plan":config("int8"),"shots":SHOTS,"gpu_timeout":SECONDS_LIMIT},indent=2))
        return
    if any(os.getenv(k) for k in ("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET","MODAL_SERVER_URL")):
        p.error("Unexpected Modal overrides")
    os.environ.update(MODAL_PROFILE="zhangchenzer",MODAL_ENVIRONMENT="main")
    if modal.Workspace.from_context().hydrate().name!="zhangchenzer":
        raise RuntimeError("Wrong Modal workspace")
    expected=json.loads(args.receipt.read_text(encoding="utf-8")) if args.phase=="gpu" else None
    if expected is not None and expected["status"]!="passed":
        raise RuntimeError("CPU preflight must pass")
    with modal.enable_output(),app.run(environment_name="main"):
        print("APP_ID",app.app_id,flush=True)
        call=generate.spawn(expected) if args.phase=="gpu" else (prepare_encoder.spawn() if args.phase=="encoder-prepare" else (reuse_ice.spawn() if args.phase=="reuse-ice" else preflight.spawn()))
        print("CALL_ID",call.object_id,flush=True)
        try: result=call.get(timeout=SECONDS_LIMIT+180 if args.phase=="gpu" else (1500 if args.phase=="encoder-prepare" else 300))
        except BaseException:
            call.cancel(terminate_containers=True); raise
    result.update(app_id=app.app_id,call_id=call.object_id)
    if args.phase in {"encoder-prepare","preflight","reuse-ice"}:
        with args.receipt.open("x",encoding="utf-8") as f: json.dump(result,f,indent=2)
    print("RESULT",json.dumps(result,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
