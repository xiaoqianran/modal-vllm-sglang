"""One bounded, private Tela/Pika source batch for RelayVSR A/B; CPU plan first."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import tempfile
import threading
import time
import modal

SOURCE = Path(__file__).with_name("app.py") if modal.is_local() else Path("/opt/tela_support.py")
loader = importlib.util.spec_from_file_location("tela_support", SOURCE)
h3 = importlib.util.module_from_spec(loader)
loader.loader.exec_module(h3)
IMAGE = h3.IMAGE.add_local_file(str(SOURCE), "/opt/tela_support.py") if modal.is_local() else h3.IMAGE
app = modal.App("relayvsr-ab-1228-pika-source")
OUTPUT = Path("/volume/inference/model-results/relayvsr-ab-1228/source")
WIDTH, HEIGHT, FRAMES, FPS = 1344, 768, 124, 24
SECONDS_LIMIT = 1800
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
SPEC = dict(kind="video", operation="shots", prompt="", size=f"{WIDTH}x{HEIGHT}",seed=31001,
            frames=FRAMES, shots=[{"prompt":"initialization","frames":FRAMES}],
            extend_frames=39,denoise=0.65,feather=12,plato="off",step_cache="off",
            spectral="off",spark=False,dit="auto",attention="auto",steps=0,
            image_vae="minimax",warm_benchmark=False)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def config(precision):
    return {"engine":h3.TAG,"model_revision":h3.BASE_REV,"variant":"Pika Ref2VA",
            "dit_precision":precision,"dit_pruned":precision=="int8",
            "text_precision":"bf16","adapter_precision":"bf16","video_vae_precision":"fp16",
            "sampler":"lcm","knots":h3.P_SPEC,"steps":6,"cfg":1.0,"spark":False,
            "width":WIDTH,"height":HEIGHT,"frames":FRAMES,"fps":FPS,
            "audio":"none","crf":12,"codec":"libx264","native_resolution":True}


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
            key=f"model.diffusion_model.blocks.{i}.{suffix}"
            if tensors.get(key,{}).get("shape")!=shape:
                raise ValueError("Missing complete BF16 block: "+key)
    return len(tensors)


ASSET_SIZES = {
    "diffusion_models/minimax_h3_ref2va_bf16.safetensors":66280487368,
    "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors":20970379616,
    "loras/pika_h3_flex_ref2va_v1_bf16.safetensors":1956172304,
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
    _,files=h3.advanced_assets(SPEC)
    paths={}
    precision="int8"
    reason="Verified Tela Pika Ref2VA pruned INT8 ConvRot checkpoint"
    item=(h3.BASE,h3.BASE_REV,"diffusion_models/minimax_h3_ref2va_bf16.safetensors","","model","")
    try:
        candidate=cached_asset(item)
        full_bf16_layout(candidate)
    except (FileNotFoundError,ValueError) as exc:
        reason += "; full BF16 unavailable or invalid in existing cache: " + str(exc)
    else:
        precision="bf16"
        paths["checkpoint"]=candidate
        reason="Exact pinned full unpruned BF16 Ref2VA candidate in cache; native BF16 H3 support (Pika combination not previously GPU-verified)"
    missing=[]
    for k,item in files.items():
        if k in paths:
            continue
        try: paths[k]=cached_asset(item)
        except FileNotFoundError: missing.append({"role":k,"repo":item[0],"revision":item[1],"file":item[2]})
    try:
        paths["encoder"]=h3.advanced_encoder(SPEC)
    except FileNotFoundError:
        item=(h3.BASE,h3.BASE_REV,"text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors","","model","")
        try: paths["encoder"]=cached_asset(item)
        except FileNotFoundError: missing.append({"role":"encoder","repo":item[0],"revision":item[1],"file":item[2]})
    if missing:
        print("SOURCE_CACHE_MISSING",json.dumps({"missing":missing,"present":{k:str(v) for k,v in paths.items()},"precision":precision,"reason":reason}),flush=True)
        raise FileNotFoundError("Required immutable source assets missing: "+json.dumps(missing))
    inventory={}
    for k,p in paths.items():
        files=[p] if p.is_file() else sorted(x for x in p.iterdir() if x.is_file())
        if not files:
            raise RuntimeError("Empty asset "+k)
        inventory[k]=[{"path":str(x),"bytes":x.stat().st_size,"mtime_ns":x.stat().st_mtime_ns} for x in files]
    return precision,reason,paths,inventory

def serve_command(paths,precision,workdir):
    cli=h3.advanced_command(SPEC,paths,"unused.mp4","unused.txt",storyboard="unused.json")
    cmd=["tela","serve","--listen","127.0.0.1:8765"]
    opts=cli[2:cli.index("--size")]
    for i in range(0,len(opts),2):
        if opts[i]=="--seed":
            continue
        cmd += [opts[i], ("dit="+precision) if opts[i+1]=="dit=int8" else opts[i+1]]
    return cmd+["--preload-codecs","on","--work-dir",str(workdir),"--max-queue","1"]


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


@app.function(image=IMAGE,volumes={"/volume":h3.VOLUME},cpu=2,memory=4096,timeout=240,
              startup_timeout=300,min_containers=0,max_containers=1,buffer_containers=0,
              retries=0,scaledown_window=2,single_use_containers=True)
def preflight():
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError("Source batch already exists")
    precision,reason,paths,inventory=resolve_assets()
    command=serve_command(paths,precision,"/tmp/tela-source")
    subprocess.run(["tela","--help"],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT,timeout=30)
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
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if any(OUTPUT.iterdir()):
        raise FileExistsError("Source directory not empty")
    results=[]; samples=[]; stop=threading.Event()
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
            for shot in SHOTS:
                if time.perf_counter()-start>SECONDS_LIMIT-90:
                    raise TimeoutError("Batch budget exhausted")
                t=time.perf_counter()
                job=h3.request("/v1/videos",dict(prompt=shot["prompt"],size=f"{WIDTH}x{HEIGHT}",
                    seed=shot["seed"],frames=FRAMES,audio="none",preview=False,crf=12,video_codec="libx264"),timeout=40)
                path="/v1/videos/"+job["id"]
                try:
                    while time.perf_counter()-t<240 and time.perf_counter()-start<SECONDS_LIMIT-60:
                        if proc.poll() is not None: raise RuntimeError("Tela exited during render")
                        status=h3.request(path,timeout=15)
                        if status["status"]=="completed":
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
                    result=dict(shot,path="/inference/model-results/relayvsr-ab-1228/source/"+shot["filename"],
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
        manifest={"schema_version":1,"status":"passed","configuration":config(precision),"files":results,
                  "gpu":gpu,"startup_seconds":startup,"total_seconds":time.perf_counter()-start,
                  "sampled_peak_vram_mib":max(samples) if samples else None,"gpu_samples":len(samples),
                  "cache_fingerprint":expected["fingerprint"],"request_digest":expected["request_digest"]}
        if len(results)!=10: raise RuntimeError("Expected ten complete outputs")
        temporary_manifest=OUTPUT/"manifest.json.part"
        with temporary_manifest.open("x",encoding="utf-8") as f:
            json.dump(manifest,f,indent=2,ensure_ascii=False)
            f.flush(); os.fsync(f.fileno())
        os.replace(temporary_manifest,OUTPUT/"manifest.json")
        h3.VOLUME.commit()
        return {"status":"passed","manifest_path":"/inference/model-results/relayvsr-ab-1228/source/manifest.json",
                "manifest_sha256":h3.file_sha(OUTPUT/"manifest.json"),"files":results,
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
    p.add_argument("--phase",choices=("preflight","gpu"),required=True)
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
        call=generate.spawn(expected) if args.phase=="gpu" else preflight.spawn()
        print("CALL_ID",call.object_id,flush=True)
        try: result=call.get(timeout=SECONDS_LIMIT+180 if args.phase=="gpu" else 300)
        except BaseException:
            call.cancel(terminate_containers=True); raise
    result.update(app_id=app.app_id,call_id=call.object_id)
    if args.phase=="preflight":
        with args.receipt.open("x",encoding="utf-8") as f: json.dump(result,f,indent=2)
    print("RESULT",json.dumps(result,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
