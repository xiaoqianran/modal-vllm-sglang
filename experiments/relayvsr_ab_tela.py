"""Bounded same-source RelayVSR X4 benchmark with Tela native BF16."""
import hashlib
import json
import math
import os
import queue
import re
import signal
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path

import modal

VERSION = "v0.6.1"
RELEASE_SHA = "f98abb5fc3c8865473b71198e2b5e3337b21c600a2b50ee260498bc363d81b42"
RELEASE = f"https://github.com/sfumato-ai/tela/releases/download/{VERSION}/tela-linux-x86_64-cu134.tar.gz"
ORIGINAL_REV = "751954dc8adf34aa1d636a39fc548b9089703c85"
ORIGINAL_SHA = "638acb6a27c17ba87b2e66a1770f17e61a99ad87cfff6fa3d3e05c2d57f2eb98"
FLASH_SHA = "7b8b8c99275fd5c4501b0589cc7b4c4506456a5df83160ef4e207e147b30f714"
ROOT = Path("/volume")
MODEL_DIR = ROOT / "sr-models/relayvsr-x4"
WAN = MODEL_DIR / "wan.safetensors"
FLASH = MODEL_DIR / "flash.safetensors"
DERIVED = MODEL_DIR / "tela-relayvsr-x4-bf16.safetensors"
RECEIPT = MODEL_DIR / "tela-relayvsr-x4-bf16.json"
RUN = ROOT / "inference/model-results/relayvsr-ab-1228"
SRC = RUN / "source-pika-t2va-encoder50-corrected"
DEST = RUN / "tela-encoder50-corrected"
FILTER = "crop=5376:3024:0:24,scale=3840:2160:flags=lanczos"
ENV = {
    "PATH": "/opt/tela/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
    "LD_LIBRARY_PATH": "/opt/tela/lib:/opt/tela/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib64",
    "TELA_OFFLINE": "1", "HF_HUB_OFFLINE": "1", "TELA_MODELS": "/volume/sr-models/relayvsr-x4",
}
VOLUME = modal.Volume.from_name("model-store", create_if_missing=False, version=2)
IMAGE = (
    modal.Image.from_registry("python:3.12-slim-trixie")
    .apt_install("curl", "ca-certificates", "ffmpeg", "libstdc++6", "libgcc-s1",
                 "libgomp1", "libnuma1", "libatomic1", "libcurl4t64", "libssl3t64", "zlib1g", "libzstd1")
    .pip_install("modal==1.7.1")
    .run_commands(
        "mkdir -p /opt/tela", f"curl -fL --retry 3 -o /tmp/tela.tar.gz {RELEASE}",
        f"echo '{RELEASE_SHA}  /tmp/tela.tar.gz' | sha256sum -c -",
        "tar -xzf /tmp/tela.tar.gz -C /opt/tela",
        'TELA_BIN=$(find /opt/tela -type f -name tela | head -1); test -n "$TELA_BIN"; chmod +x "$TELA_BIN"; ln -sf "$TELA_BIN" /usr/local/bin/tela',
        "rm /tmp/tela.tar.gz",
    ).env(ENV)
)
app = modal.App("relayvsr-ab-1228-tela-encoder50-corrected")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_header(path):
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if not 0 < n < 1_000_000:
            raise RuntimeError("unexpected Safetensors header size")
        header = json.loads(f.read(n))
    return header, n + 8


def map_key(k):
    """One-to-one WAN Diffusers keys -> RelayVSR native/Comfy layout."""
    if k.startswith("blocks."):
        return (k.replace(".attn1.", ".self_attn.").replace(".attn2.", ".cross_attn.")
                .replace(".to_q.", ".q.").replace(".to_k.", ".k.")
                .replace(".to_v.", ".v.").replace(".to_out.0.", ".o.")
                .replace(".ffn.net.0.proj.", ".ffn.0.").replace(".ffn.net.2.", ".ffn.2.")
                .replace(".norm2.", ".norm3.").replace(".scale_shift_table", ".modulation"))
    for src, dst in {
        "condition_embedder.text_embedder.linear_1.": "text_embedding.0.",
        "condition_embedder.text_embedder.linear_2.": "text_embedding.2.",
        "condition_embedder.time_embedder.linear_1.": "time_embedding.0.",
        "condition_embedder.time_embedder.linear_2.": "time_embedding.2.",
        "condition_embedder.time_proj.": "time_projection.1.",
        "lq_proj.out_proj.": "lq_proj_in.linear.",
        "lq_proj.": "lq_proj_in.",
        "proj_out.": "head.head.",
        "prompt_embeds": "positive_conditioning",
        "scale_shift_table": "head.modulation",
    }.items():
        if k.startswith(src):
            return dst + k[len(src):]
    return k


def remap_header(header):
    result = {"__metadata__": dict(header.get("__metadata__", {}))}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        n = map_key(k)
        if n in result or v["dtype"] != "BF16":
            raise RuntimeError(f"unexpected tensor: {k}")
        record = dict(v)
        shape = list(v["shape"])
        if k == "prompt_embeds":
            if shape != [1, 512, 4096]:
                raise RuntimeError("unexpected positive conditioning shape")
            shape = shape[1:]
        elif k in {"lq_proj.norm1.weight", "lq_proj.norm2.weight"}:
            if shape[1:] != [1, 1]:
                raise RuntimeError("unexpected LQ norm shape")
            shape = shape[:1]
        record["shape"] = shape
        if math.prod(shape) != math.prod(v["shape"]):
            raise RuntimeError(f"reshape loses elements: {k}")
        if record["data_offsets"][1] - record["data_offsets"][0] != math.prod(shape)*2:
            raise RuntimeError(f"payload size mismatch: {k}")
        result[n] = record
    if len(result) != 835:
        raise RuntimeError("unexpected tensor count")
    shape_map = {k: v["shape"] for k,v in result.items() if k != "__metadata__"}
    shape_sha = hashlib.sha256(json.dumps(shape_map,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    if shape_sha != "cdb761365a35d1eb53a3f5391aa1d27a0a01fbd3382b0b6bd9ad67464abda39c":
        raise RuntimeError("mapped key/shape schema differs from independent Comfy X4 header")
    # The original header was cross-checked against Comfy-Org's pinned X4
    # INT8 header: all 834 semantic keys and shapes match after this remap.
    # Only BF16 original payload is used, never the quantized checkpoint.
    return result


def write_json(path, value):
    tmp = path.with_name("." + path.name + ".partial")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def prepare_checkpoint():
    for path, expected_size, expected_sha in ((WAN,10066399024,ORIGINAL_SHA),(FLASH,127759784,FLASH_SHA)):
        if path.stat().st_size != expected_size or sha(path) != expected_sha:
            raise RuntimeError(f"upstream artifact integrity failure: {path.name}")
    src_header, src_offset = read_header(WAN)
    new_header = remap_header(src_header)
    serial = json.dumps(new_header,separators=(",",":")).encode()
    serial += b" " * ((-len(serial)) % 8)
    payload_hash = hashlib.sha256()
    if DERIVED.exists():
        existing_header, offset = read_header(DERIVED)
        if existing_header != new_header:
            raise RuntimeError("existing derived checkpoint has incompatible schema; do not overwrite")
        with WAN.open("rb") as a, DERIVED.open("rb") as b:
            a.seek(src_offset)
            b.seek(offset)
            while chunk := a.read(16*1024*1024):
                if b.read(len(chunk)) != chunk:
                    raise RuntimeError("existing derived payload differs")
                payload_hash.update(chunk)
            if b.read(1):
                raise RuntimeError("existing derived has extra payload")
    else:
        temporary = DERIVED.with_suffix(".partial")
        if temporary.exists():
            raise FileExistsError(temporary)
        try:
            with WAN.open("rb") as a, temporary.open("xb") as b:
                a.seek(src_offset)
                b.write(struct.pack("<Q", len(serial)))
                b.write(serial)
                while chunk := a.read(16*1024*1024):
                    b.write(chunk)
                    payload_hash.update(chunk)
                b.flush()
                os.fsync(b.fileno())
            # Read back and verify the remapped file's whole tensor region.
            with temporary.open("rb") as f:
                f.seek(8+len(serial))
                if hashlib.file_digest(f,"sha256").hexdigest() != payload_hash.hexdigest():
                    raise RuntimeError("derived payload verification failed")
            os.replace(temporary, DERIVED)
        finally:
            temporary.unlink(missing_ok=True)
    receipt = {
        "original_revision": ORIGINAL_REV, "original_sha256": ORIGINAL_SHA,
        "flash_sha256": FLASH_SHA, "derived_sha256": sha(DERIVED),
        "derived_bytes": DERIVED.stat().st_size,
        "tensor_count": 834, "tensor_dtype": "BF16",
        "payload_sha256": payload_hash.hexdigest(),
        "numeric_conversion": False, "tela_version": VERSION,
        "tela_release_sha256": RELEASE_SHA,
    }
    return receipt


def render_command(source, target):
    return ["tela", "render", "-i", str(source), "--upscaler",
            f"{DERIVED}:x4:quant=bf16:vae={FLASH}:detail=1.0:interval=15:seed=42",
            "--crf", "0", "--pix-fmt", "yuv420p", "--video-codec", "libx264",
            "--video-preset", "ultrafast", "-o", str(target)]


@app.function(image=IMAGE, cpu=8, memory=24576, timeout=1200,
              startup_timeout=600, retries=0, max_containers=1, volumes={"/volume": VOLUME})
def prepare():
    VOLUME.reload()
    started = time.perf_counter()
    receipt = prepare_checkpoint()
    with tempfile.TemporaryDirectory() as tmp:
        source, target = Path(tmp)/"fixture.mp4", Path(tmp)/"result.mp4"
        subprocess.run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i",
                        "testsrc2=size=1344x768:rate=24:duration=0.125",
                        "-c:v","libx264","-pix_fmt","yuv420p",str(source)], check=True, timeout=60)
        proc = subprocess.run(render_command(source,target)+["--dry-run"], text=True,
                              capture_output=True, timeout=90, env={**os.environ,**ENV})
        print("Tela dry-run:",proc.returncode,proc.stdout[-6000:],proc.stderr[-6000:],flush=True)
        if proc.returncode:
            raise RuntimeError("Tela BF16 X4 CLI dry run failed before GPU launch")
        receipt["dry_run_returncode"] = proc.returncode
        receipt["dry_run_output"] = (proc.stdout+proc.stderr)[-16000:]
    receipt["prepare_seconds"] = round(time.perf_counter()-started,3)
    write_json(RECEIPT,receipt)
    VOLUME.commit()
    print(json.dumps(receipt),flush=True)
    return receipt


def native_batch_command(guides, native_dir):
    command = render_command(guides,native_dir/"%guide%.mp4")
    command[2:4] = ["--guides",str(guides)]
    command += ["--seed","42","--preview","off"]
    return command


@app.function(image=IMAGE,cpu=2,memory=8192,timeout=180,startup_timeout=600,
              retries=0,max_containers=1,volumes={"/volume":VOLUME})
def prepare_batch():
    VOLUME.reload()
    prep=json.loads(RECEIPT.read_text(encoding="utf-8"))
    if prep["dry_run_returncode"]!=0 or prep["numeric_conversion"]:
        raise RuntimeError("single-clip checkpoint preflight not accepted")
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        first=work/"01-probe.mp4"
        second=work/"02-probe.mp4"
        subprocess.run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i",
                        "testsrc2=size=1344x768:rate=24:duration=0.125",
                        "-c:v","libx264","-pix_fmt","yuv420p",str(first)],check=True,timeout=60)
        shutil.copyfile(first,second)
        guides=work/"guides.txt"
        guides.write_text(str(first)+"\n"+str(second)+"\n",encoding="utf-8")
        native=work/"native"
        native.mkdir()
        proc=subprocess.run(native_batch_command(guides,native)+["--dry-run"],text=True,
                            capture_output=True,timeout=90,env={**os.environ,**ENV})
        print("Tela batch dry-run",proc.returncode,proc.stdout,proc.stderr,flush=True)
        if proc.returncode:
            raise RuntimeError("native batch dry-run rejected")
        spec=json.loads(proc.stdout)
        if spec["family"]!="relayvsr" or spec["format"]!="BF16":
            raise RuntimeError("native batch dry-run selected wrong model")
        prep["batch_dry_run_returncode"]=proc.returncode
        prep["batch_dry_run_output"]=spec
        write_json(RECEIPT,prep)
        VOLUME.commit()
        return {"status":"passed","spec":spec}


def probe(path):
    streams = json.loads(subprocess.check_output(
        ["ffprobe","-v","error","-show_streams","-of","json",str(path)],
        text=True,timeout=30))["streams"]
    video = [x for x in streams if x.get("codec_type")=="video"]
    audio = [x for x in streams if x.get("codec_type")=="audio"]
    if len(video)!=1 or audio:
        raise RuntimeError("benchmark expects one video stream and no audio")
    v=video[0]
    frames=v.get("nb_frames")
    if not str(frames).isdigit():
        frames=subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames",
                  "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(path)],text=True,timeout=120).strip()
    return {"width":v["width"],"height":v["height"],"fps":str(Fraction(v["avg_frame_rate"])),
            "frames":int(frames),"codec":v["codec_name"],"audio":False}


def validate_media(media, expected_wh, entry):
    if ((media["width"],media["height"])!=expected_wh or
            media["frames"]!=entry["frames"] or Fraction(media["fps"])!=Fraction(entry["fps"])):
        raise RuntimeError(f"media geometry/timing mismatch: {media}")


def sample_gpu(stop, samples):
    while not stop.is_set():
        try:
            raw=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits"],text=True,timeout=5).strip()
            samples.append((time.perf_counter(),*(int(v) for v in raw.split(","))))
        except (OSError,ValueError,subprocess.SubprocessError):
            pass
        stop.wait(0.5)


def finalize_one(entry, source, native, timing, gpu_info):
    target=DEST/source.name
    receipt=target.with_suffix(".metrics.json")
    if target.exists() or receipt.exists():
        raise FileExistsError(f"refusing to overwrite {target.name}")
    native_media=probe(native)
    validate_media(native_media,(5376,3072),entry)
    before=probe(source)
    validate_media(before,(1344,768),entry)
    stage=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="relayvsr-uhd-") as tmp:
        staged=Path(tmp)/"uhd.mp4"
        subprocess.run(["ffmpeg","-nostdin","-v","error","-i",str(native),"-map","0:v:0",
                "-vf",FILTER,"-filter_threads","2","-c:v","libx264","-threads","6",
                "-preset","fast","-crf","18","-pix_fmt","yuv420p",
                "-movflags","+faststart",str(staged)],check=True,timeout=180)
        resize_elapsed=time.perf_counter()-stage
        after=probe(staged)
        validate_media(after,(3840,2160),entry)
        subprocess.run(["ffmpeg","-nostdin","-v","error","-xerror","-threads","6","-i",str(staged),
                        "-map","0:v:0","-f","null","-"],check=True,timeout=120)
        digest=sha(staged)
        volume_tmp=target.with_name("."+target.name+".partial")
        try:
            with staged.open("rb") as a, volume_tmp.open("xb") as b:
                shutil.copyfileobj(a,b,16*1024*1024)
            if sha(volume_tmp)!=digest:
                raise RuntimeError("volume staging SHA mismatch")
            os.replace(volume_tmp,target)
        finally:
            volume_tmp.unlink(missing_ok=True)
        record={"index":entry["index"],"filename":target.name,
                "path":"/"+target.relative_to(ROOT).as_posix(),
                "input_sha256":entry["sha256"],"bytes":target.stat().st_size,"sha256":digest,
                "input_media":before,"native_media":native_media,"output_media":after,
                "resize_seconds":round(resize_elapsed,3),
                "postprocess_seconds":round(time.perf_counter()-stage,3),
                "gpu":gpu_info,**timing}
        write_json(receipt,record)
        record.update(receipt_path="/"+receipt.relative_to(ROOT).as_posix(),
                      receipt_sha256=sha(receipt),receipt_bytes=receipt.stat().st_size)
    VOLUME.commit()
    native.unlink()
    print("TELA_CLIP_COMPLETE",json.dumps(record),flush=True)
    return record


CLIP_PATTERN=re.compile(r"\bi=(\d+)/(\d+) guide=(.*?) out=(.*?) hit=(\d+) encode_ms=([\d.]+) sample_ms=([\d.]+) decode_ms=([\d.]+) s=([\d.]+)")


def native_batch(jobs,gpu_info,records):
    """One native resident engine; pipeline each completed lossless clip to UHD."""
    samples=[]
    stop=threading.Event()
    monitor=threading.Thread(target=sample_gpu,args=(stop,samples))
    log_path=DEST/"batch.tela.log"
    if log_path.exists():
        raise FileExistsError(log_path)
    with tempfile.TemporaryDirectory(prefix="relayvsr-batch-") as tmp:
        work=Path(tmp)
        native_dir=work/"native"
        native_dir.mkdir()
        guides=work/"guides.txt"
        guides.write_text("".join(str(source)+"\n" for _,source in jobs),encoding="utf-8")
        command=native_batch_command(guides,native_dir)
        q=queue.Queue()
        start=time.perf_counter()
        proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding="utf-8",errors="replace",
                              bufsize=1,start_new_session=True,env={**os.environ,**ENV})
        monitor.start()
        def stop_native():
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
        watchdog=threading.Timer(450,stop_native)
        watchdog.start()
        def reader():
            try:
                with log_path.open("x",encoding="utf-8") as log:
                    for line in proc.stdout:
                        log.write(line)
                        log.flush()
                        if m:=CLIP_PATTERN.search(line):
                            q.put((m.groups(),time.perf_counter()))
                            print("TELA_NATIVE_CLIP",line.strip(),flush=True)
            finally:
                q.put(None)
        logging_thread=threading.Thread(target=reader)
        logging_thread.start()
        processed=set()
        previous=start
        try:
            while True:
                try:
                    event=q.get(timeout=5)
                except queue.Empty:
                    if proc.poll() is not None and not logging_thread.is_alive():
                        break
                    continue
                if event is None:
                    break
                (idx,count,guide,out,hit,enc,dit,dec,seconds),finished=event
                index=int(idx)
                if int(count)!=len(jobs) or index in processed or not 1<=index<=len(jobs):
                    raise RuntimeError("unexpected native batch progress record")
                entry,source=jobs[index-1]
                native=native_dir/source.name
                if Path(guide)!=source or Path(out)!=native:
                    raise RuntimeError("native batch output/guide pairing mismatch")
                slice_=[x for x in samples if previous<=x[0]<=finished]
                previous=finished
                timing={"render_seconds":float(seconds),"encode_ms":float(enc),"sample_ms":float(dit),
                        "decode_ms":float(dec),"engine_cache_hit":bool(int(hit)),
                        "native_finished_after_seconds":round(finished-start,3),
                        "peak_gpu_memory_mib":max((x[1] for x in slice_),default=None),
                        "gpu_samples":len(slice_)}
                records.append(finalize_one(entry,source,native,timing,gpu_info))
                processed.add(index)
            rc=proc.wait(timeout=30)
            # Fall back to validated native files if the pinned CLI changes logging
            # (never invent timing or rerun a failed clip).
            for i,(entry,source) in enumerate(jobs,1):
                if i in processed:
                    continue
                native=native_dir/source.name
                if native.is_file():
                    records.append(finalize_one(entry,source,native,{"render_seconds":None,
                            "peak_gpu_memory_mib":None,"gpu_samples":None},gpu_info))
                    processed.add(i)
            if rc or len(processed)!=len(jobs):
                raise RuntimeError(f"native batch exit={rc}; {len(processed)}/{len(jobs)} final outputs")
        finally:
            stop_native()
            watchdog.cancel()
            proc.wait(timeout=30)
            logging_thread.join(timeout=10)
            stop.set()
            monitor.join(timeout=7)
    return {"native_and_postprocess_wall_seconds":round(time.perf_counter()-start,3),
            "peak_gpu_memory_mib":max((x[1] for x in samples),default=None),
            "gpu_samples":len(samples),"log_path":"/"+log_path.relative_to(ROOT).as_posix(),
            "log_sha256":sha(log_path),"log_bytes":log_path.stat().st_size,
            "native_command":command}


@app.function(image=IMAGE,gpu="RTX-PRO-6000",cpu=16,memory=65536,
              timeout=540,startup_timeout=180,retries=0,max_containers=1,min_containers=0,
              buffer_containers=0,scaledown_window=10,single_use_containers=True,
              volumes={"/volume":VOLUME})
def upscale_batch(expected_source_sha: str):
    VOLUME.reload()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_source_sha) or sha(SRC/"manifest.json") != expected_source_sha:
        raise RuntimeError("source manifest differs from visually approved batch")
    original=json.loads((SRC/"manifest.json").read_text(encoding="utf-8"))
    files=original["files"]
    if original["status"] not in {"passed","visual_review_required"} or len(files)!=10 or sorted(x["index"] for x in files)!=list(range(1,11)):
        raise RuntimeError("source batch not completely validated")
    prep=json.loads(RECEIPT.read_text(encoding="utf-8"))
    if prep["batch_dry_run_returncode"]!=0 or prep["original_sha256"]!=ORIGINAL_SHA or prep["tela_release_sha256"]!=RELEASE_SHA:
        raise RuntimeError("prepared checkpoint receipt mismatches")
    gpu_info=subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.total",
                                     "--format=csv,noheader"],text=True,timeout=20).strip()
    if "RTX PRO 6000" not in gpu_info:
        raise RuntimeError(f"unexpected GPU: {gpu_info}")
    DEST.mkdir(parents=True,exist_ok=True)
    if any(DEST.iterdir()):
        raise FileExistsError("existing benchmark outputs")
    # All ten source files are validated before any GPU inference begins.
    jobs=[]
    for e in sorted(files,key=lambda x:x["index"]):
        name=e["filename"]
        if Path(name).name!=name or not name.endswith(".mp4"):
            raise ValueError("unsafe source name")
        source=SRC/name
        if e["path"]!="/"+source.relative_to(ROOT).as_posix() or source.stat().st_size!=e["bytes"] or sha(source)!=e["sha256"]:
            raise RuntimeError(f"source identity mismatch: {name}")
        validate_media(probe(source),(1344,768),e)
        jobs.append((e,source))
    start=time.perf_counter()
    records=[]
    try:
        native_metrics=native_batch(jobs,gpu_info,records)
        manifest={"schema_version":1,"status":"passed","backend":"Tela",
            "tela_version":VERSION,"tela_release_sha256":RELEASE_SHA,"gpu":gpu_info,
            "source_manifest_sha256":expected_source_sha,"checkpoint_receipt":prep,"output_filter":FILTER,"native_codec":"libx264 CRF0 yuv420p ultrafast",
            "delivery_codec":"libx264 CRF18 yuv420p fast","files":sorted(records,key=lambda x:x["index"]),
            "native_batch_metrics":native_metrics,
            "batch_seconds":round(time.perf_counter()-start,3)}
        write_json(DEST/"manifest.json",manifest)
        VOLUME.commit()
        print("TELA_BATCH_COMPLETE",json.dumps(manifest),flush=True)
        return manifest
    except Exception as exc:
        write_json(DEST/"failure.json",{"status":"failed","error":str(exc),"completed":records})
        VOLUME.commit()
        raise


@app.local_entrypoint()
def main(stage:str="prepare", expected_source_sha:str=""):
    if stage=="prepare":
        result=prepare.remote()
    elif stage=="prepare-batch":
        result=prepare_batch.remote()
    elif stage=="batch":
        if not re.fullmatch(r"[0-9a-f]{64}", expected_source_sha):
            raise ValueError("Explicit SHA-256 of visually approved ten-source manifest required")
        result=upscale_batch.remote(expected_source_sha)
    else:
        raise ValueError("stage must be prepare, prepare-batch or batch")
    print(json.dumps(result),flush=True)
