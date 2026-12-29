import base64,json,os,subprocess,sys,time
from pathlib import Path
import modal
ROOT=Path("/opt") if Path("/opt/runtime").is_dir() else Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from runtime.config.model_cache import verify_cache
from runtime.config.model_spec import validate
from runtime.serving.modal_setup import model_mounts
CONF=Path("/opt/hy41-phase-model.json")
if not CONF.is_file():CONF=Path(__file__).with_name("source-diagnostic.json")
SPEC=validate(json.loads(CONF.read_text(encoding="utf8")))
H=Path("/opt/phase_cpu_metadata.cpp")
if not H.is_file():H=Path(__file__).with_name("phase_cpu_metadata.cpp")
b64=base64.b64encode(H.read_bytes().replace(b"\r\n",b"\n")).decode("ascii")
image=(modal.Image.from_id("im-iJ1DLisHytDT8jSWjlKfzk")
       .run_commands("set -e; cd /opt/basalt; printf %s "+b64+" | base64 -d > /opt/phase_cpu_metadata.cpp; g++ -O3 -std=c++20 -Iinclude -Ibuild/generated -fstack-usage /opt/phase_cpu_metadata.cpp build/libmodel_file.a build/libartifact.a build/libplatform.a -ldl -pthread -o /opt/phase_cpu_metadata")
       .env({"PYTHONPATH":"/opt","PYTHONUNBUFFERED":"1"})
       .add_local_dir(str(ROOT/"runtime"),"/opt/runtime",copy=False,ignore=["**/__pycache__/**","**/*.pyc"])
       .add_local_file(str(CONF),"/opt/hy41-phase-model.json",copy=False))
app=modal.App("hy41-native-phase-cpu-metadata")
@app.function(image=image,volumes=model_mounts(SPEC),gpu=None,cpu=4,memory=8192,max_containers=1,min_containers=0,retries=0,timeout=180)
def check():
    import resource,shlex
    paths,fp=verify_cache(SPEC,phase="cpu_preflight")
    p=paths["model"]/"Hy4.1-flash-NVFP4.basalt"
    assert fp=="9895908788e45965e8cd4943dc8380555ea75e996d50ac26046340b2d6ab41c0"
    result={"rlimit_stack":resource.getrlimit(resource.RLIMIT_STACK)}
    for mode in ("normal","watchdog"):
        before=time.monotonic()
        x=subprocess.run(["/opt/phase_cpu_metadata",str(p),mode],capture_output=True,text=True,timeout=25)
        result[mode]={"rc":x.returncode,"stdout":x.stdout,"stderr":x.stderr,"seconds":round(time.monotonic()-before,3)}
        print(json.dumps(result[mode]),flush=True)
    # Actual original translation unit's stack usage, not a runtime debugger.
    cmd=subprocess.check_output(["ninja","-C","build","-t","commands","CMakeFiles/basalt.dir/src/program/generate/adapter.cpp.o"],cwd="/opt/basalt",text=True)
    line=next(x for x in reversed(cmd.splitlines()) if "/src/program/generate/adapter.cpp" in x and " -c " in x)
    words=shlex.split(line)
    words[words.index("-o")+1]="/tmp/hy41-adapter-stack.o"
    for flag in ("-MT","-MF"):
        if flag in words:
            j=words.index(flag);del words[j:j+2]
    if "-MD" in words:words.remove("-MD")
    words.append("-fstack-usage")
    subprocess.run(words,cwd="/opt/basalt/build",check=True,timeout=60)
    result["stack_usage"]=[x for x in Path("/tmp/hy41-adapter-stack.su").read_text().splitlines() if "run_session_model" in x]
    print(json.dumps(result),flush=True)
    return result
@app.local_entrypoint()
def main(receipt:str):
    r=check.remote();print("APP_ID",app.app_id);Path(receipt).write_text(json.dumps(r,indent=2),encoding="utf8")
