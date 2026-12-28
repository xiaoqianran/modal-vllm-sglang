"""CPU differential preflight for the narrow meminfo stdio candidate."""
import base64
import json
import subprocess
import tempfile
from pathlib import Path
import modal

here=Path(__file__).resolve().parent
def script(name):
    p=Path("/opt")/name
    if not p.is_file():p=here/name
    return base64.b64encode(p.read_bytes().replace(b"\r\n",b"\n")).decode("ascii")
base="im-JwATnF2PO5NhqUydYVeBxc"
harness="phase_meminfo_fixture.cpp"
patch="phase_meminfo_stdio.py"
def fixture(name):
    return "g++ -O3 -std=c++20 -Iinclude -Ibuild/generated /opt/"+harness+" build/libplatform.a -ldl -pthread -o /opt/"+name
image=(modal.Image.from_id(base).run_commands(
    "set -e; cd /opt/basalt; test \"$(git rev-parse HEAD)\" = 45e8a619fe1e4af994dc02286d91049dcde74857; "
    "printf %s "+script(harness)+" | base64 -d > /opt/"+harness+"; "+fixture("meminfo-original")+"; "
    "printf %s "+script(patch)+" | base64 -d > /opt/"+patch+"; python /opt/"+patch+" /opt/basalt; "
    "git diff --check; cmake --build build -j4; "+fixture("meminfo-patched")+"; bin/basalt --version"
).env({"PYTHONUNBUFFERED":"1"}))
app=modal.App("hy41-meminfo-stdio-cpu")
def call(name,*args):
    return subprocess.check_output(["/opt/"+name,*map(str,args)],text=True,timeout=8).strip()
@app.function(image=image,gpu=None,cpu=4,memory=4096,timeout=90,max_containers=1,min_containers=0,retries=0,single_use_containers=True,scaledown_window=2)
def check():
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp); snapshot=d/"actual"; snapshot.write_bytes(Path("/proc/meminfo").read_bytes())
        root=d/"cgroups";root.mkdir(); leaf=root/"service";leaf.mkdir()
        (leaf/"memory.max").write_text(str(48<<30))
        (leaf/"memory.current").write_text(str(8<<30))
        (leaf/"memory.stat").write_text("inactive_file 0\nfile_dirty 0\nfile_writeback 0\n")
        self=d/"self";self.write_text("0::/service\n")
        absent=d/"absent"
        cases={
            "real_snapshot":(snapshot,absent,root),
            "real_snapshot_capped":(snapshot,self,root),
            "missing":(absent,self,root),
        }
        for name,body in {
            "valid":"MemAvailable: 104857600 kB\nMemFree: 1024 kB\nCmaFree: 1000 kB\nCmaTotal: 2048 kB\n",
            "malformed":"MemAvailable: x kB\nMemFree: 99 kB\n",
            "wrong_unit":"MemAvailable: 1024 MB\n",
            "empty":"",
            "overflow":"MemAvailable: 18446744073709551615 kB\n",
            "unterminated":"MemAvailable: 104857600 kB",
            "long_irrelevant":"X"*100000+"\nMemAvailable: 104857600 kB\n",
            "malformed_then_valid":"MemAvailable: x kB\nMemAvailable: 104857600 kB\n",
            "tabs_crlf":"\tMemAvailable:\t104857600\tkB\r\n",
            "zero":"MemAvailable: 0 kB\n",
            "repeated":"MemAvailable: 104857600 kB\nMemAvailable: 209715200 kB\n",
        }.items():
            p=d/name;p.write_text(body);cases[name]=(p,self,root)
        result={}
        for name,argv in cases.items():
            old=call("meminfo-original",*argv); new=call("meminfo-patched",*argv)
            assert old==new,(name,old,new)
            result[name]=new
        assert result["valid"].split()[0:2]==["1",str(40<<30)]
        for name in ("missing","malformed","wrong_unit","empty","overflow","zero"):
            assert result[name].split()[0]=="0"
        report={"cases":result,"passed":len(result),"fields":17,
                "binary_sha":subprocess.check_output(["sha256sum","/opt/basalt/bin/basalt"],text=True).split()[0]}
        print(json.dumps(report),flush=True)
        return report
@app.local_entrypoint()
def main(receipt:str):
    r=check.remote()
    print("APP_ID",app.app_id,flush=True)
    Path(receipt).write_text(json.dumps(r,indent=2),encoding="utf8")
