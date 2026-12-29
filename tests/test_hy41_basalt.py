"""Offline profile contracts: no service registration or model transfer."""
from pathlib import Path, PurePosixPath
from unittest.mock import patch
import pytest
from runtime.config.catalog import catalog
from runtime.config.model_cache import command_argv
from runtime.config.model_spec import validate
from runtime.serving.modal_setup import runtime_image
from runtime.utils.files import read_json

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/language-004-hy41-flash-basalt/model.json"

def test_hy41_single_blackwell_profile():
    spec = validate(read_json(MODEL))
    assert catalog("030", profile="basalt") == catalog("030")
    assert spec["model"] == "jesdga/Hy4.1-flash-Basalt"
    assert spec["revision"] == "1386b3f246767544392aa8f3c6ee0312dfd8689a"
    assert spec["gpu"] == "RTX-PRO-6000" and spec["memory"] == 163840
    assert spec["image"] == "debian_slim" and spec["python_version"] == "3.12"
    commands = " ".join(spec["build_commands"])
    assert "basalt-v0.12.0-linux-x64.tar.gz" in commands
    assert "09a63c28966a905ba28752d74fd99a7ce970c961" in commands
    assert "c8366c300cf896b3bf5221b9a15a52dae27735c1429af51ae7b4712e5f948244" in commands
    assert commands.index("minisign -Vm") < commands.index("sha256sum -c") < commands.index("tar -xzf")
    assert "cmake" not in commands and "nvcc" not in commands
    historical = read_json(MODEL.with_name("source-diagnostic.json"))
    for key in ("model", "revision", "cache", "cache_directory", "app_name", "endpoint_label"):
        assert historical[key] == spec[key]
    a=command_argv(spec, {"model":PurePosixPath("/data/test")})
    assert a[:3] == ["/opt/basalt/bin/basalt","serve","/data/test/Hy4.1-flash-NVFP4.basalt"]
    for k,v in {"--gpu":"0","--kv":"fp16","--max-context":"8192","--max-running":"1","--spec":"6",
                "--suffix-draft":"0","--ple-io":"ram","--vision":"off","--health-loading":"503"}.items():
        assert a[a.index(k)+1] == v
    for n in ("language-002-muse-glimmer-15-basalt","language-003-qwen4-35b-basalt"):
        old=validate(read_json(ROOT/"models"/n/"model.json"))
        for field in ("service","cache_directory","app_name","endpoint_label","model"):
            assert spec[field]!=old[field]

def test_registry_python_is_explicit_and_existing_images_unchanged():
    with patch("runtime.serving.modal_setup.modal.Image.from_registry") as factory:
        runtime_image("nvidia/cuda:13.4.3-devel-ubuntu24.04",env={},python_version="3.12",attach_runtime_source=False)
        factory.assert_called_once_with("nvidia/cuda:13.4.3-devel-ubuntu24.04",add_python="3.12")
    with patch("runtime.serving.modal_setup.modal.Image.from_registry") as factory:
        runtime_image("some/python-base",env={},attach_runtime_source=False)
        factory.assert_called_once_with("some/python-base")
    profile=read_json(MODEL)
    with pytest.raises(ValueError,match="Registry Python injection"):
        validate({**profile,"image":"modal:im-Abc","python_version":"3.12"})
    with pytest.raises(ValueError,match="explicit Python minor"):
        validate({**profile,"python_version":"latest"})


def test_native_loaded_health_fails_closed():
    from unittest.mock import Mock
    from runtime.serving.process_lifecycle import wait_for_health
    p=Mock()
    p.poll.return_value=None
    resp=Mock()
    resp.__enter__=Mock(return_value=resp)
    resp.__exit__=Mock(return_value=None)
    resp.status=200
    resp.read.return_value=b'{"status":"ok","loaded":false,"loading":false}'
    with patch("runtime.serving.process_lifecycle.urllib.request.urlopen", return_value=resp):
        with pytest.raises(RuntimeError,match="model loading failed"):
            wait_for_health(p,"http://127.0.0.1:8000/health",timeout=1,require_loaded=True)
        resp.read.return_value=b'{"status":"ok","loaded":true,"loading":false}'
        wait_for_health(p,"http://127.0.0.1:8000/health",timeout=1,require_loaded=True)
    spec=read_json(MODEL)
    assert spec["health_requires_loaded"] is True
    with pytest.raises(ValueError,match="health_requires_loaded"):
        validate({**spec,"health_requires_loaded":"true"})

@pytest.mark.parametrize("profile",["default","cuda1302","stdio1302"])
@pytest.mark.parametrize("outcome", ["passed", "cuda_signal", "plan_refused", "plan_signal", "timeout", "malformed_plan", "server_failed"])
def test_acceptance_entrypoint_control_flow_cpu_fixture(monkeypatch,tmp_path,capsys,outcome,profile):
    """Actual Modal local function and real diagnostic/stream parsing; all GPU and HTTP I/O mocked."""
    import importlib
    import json
    import subprocess
    from unittest.mock import Mock
    mod=importlib.import_module("models.language-004-hy41-flash-basalt.acceptance")
    (tmp_path/mod.PACK).write_bytes(b"fixture")
    monkeypatch.setattr(mod,"SIZE",7)
    monkeypatch.setattr(mod,"PROFILE",profile)
    monkeypatch.setattr(mod,"STDIO",profile=="stdio1302")
    monkeypatch.setattr(mod,"CUDA1302_GPU_APPROVED",profile!="default")
    if profile!="default":
        monkeypatch.setattr(mod,"SPEC",mod.acceptance_spec(mod.BASE_SPEC,profile,read_json(MODEL.with_name("cuda1302.json"))))
    binary=mod.STDIO_BINARY_SHA if profile=="stdio1302" else "9f9684be887c93c20216d123ba69517a69df90022d5011f90362ba350ec30cf4"
    fp="fixture-cache"
    receipt={"sha256":mod.SHA,"source_commit":mod.COMMIT,"fingerprint":fp,
             "native_failure_fixture":"native startup exit: 42","cuda_probe_compiled":True,"control_fixture_passed":True,
             "cuda_profile":profile,"abi":{"base_image":mod.STDIO_IMAGE if profile=="stdio1302" else mod.SPEC["image"],"native_sha256":binary,"memory_stdio_comparison_sha256":mod.STDIO_COMPARE_SHA}}
    monkeypatch.setattr(mod,"verify_cache",lambda spec,phase:({"model":tmp_path},fp))
    monkeypatch.setattr(mod,"host_environment",lambda:{"fixture":True})
    monkeypatch.setattr(mod,"cgroup_memory",lambda:99)
    monkeypatch.setattr(mod,"shell",lambda *a,**kw: binary+"  basalt" if a[0]=="sha256sum" else ("PRO 6000, 97887 MiB, 620.70.10, 12.0" if "--query-gpu=name,memory.total,driver_version,compute_cap" in a else "5"))
    monkeypatch.setattr(mod,"auth_command",lambda argv,key,owner:list(argv))
    calls=[]
    def fake_run(argv,**kwargs):
        calls.append(argv)
        if argv[0]=="/opt/hy41-cuda-probe":
            if outcome=="timeout": raise subprocess.TimeoutExpired(argv,20,output=b"BEGIN cudaSetDevice",stderr=b"fixture stderr")
            if outcome=="cuda_signal": return subprocess.CompletedProcess(argv,-11,"BEGIN cudaSetDevice","fixture crash")
            return subprocess.CompletedProcess(argv,0,"CUDA_PROBE_PASS\n","")
        assert argv[-1]=="--gpu-plan"
        if outcome=="plan_signal": return subprocess.CompletedProcess(argv,-9,"","fixture kill")
        if outcome=="malformed_plan": return subprocess.CompletedProcess(argv,0,"not-json","")
        mem={"verdict":"no" if outcome=="plan_refused" else "ram","why":"fixture","host":{"ple_mode":"ram"}}
        return subprocess.CompletedProcess(argv,0,json.dumps({"memory":mem}),"")
    monkeypatch.setattr(mod.subprocess,"run",fake_run)
    process=Mock(returncode=0,stdout=iter(["native stdout fixture\n","native stderr fixture\n"]))
    popen=Mock(return_value=process)
    monkeypatch.setattr(mod.subprocess,"Popen",popen)
    stop=Mock()
    monkeypatch.setattr(mod,"stop_process",stop)
    def fake_health(*a,**kw):
        assert kw["require_loaded"] is True
        if outcome=="server_failed": raise RuntimeError("fixture unloaded")
    monkeypatch.setattr(mod,"wait_for_health",fake_health)
    class Response:
        def __init__(self,status,answer="",body=None):
            self.status=status;self.answer=answer;self.body=body
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self):return json.dumps(self.body).encode()
        def __iter__(self):
            yield b"data: "+json.dumps({"choices":[{"delta":{"content":self.answer[:1]}}]}).encode()+b"\n"
            yield b"data: "+json.dumps({"choices":[{"delta":{"content":self.answer[1:]},"finish_reason":"stop"}],"usage":{"completion_tokens":300}}).encode()+b"\n"
            yield b"data: [DONE]\n"
    def fake_request(path,key=None,body=None,timeout=30):
        if path=="/v1/models":return Response(401 if key in (None,"incorrect") else 200,body={"data":[{"status":{"value":"loaded"}}]})
        assert path=="/v1/chat/completions" and body["stream"]
        prompt=body["messages"][0]["content"]
        if prompt.startswith("Return only"): answer=json.dumps({"numbers":list(range(1,41))})
        else: answer=" ".join(["fixture"]*150)
        return Response(200,answer)
    monkeypatch.setattr(mod,"request",fake_request)
    result=mod.gpu_test.local(receipt)
    lines=capsys.readouterr().out.splitlines()
    events=[json.loads(line) for line in lines if line.startswith("{")]
    assert any(e["event"]=="PROBE_START" and e["name"]=="cuda_context_probe" for e in events)
    assert any(e["event"]=="PROBE_RESULT" and e["name"]=="cuda_context_probe" for e in events)
    assert result["status"]==("passed" if outcome=="passed" else "failed")
    if outcome in ("cuda_signal","timeout"):
        assert len(calls)==1 and not popen.called
        if outcome=="cuda_signal":assert result["cuda_context_probe"]["signal"]=="SIGSEGV"
        else:assert result["cuda_context_probe"]["timeout"] and "BEGIN cudaSetDevice" in result["cuda_context_probe"]["stdout"]
    elif outcome in ("plan_refused","plan_signal","malformed_plan"):
        assert len(calls)==2 and not popen.called
        if outcome=="plan_signal":assert result["native_gpu_plan"]["signal"] in ("SIGKILL","signal 9")
    else:
        assert len(calls)==2 and popen.called and stop.called
        assert result["server_log_tail"]==["native stdout fixture","native stderr fixture"]
        if outcome=="passed":
            assert result["auth"]=={"missing":401,"wrong":401,"correct":200}
            assert all(result[case]["usage"]["completion_tokens"]==300 for case in ("conversation","structured","prose"))
        else:assert "fixture unloaded" in result["error"]
    assert "--gpu-plan" in mod.plan_native_argv(tmp_path/mod.PACK)
    for flag in ("--gpu","--kv","--max-context","--max-running","--spec","--suffix-draft","--ple-io"):
        native=mod.plan_native_argv(tmp_path/mod.PACK)
        assert native[native.index(flag)+1]==mod.SPEC["command"][mod.SPEC["command"].index(flag)+1]

def test_public_gpu_entrypoint_one_spawn_and_receipt_cpu_fixture(monkeypatch,tmp_path,capsys):
    import importlib,json
    from types import SimpleNamespace
    from unittest.mock import Mock
    mod=importlib.import_module("models.language-004-hy41-flash-basalt.acceptance")
    p=tmp_path/"receipt.json"
    prior={"sha256":mod.SHA,"source_commit":mod.COMMIT,"native_failure_fixture":"native startup exit: 42","cuda_probe_compiled":True,"control_fixture_passed":True}
    p.write_text(json.dumps(prior),encoding="utf8")
    result={"status":"failed","error":"fixture native exit","engine_logs":[{"text":"\x1b[31mfixture\x1b[0m"}]}
    call=Mock(object_id="cpu-only-fixture")
    call.get.return_value=result
    spawn=Mock(return_value=call)
    monkeypatch.setattr(mod,"gpu_test",SimpleNamespace(spawn=spawn))
    monkeypatch.setattr(mod,"app",SimpleNamespace(app_id="cpu-only-fixture"))
    mod.main(stage="gpu",receipt=str(p))
    spawn.assert_called_once_with(prior)
    call.get.assert_called_once_with()
    assert json.loads((tmp_path/"gpu-diagnostic-result.json").read_text(encoding="utf8"))==result
    output=capsys.readouterr().out
    assert "GPU_CALL cpu-only-fixture" in output and "FINAL_RECEIPT" in output
    assert "engine_logs" not in output
    prior.pop("cuda_probe_compiled")
    p.write_text(json.dumps(prior),encoding="utf8")
    with pytest.raises(AssertionError,match="fresh CPU diagnostics"):
        mod.main(stage="gpu",receipt=str(p))
    spawn.assert_called_once_with({**prior,"cuda_probe_compiled":True})

def test_cuda1302_acceptance_overlay_preserves_default_engine_recipe(monkeypatch):
    import importlib,json
    from types import SimpleNamespace
    from unittest.mock import Mock
    mod=importlib.import_module("models.language-004-hy41-flash-basalt.acceptance")
    base=validate(read_json(MODEL.with_name("source-diagnostic.json")))
    variant=read_json(MODEL.with_name("cuda1302.json"))
    candidate=mod.acceptance_spec(base,"cuda1302",variant)
    assert candidate["image"]=="nvidia/cuda@sha256:0eee3094c71518ad31d011a594ae6ed6de72959ee07e318cb31cffe71690e90c"
    assert {k for k in base if base[k]!=candidate[k]}=={"image","env"}
    assert candidate["env"]=={**base["env"],"HY41_CUDA_PROFILE":"cuda1302"}
    assert candidate["build_commands"]==base["build_commands"]
    assert mod.acceptance_spec(base,"default",{}) is base
    with pytest.raises(ValueError,match="CPU-only"):
        mod.acceptance_spec(base,"cuda1302",{**variant,"cpu_only":False})
    monkeypatch.setattr(mod,"PROFILE","cuda1302")
    monkeypatch.setattr(mod,"CUDA1302_GPU_APPROVED",False)
    spawn=Mock()
    monkeypatch.setattr(mod,"gpu_test",SimpleNamespace(spawn=spawn))
    with pytest.raises(RuntimeError,match="CPU-only"):
        mod.main(stage="gpu",receipt="unused")
    spawn.assert_not_called()


def test_cuda1302_gpu_gate_exact_verified_receipt(monkeypatch,tmp_path):
    import importlib,json
    from types import SimpleNamespace
    from unittest.mock import Mock
    mod=importlib.import_module("models.language-004-hy41-flash-basalt.acceptance")
    monkeypatch.setattr(mod,"PROFILE","cuda1302")
    monkeypatch.setattr(mod,"CUDA1302_GPU_APPROVED",True)
    monkeypatch.setattr(mod,"SPEC",mod.acceptance_spec(mod.BASE_SPEC,"cuda1302",read_json(MODEL.with_name("cuda1302.json"))))
    result={"status":"failed","error":"cpu fixture"}
    call=Mock(object_id="fixture")
    call.get.return_value=result
    spawn=Mock(return_value=call)
    monkeypatch.setattr(mod,"gpu_test",SimpleNamespace(spawn=spawn))
    monkeypatch.setattr(mod,"app",SimpleNamespace(app_id="cpu fixture"))
    receipt={"sha256":mod.SHA,"source_commit":mod.COMMIT,"native_failure_fixture":"native startup exit: 42",
             "cuda_probe_compiled":True,"control_fixture_passed":True,"cuda_profile":"cuda1302",
             "abi":{"base_image":mod.SPEC["image"],"native_sha256":"9f9684be887c93c20216d123ba69517a69df90022d5011f90362ba350ec30cf4"}}
    p=tmp_path/"receipt.json"
    p.write_text(json.dumps(receipt),encoding="utf8")
    mod.main(stage="gpu",receipt=str(p))
    spawn.assert_called_once_with(receipt)
    receipt["abi"]["native_sha256"]="wrong"
    p.write_text(json.dumps(receipt),encoding="utf8")
    with pytest.raises(ValueError,match="CPU-verified"):
        mod.main(stage="gpu",receipt=str(p))
    assert spawn.call_count==1


def test_stdio1302_gpu_gate_requires_differential_receipt(monkeypatch):
    import importlib
    mod=importlib.import_module("models.language-004-hy41-flash-basalt.acceptance")
    monkeypatch.setattr(mod,"PROFILE","stdio1302")
    monkeypatch.setattr(mod,"STDIO",True)
    monkeypatch.setattr(mod,"CUDA1302_GPU_APPROVED",True)
    prior={"cuda_profile":"stdio1302","abi":{"base_image":mod.STDIO_IMAGE,"native_sha256":mod.STDIO_BINARY_SHA}}
    with pytest.raises(ValueError,match="differential receipt"):
        mod.require_gpu_permission(prior)
    prior["abi"]["memory_stdio_comparison_sha256"]=mod.STDIO_COMPARE_SHA
    mod.require_gpu_permission(prior)
    monkeypatch.setattr(mod,"CUDA1302_GPU_APPROVED",False)
    with pytest.raises(RuntimeError,match="explicit one-shot approval"):
        mod.require_gpu_permission(prior)

def test_official_release_gpu_entrypoint_requires_approval_and_exact_receipt(monkeypatch,tmp_path):
    import hashlib,importlib,json
    from types import SimpleNamespace
    from unittest.mock import Mock
    mod=importlib.import_module("models.language-004-hy41-flash-basalt.release_acceptance")
    prior={"commit":mod.COMMIT,"signature_verified":True,"native_sha256":mod.BINARY,
           "cache_fingerprint":mod.CACHE,"pack_bytes":mod.SIZE,"gpu":False}
    cpu=tmp_path/"cpu.json"; output=tmp_path/"gpu.json"
    raw=json.dumps(prior).encode(); cpu.write_bytes(raw)
    monkeypatch.setattr(mod,"CPU_RECEIPT_SHA",hashlib.sha256(raw).hexdigest())
    call=Mock(object_id="cpu-fixture");call.get.return_value={"status":"passed"}
    spawn=Mock(return_value=call)
    monkeypatch.setattr(mod,"accept",SimpleNamespace(spawn=spawn))
    monkeypatch.setattr(mod,"APP",SimpleNamespace(app_id="cpu-fixture"))
    with pytest.raises(ValueError,match="approval"):
        mod.main(str(cpu),str(output))
    cpu.write_bytes(raw+b" ")
    with pytest.raises(ValueError,match="receipt hash"):
        mod.main(str(cpu),str(output),approved=True)
    spawn.assert_not_called()
    cpu.write_bytes(raw)
    mod.main(str(cpu),str(output),approved=True)
    spawn.assert_called_once_with(prior)
    assert json.loads(output.read_text())=={"status":"passed"}
    with pytest.raises(FileExistsError):
        mod.main(str(cpu),str(output),approved=True)
    spawn.assert_called_once()
    assert mod.MEMORY_MIB==mod.SPEC["memory"]==163840
    argv=mod.plan_argv("/data/model")
    assert argv[argv.index("--spec")+1]=="6" and "--gpu-plan" in argv
