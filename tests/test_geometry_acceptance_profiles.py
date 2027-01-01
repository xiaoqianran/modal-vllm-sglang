"""Offline orchestration/observation gates, not evidence of running a GPU."""
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
import ast
import importlib.util
import json
import struct
import subprocess
import sys

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DIRECT = ROOT / "models/3d-001-wangp-pixal3d"
FAST = ROOT / "models/3d-002-trellis2-sage"
sys.path[:0] = [str(DIRECT), str(FAST), str(ROOT)]
import bounded_app
import resident_3d
from sage_runner import check_profile_gate, profiles_for
from wangp_runner import observe_geometry, settings


@pytest.mark.parametrize("level,seq", [(1024, [512, 1024]), (1536, [512, 1024, 1536])])
def test_observe_exact_completed_decodes(level, seq):
    original = lambda sdf, xyz, res, *args, **kwargs: res * 2
    module = NS(sparse_marching_cubes=original)
    with observe_geometry(module, level) as seen:
        assert [module.sparse_marching_cubes(None, None, n) for n in seq] == [2*n for n in seq]
    assert seen == seq and module.sparse_marching_cubes is original
    with pytest.raises(RuntimeError, match="expected"):
        with observe_geometry(module, level):
            module.sparse_marching_cubes(None, None, 512)
    assert module.sparse_marching_cubes is original
    with pytest.raises(RuntimeError, match="Unexpected"):
        with observe_geometry(module, level):
            module.sparse_marching_cubes(None, None, 1024)


def test_1536_memory_accounts_for_the_third_stage(tmp_path, monkeypatch):
    name = "direct3d_v3_bf16.safetensors"
    monkeypatch.setattr(resident_3d, "FILES", {"test": [name]})
    h = json.dumps({f"stage{n}.a": {"dtype": "BF16", "data_offsets": [2*i, 2*i+2]}
                    for i, n in enumerate((512, 1024, 1536))}).encode()
    (tmp_path / name).write_bytes(struct.pack("<Q", len(h)) + h + bytes(6))
    roots = {"test": tmp_path}
    assert resident_3d.checkpoint_plan(roots)["selected_payload_bytes"] == 4
    assert resident_3d.checkpoint_plan(roots, 1536)["selected_payload_bytes"] == 6
    with pytest.raises(ValueError):
        resident_3d.checkpoint_plan(roots, 2048)
    base, high = settings("input.png"), settings("input.png", direct_level=1536)
    assert high["spatial_postprocessing_parameters"].pop("direct3d_level") == 1536
    assert base["spatial_postprocessing_parameters"].pop("direct3d_level") == 1024
    assert high == base


def test_engine_selection_keeps_historical_ab_and_export_defaults():
    assert profiles_for(None) == profiles_for("ab") == ["native", "sage"]
    assert profiles_for("native") == ["native"]
    assert profiles_for("sage") == ["sage"]
    assert profiles_for(None, True) == ["sage"]
    with pytest.raises(ValueError): profiles_for("native", True)
    with pytest.raises(RuntimeError): check_profile_gate({}, ["sage"])
    with pytest.raises(RuntimeError): check_profile_gate({"generator_profiles": ["native"]}, ["sage"])
    check_profile_gate({}, ["native", "sage"])
    check_profile_gate({"generator_profiles": ["sage"]}, ["sage"])


def test_failure_stops_only_the_test_app():
    calls = []
    def cli(*args):
        calls.append(args)
        if args[:2] == ("app", "info"): return '{"lifecycle":{"state":"stopped"}}'
        if args[:2] == ("container", "list"): return '[]'
        return ""
    assert bounded_app.verify_release("ap-test123", failed=True, cli=cli, wait=lambda _:None)["release_verified"]
    assert calls == [("app","stop","-y","ap-test123"), ("app","info","ap-test123","--json"),
                     ("container","list","--app-id","ap-test123","--json")]
    with pytest.raises(ValueError): bounded_app.verify_release("", cli=cli)


def test_live_container_never_counts_as_released():
    def live(*args):
        return '{"lifecycle":{"state":"stopped"}}' if args[:2] == ("app","info") else '[{}]'
    state = bounded_app.verify_release("ap-123", cli=live, wait=lambda _:None)
    assert state["owned_count"] == 1 and not state["release_verified"]


def test_remote_exception_and_release_sidecar(tmp_path, monkeypatch):
    class App:
        app_id = None
        @contextmanager
        def run(self, environment_name):
            self.app_id = "ap-abc"
            try: yield
            finally: self.app_id = None  # Modal may clear ephemeral state on exit
    def fake(app_id, *, failed):
        assert failed and app_id == "ap-abc"
        return {"app_id":app_id, "release_verified":False}
    monkeypatch.setattr(bounded_app, "verify_release", fake)
    with pytest.raises(ValueError, match="original") as err:
        with bounded_app.bounded_run(App(), tmp_path/"gpu.json", environment_name="main"):
            raise ValueError("original")
    assert "ap-abc" in err.value.__notes__[0]
    assert not json.loads((tmp_path/"gpu.json.release.json").read_text())["release_verified"]


@pytest.mark.parametrize("script,specific,field,expected", [
    (DIRECT/"acceptance.py", [], "direct3d_level", 1024),
    (DIRECT/"acceptance.py", ["--direct3d-level","1536"], "direct3d_level", 1536),
    (FAST/"acceptance.py", ["--engine","native"], "generator_profiles", ["native"]),
    (FAST/"acceptance.py", ["--engine","sage"], "generator_profiles", ["sage"]),
    (FAST/"acceptance.py", [], "generator_profiles", ["native","sage"]),
])
def test_executable_plan_is_local(tmp_path, script, specific, field, expected):
    image=tmp_path/"ref.png"
    Image.new("RGBA",(8,8),(10,20,30,128)).save(image)
    out=tmp_path/"result.json"
    command=[sys.executable,str(script),"--phase","gpu","--profile","offline","--workspace","offline",
             "--image",str(image),"--run-id","plan","--output",str(out),*specific]
    plan=json.loads(subprocess.check_output(command, text=True))
    assert plan["status"]=="plan" and plan[field]==expected and not out.exists()
    if script == FAST/"acceptance.py": assert plan["uv_backends"] == ["xatlas"]



def test_sibling_acceptance_module_not_resolved_by_basename(monkeypatch):
    # Other workflow tests import their own unrelated `acceptance.py`.
    # A stale/bogus entry must never resolve WanGP image/gate dependencies.
    unrelated=ModuleType("acceptance")
    monkeypatch.setitem(sys.modules, "acceptance", unrelated)
    import wangp_preflight
    for name, path in (
        ("test_isolated_batch_entry", DIRECT/"batch_acceptance.py"),
        ("test_isolated_native_entry", ROOT/"models/3d-002-wangp-trellis2/acceptance.py"),
    ):
        spec=importlib.util.spec_from_file_location(name,path)
        module=importlib.util.module_from_spec(spec)
        monkeypatch.syspath_prepend(str(path.parent))
        spec.loader.exec_module(module)
        assert module.build_image is wangp_preflight.build_image
    assert sys.modules["acceptance"] is unrelated


def test_geometry_only_lock_has_no_restricted_material_dependencies():
    from direct3d_geometry import check_spec, SETTINGS
    spec=json.loads((DIRECT/"model.direct3d.candidate.json").read_text())
    lock=json.loads((DIRECT/"weight-lock.direct3d.json").read_text())
    check_spec(spec,lock)
    assert sum(e["size"] for e in lock.values()) == 10_806_966_956
    assert SETTINGS["passes"] == [512,1024,1536]
    assert SETTINGS["steps_per_pass"] == 15
    assert SETTINGS["precision"] == "BF16"
    with pytest.raises(RuntimeError,match="Geometry-only"):
        check_spec(spec, dict(lock, **{"Qwen.safetensors": {}}))


def test_gpu_budget_is_at_most_authorized_bounds():
    # Read exact declared configuration, not a simulated elapsed result.
    for path in (DIRECT/"acceptance.py", DIRECT/"direct3d_geometry.py", FAST/"acceptance.py",
                 ROOT/"models/3d-002-wangp-trellis2/acceptance.py"):
        tree=ast.parse(path.read_text(encoding="utf8"))
        for n in ast.walk(tree):
            if not isinstance(n,ast.Call) or not isinstance(n.func,ast.Attribute) or n.func.attr!="function":
                continue
            kw={i.arg:i.value for i in n.keywords}
            if "gpu" not in kw: continue
            for key,limit in (("timeout",900),("startup_timeout",240)):
                value=kw[key]
                actual=ast.literal_eval(value.body if isinstance(value,ast.IfExp) else value)
                assert 0 < actual <= limit
            for key,limit in (("min_containers",0),("max_containers",1),("retries",0)):
                assert ast.literal_eval(kw[key]) == limit
            break
        else:
            pytest.fail(f"Missing bounded GPU function in {path}")


def test_direct_geometry_plan_on_self_contained_glb(tmp_path):
    from direct3d_geometry import coarse_info
    doc={"asset":{"version":"2.0"},"meshes":[{"primitives":[{"attributes":{"POSITION":1},"indices":0}]}],
         "accessors":[{"count":3},{"count":3}]}
    payload=json.dumps(doc).encode()
    payload+=b" "*(-len(payload)%4)
    raw=struct.pack("<4sIII4s",b"glTF",2,20+len(payload),len(payload),b"JSON")+payload
    path=tmp_path/"coarse.glb";path.write_bytes(raw)
    img=tmp_path/"ref.png";Image.new("RGBA",(8,8), (10,20,30,128)).save(img)
    out=tmp_path/"receipt.json"
    plan=json.loads(subprocess.check_output([sys.executable,str(DIRECT/"direct3d_geometry.py"),
         "--profile","local","--workspace","local","--phase","gpu","--mesh",str(path),"--image",str(img),
         "--run-id","test","--output",str(out)],text=True))
    assert plan["coarse"]==coarse_info(raw) and plan["settings"]["resolution"]==1536 and not out.exists()
    with pytest.raises(ValueError):coarse_info(raw[:-1])


def test_direct_environment_receipt_contains_builtin_string_version(tmp_path,monkeypatch):
    import importlib.metadata
    import direct3d_geometry as direct
    class TorchVersion(str):
        pass
    fake=NS(__version__=TorchVersion("2.10.0+cu130"),version=NS(cuda="13.0"),
            cuda=NS(is_available=lambda:False))
    monkeypatch.setitem(sys.modules,"torch",fake)
    root=tmp_path/"native"
    bridge=root/"postprocessing/direct3d_refiner/wgp_bridge.py"
    bridge.parent.mkdir(parents=True)
    bridge.write_text("STEPS, GUIDANCE, MAX_TOKENS = 15, 4.0, 180000",encoding="utf8")
    monkeypatch.setattr(direct,"ROOT",root)
    monkeypatch.setattr(direct.subprocess,"check_output",lambda *args,**kw:direct.SOURCE)
    monkeypatch.setattr(importlib.metadata,"version",lambda n:"1")
    rec=direct.environment()
    assert type(rec["torch"]) is str  # not a TorchVersion class needed to unpickle
    assert rec["cuda_available"] is False and rec==json.loads(json.dumps(rec))
