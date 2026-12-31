"""Local MAGI-2 contract tests; never allocate or download model weights."""
import importlib
from pathlib import Path
import subprocess
import sys

import pytest

from runtime.config.model_cache import checked_inventory, component_specs
from runtime.config.model_spec import discover
from runtime.config.storage import VOLUME_VERSION
from runtime.serving.image_builder import build_image
from tools.download_models import plan

bench = importlib.import_module("models.video-005-magi2-sglang.benchmark")
ROOT = Path(__file__).resolve().parents[1]


def test_private_candidate_pinned_and_shared_v2():
    s = bench.spec()
    assert s["gpu"] == "B200+:4"
    assert s["env"]["SGLANG_MAGI2_BASE_TIER"] == "nvfp4_cost"
    assert VOLUME_VERSION == 2
    assert "magi2-sglang.t2va" not in discover()
    assert s["revision"] == "95c0f349df0df9356a58e0f1babaa47ace4782fa"
    assert len([x for x in s["cache"]["required_files"] if "-of-" in x]) == 41
    assert len([x for x in s["components"]["text_encoder"]["required_files"] if "-of-" in x]) == 11
    assert all(len(c["revision"]) == 40 for c in component_specs(s).values())
    p = plan(s)
    assert p["volume"] == "model-store"
    assert p["cache_root"] == "/data/shared-hf"
    assert len(p["sources"]) == 5
    assert "ear_vae_44k.pyt" in p["sources"][-1]["include"]
    assert "examples" not in p["sources"][0]["include"]


def test_mixed_cache_s5_is_opt_in_and_offload_settings():
    s = bench.spec()
    a = bench.command(s, "/local/model", "video.mp4")
    for flag, value in (("--num-gpus", "4"), ("--ulysses-degree", "4"), ("--tp-size", "1"),
                        ("--quality", "high"), ("--enable-cache-dit", "false"), ("--num-frames", "50"),
                        ("--num-inference-steps", "16")):
        assert a[a.index(flag)+1] == value
    assert "dit=resident" in a
    assert "--cache-dit-params" not in a
    b = bench.command(s, "/local/model", "video.mp4", seconds=5, cache_s5=True)
    assert b[b.index("--num-frames")+1] == "126"
    assert b[b.index("--enable-cache-dit")+1] == "true"
    assert "magi2_s5" in b[b.index("--cache-dit-params")+1]
    with pytest.raises(ValueError):
        bench.command(s, "path", "out", seconds=30)


@pytest.mark.parametrize("name,cap,memory", [("NVIDIA B200",(10,0),180), ("NVIDIA B300",(10,3),288)])
def test_four_card_homogeneous(name,cap,memory):
    d = dict(name=name,capability=cap,memory_bytes=memory*2**30)
    assert bench.validate_topology([d]*4) == name.split()[-1]
    for invalid in ([d]*3,[d]*3+[dict(d,name="other")],
                    [dict(d,memory_bytes=96*2**30)]*4,
                    [dict(d,capability=(12,0))]*4):
        with pytest.raises(RuntimeError):
            bench.validate_topology(invalid)


def test_ear_pyt_cache_is_recognized(tmp_path):
    f = tmp_path/"pretrained_weight"/"ear_vae_44k.pyt"
    f.parent.mkdir()
    f.write_bytes(b"fake test weight")
    assert checked_inventory(tmp_path,bench.spec()["components"]["ear_vae"])[f.relative_to(tmp_path).as_posix()] == f.stat().st_size


def test_plan_entrypoint_does_not_allocate():
    output = subprocess.check_output([sys.executable,str(ROOT/"models/video-005-magi2-sglang/acceptance.py"),
                                      "--phase","gpu"],cwd=ROOT,text=True)
    assert "B200+:4" in output and '"execute": false' in output


def test_build_image_recipe_cpu_local():
    image = build_image(bench.spec(),offline=True)
    assert image is not None


def test_batch_plan_full_quality_no_allocation():
    import json
    output = subprocess.check_output([sys.executable, str(ROOT/"models/video-005-magi2-sglang/acceptance.py"),
                                      "--phase", "gpu", "--seconds", "5", "--batch-three"], cwd=ROOT, text=True)
    p = json.loads(output.strip().split("PLAN ", 1)[1])
    assert p["batch_three"] and p["gpu"] == "B200+:4" and not p["execute"]
    assert len(p["argv"]) == 3
    names, seeds = set(), set()
    for argv in p["argv"]:
        assert argv[argv.index("--num-frames")+1] == "126"
        assert argv[argv.index("--enable-cache-dit")+1] == "false"
        assert argv[argv.index("--num-inference-steps")+1] == "16"
        assert argv[argv.index("--attention-backend")+1] == "fa"
        assert "no music" in argv[argv.index("--prompt")+1]
        names.add(argv[argv.index("--output-file-path")+1])
        seeds.add(argv[argv.index("--seed")+1])
    assert len(names) == len(seeds) == 3


def test_batch_uses_exactly_one_generator_and_preserves_receipts(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import hashlib
    import json
    model_dir = ROOT/"models/video-005-magi2-sglang"
    monkeypatch.syspath_prepend(str(model_dir))
    runner = importlib.import_module("batch_runner")
    tmp, target = tmp_path/"tmp", tmp_path/"target"
    tmp.mkdir()
    target.mkdir()
    calls = []
    worker = SimpleNamespace(pid=100, is_alive=lambda: True)
    import argparse
    class ServerArgs:
        @staticmethod
        def get_provided_args(args, unknown, *, argv=None):
            # Pinned SGLang filters Namespace fields by raw CLI tokens.
            provided = {arg.split("=", 1)[0][2:].replace("-", "_")
                        for arg in (sys.argv[1:] if argv is None else argv) + unknown
                        if arg.startswith("--")}
            return {key: value for key, value in vars(args).items() if key in provided}
        @classmethod
        def from_cli_args(cls, args, unknown, *, argv=None):
            calls.append("args")
            forwarded = cls.get_provided_args(args, unknown, argv=argv)
            runner.assert_server_args(forwarded, tmp/"model")
            return args
    class Sample:
        @staticmethod
        def get_cli_args(args):
            return {key: getattr(args, key) for key in (
                "seed", "prompt", "num_frames", "fps", "width", "height",
                "guidance_scale", "num_inference_steps", "quality", "save_output",
                "enable_cache_dit")}
    def override_output(args, params):
        params.update(output_path=str(Path(args.output_file_path).parent),
                      output_file_name=Path(args.output_file_path).name)
    def parse(argv):
        p = argparse.ArgumentParser()
        for flag in ("--model-path", "--attention-backend", "--warmup-mode", "--prompt",
                     "--quality", "--output-file-path"):
            p.add_argument(flag)
        for flag in ("--num-gpus", "--ulysses-degree", "--tp-size", "--seed", "--num-inference-steps",
                     "--width", "--height", "--num-frames", "--fps"):
            p.add_argument(flag, type=int)
        p.add_argument("--guidance-scale", type=float)
        p.add_argument("--component-residency", nargs="+")
        p.add_argument("--use-fsdp-inference", type=lambda x: x == "true")
        p.add_argument("--enable-cache-dit", type=lambda x: x == "true")
        p.add_argument("--save-output", action="store_true")
        ns, unknown = p.parse_known_args(argv[2:])
        assert not unknown
        return ns, unknown, (override_output, lambda a: Sample, ServerArgs, lambda: "fake")
    class FakeGenerator:
        local_scheduler_process = [worker]
        def generate(self, sampling_params_kwargs):
            params = sampling_params_kwargs
            calls.append(params["seed"])
            path = Path(params["output_path"]) / params["output_file_name"]
            path.write_bytes(str(params["seed"]).encode())
            return SimpleNamespace(output_file_path=str(path), metrics={"total_duration_ms": 500})
        def shutdown(self):
            calls.append("shutdown")
    def factory(args):
        calls.append("load")
        return FakeGenerator()
    monkeypatch.setattr(runner, "inspect_video", lambda p, s: {"duration": s})
    monkeypatch.setattr(sys, "argv", ["batch_runner.py", "--config", "candidate.json", "--view", "wrapper-only"])
    records = runner.run_batch(bench.spec(), tmp/"model", tmp, target, 42, parser=parse,
                               open_generator=factory)
    assert calls == ["args", "load", 42, 43, 44, "shutdown"]
    assert len(records) == 3 and len({r["video_sha256"] for r in records}) == 3
    assert json.loads((target/"batch-load.json").read_text())["worker_pids"] == [100]
    for r in records:
        assert r["worker_pids"] == [100]
        assert hashlib.sha256((target/r["video_file"]).read_bytes()).hexdigest() == r["video_sha256"]
        assert r["engine_total_s"] == .5
