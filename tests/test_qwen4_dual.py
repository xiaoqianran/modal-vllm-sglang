"""Offline contract tests for the Qwen4 SGLang/Basalt dual services."""
from pathlib import Path, PurePosixPath

from runtime.config.model_spec import validate
from runtime.config.model_cache import command_argv, component_specs
from runtime.utils.files import read_json

ROOT = Path(__file__).resolve().parents[1]
SGLANG = ROOT / "models/022-qwen4-35b-sglang" / "model.json"
BASALT = ROOT / "models/023-qwen4-35b-basalt" / "model.json"


def test_qwen4_sglang_spec():
    spec = validate(read_json(SGLANG))
    assert spec["kind"] == "llm" and spec["operation"] == "chat"
    assert spec["image"] == "debian_slim"
    assert set(component_specs(spec)) == {"model", "draft"}
    args = command_argv(spec, {"model": PurePosixPath("/data/base"),
                               "draft": PurePosixPath("/data/draft")})
    assert args[args.index("--moe-runner-backend") + 1] == "flashinfer_cutlass"
    assert args[args.index("--speculative-draft-model-path") + 1] == "/data/draft"
    assert args[args.index("--speculative-draft-kv-cache-dtype") + 1] == "bf16"
    assert "--no-ple-offload-embedding" in args


def test_qwen4_basalt_spec():
    spec = validate(read_json(BASALT))
    assert spec["kind"] == "llm" and spec["operation"] == "chat"
    assert spec["image"] == "debian_slim"
    args = command_argv(spec, {"model": PurePosixPath("/data/base")})
    assert args[0] == "/opt/basalt/bin/basalt"
    assert args[2] == "/data/base/Qwen4-35B-A3B-NVFP4.basalt"
    assert args[args.index("--kv") + 1] == "int8"
    assert args[args.index("--ple-io") + 1] == "ram"


def test_basalt_pack_counts_as_weights(tmp_path):
    from runtime.config.model_cache import checked_inventory
    (tmp_path / "Qwen4-35B-A3B-NVFP4.basalt").write_bytes(b"x")
    inventory = checked_inventory(
        tmp_path, {"required_files": ["Qwen4-35B-A3B-NVFP4.basalt"]})
    assert "Qwen4-35B-A3B-NVFP4.basalt" in inventory
