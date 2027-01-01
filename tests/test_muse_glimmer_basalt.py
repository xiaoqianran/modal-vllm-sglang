"""Offline contracts for the independent Muse Glimmer Basalt profile."""
from pathlib import Path, PurePosixPath

from runtime.config.catalog import catalog
from runtime.config.model_cache import command_argv
from runtime.config.model_spec import validate
from runtime.serving.llm_runtime import requires_proxy_auth_for_spec
from runtime.utils.files import read_json

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/language-002-muse-glimmer-15-basalt/model.json"
PACK = "Muse-Glimmer-1.5-30B-NVFP4.basalt"


def test_muse_022_basalt_spec():
    spec = validate(read_json(MODEL))
    assert spec["kind"] == "llm" and spec["operation"] == "chat"
    assert spec["gpu"] == "RTX-PRO-6000"
    assert spec["model"] == "jesdga/Muse-Glimmer-1.5-Basalt"
    assert spec["revision"] == "cc9927ff66a17699b784c3840ca2537e61a841d3"
    assert spec["cache"]["allow_patterns"] == spec["cache"]["required_files"] == [PACK]
    assert spec["image"] == "debian_slim"
    assert "uv" in spec["uv_packages"]
    args = command_argv(spec, {"model": PurePosixPath("/data/base")})
    assert args[:3] == ["/opt/basalt/bin/basalt", "serve", "/data/base/" + PACK]
    for flag, value in {
        "--alias": "muse-glimmer-1.5-30b", "--kv": "int8",
        "--max-context": "1048576", "--max-running": "4",
        "--spec": "16", "--vision": "dynamic",
    }.items():
        assert args[args.index(flag) + 1] == value
    assert "--ple-io" not in args
    assert spec["scaledown_window"] == 300 and spec["memory_snapshot"] == "off"


def test_muse_022_and_qwen_023_are_independent():
    muse = catalog("022")
    qwen = catalog("023")
    assert catalog("022", profile="basalt") == muse
    muse = validate(read_json(MODEL))
    qwen = validate(read_json(ROOT / "models/language-003-qwen4-35b-basalt/model.json"))
    for key in ("model", "service", "app_name", "cache_directory", "endpoint_label"):
        assert muse[key] != qwen[key]
    assert muse["api_key_secret"] == qwen["api_key_secret"] == "qwen4-shared-api-key"
    assert not requires_proxy_auth_for_spec(muse)
    assert requires_proxy_auth_for_spec({k: v for k, v in muse.items() if k != "api_key_secret"})


def test_glimmer_and_qwen_use_signed_basalt_release():
    reference = read_json(ROOT / "models/language-004-hy41-flash-basalt/model.json")
    for path in (MODEL, ROOT / "models/language-003-qwen4-35b-basalt/model.json"):
        spec = validate(read_json(path))
        assert spec["build_commands"] == reference["build_commands"]
        assert "minisign" in spec["apt_packages"]
        commands = " ".join(spec["build_commands"])
        assert "basalt-v0.12.0-linux-x64.tar.gz" in commands
        assert commands.index("minisign -Vm") < commands.index("sha256sum -c") < commands.index("tar -xzf")
        assert spec["cache"]["required_files"][0].endswith("-NVFP4.basalt")
