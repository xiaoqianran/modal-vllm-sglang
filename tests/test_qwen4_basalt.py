"""Offline contract tests for the Qwen4 Basalt service."""
from pathlib import Path, PurePosixPath

from runtime.config.model_spec import validate
from runtime.config.model_cache import command_argv
from runtime.utils.files import read_json

ROOT = Path(__file__).resolve().parents[1]
BASALT = ROOT / "models/language-003-qwen4-35b-basalt" / "model.json"


def test_qwen4_basalt_spec():
    spec = validate(read_json(BASALT))
    assert spec["kind"] == "llm" and spec["operation"] == "chat"
    assert spec["image"] == "debian_slim"
    args = command_argv(spec, {"model": PurePosixPath("/data/base")})
    assert args[0] == "/opt/basalt/bin/basalt"
    assert args[2] == "/data/base/Qwen4-35B-A3B-NVFP4.basalt"
    assert args[args.index("--kv") + 1] == "int8"
    assert args[args.index("--max-context") + 1] == "1048576"
    assert args[args.index("--ple-io") + 1] == "ram"


def test_basalt_pack_counts_as_weights(tmp_path):
    from runtime.config.model_cache import checked_inventory
    (tmp_path / "Qwen4-35B-A3B-NVFP4.basalt").write_bytes(b"x")
    inventory = checked_inventory(
        tmp_path, {"required_files": ["Qwen4-35B-A3B-NVFP4.basalt"]})
    assert "Qwen4-35B-A3B-NVFP4.basalt" in inventory


def test_qwen4_auth_config_and_no_public_bypass(monkeypatch):
    from runtime.serving.llm_runtime import requires_proxy_auth_for_spec
    spec = validate(read_json(BASALT))
    assert spec["api_key_secret"] == "qwen4-shared-api-key"
    assert not requires_proxy_auth_for_spec(spec)
    monkeypatch.setenv("QWEN4_TEMP_PUBLIC_APP", spec["app_name"])
    spec.pop("api_key_secret")
    assert requires_proxy_auth_for_spec(spec)


def test_qwen4_basalt_native_key_file():
    from types import SimpleNamespace
    from runtime.serving.llm_runtime import auth_command
    owner = SimpleNamespace()
    args = auth_command(["/opt/basalt/bin/basalt", "serve", "model"], "test-key", owner)
    path = Path(owner._api_key_file)
    try:
        assert args[args.index("--api-key-file") + 1] == str(path)
        assert path.read_text().strip() == "test-key"
        assert "test-key" not in args
        assert "--image-remote-only" in args
    finally:
        path.unlink()
