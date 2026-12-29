"""CPU-only contract checks for original Lumine2/SASH service."""
from pathlib import Path, PurePosixPath
from unittest.mock import MagicMock, patch

import pytest

from orchestration.sdk import model_specs, check_deployment
from orchestration.provisioning import Provisioner, model_paths
from runtime.config.catalog import catalog
from runtime.config.model_cache import command_argv
from runtime.config.model_spec import validate, discover
from runtime.serving.engine_auth import requires_proxy_auth_for_spec
from runtime.utils.files import read_json
from tools.download_models import plan


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "models/language-005-lumine2-sash/model.json"


def test_lumine_original_and_download_plan():
    spec = validate(read_json(CONFIG))
    assert spec["model"] == "LumineResearch/Lumine2"
    assert spec["revision"] == "64536d015fde3c5b519b05b314ada4c64beb646f"
    assert spec["stateful_session"] is True and spec["kind"] == "llm"
    assert spec["python_version"] == "3.13"
    assert spec["image"].endswith("0eee3094c71518ad31d011a594ae6ed6de72959ee07e318cb31cffe71690e90c")
    construction = " ".join(spec["build_commands"])
    assert "0faaf2ad8dc688fd5b193726e64d4433900103c0" in construction
    assert "torch==2.12.0 torchvision==0.27.0" in construction
    assert "check_install --imports-only" in construction
    assert spec["gpu"] == "RTX-PRO-6000"
    assert spec["env"]["MAX_LEN"] == "131072" and spec["env"]["KV_CACHE_DTYPE"] == "fp8"
    assert spec["env"]["TP_SIZE"] == "1"
    assert spec["cache"]["allow_patterns"] == spec["cache"]["required_files"]
    assert len([f for f in spec["cache"]["required_files"] if f.endswith(".safetensors")]) == 4
    task = plan(spec)
    assert task["cache_root"] == "/data/shared-hf"
    assert task["volume"] == "model-store" and task["strategy"] == "hf"
    assert task["workers"] == "auto"
    assert task["sources"] == [{
        "repo_id": spec["model"], "revision": spec["revision"],
        "include": ",".join(spec["cache"]["required_files"]),
    }]
    assert resolve() == spec["service"]


def resolve():
    row = catalog("language-005")
    assert row["engine"] == "sash" and row["stateful_session"] is True
    return row["service"]


def test_native_command_session_and_auth():
    spec = validate(read_json(CONFIG))
    argv = command_argv(spec, {"model": PurePosixPath("/data/shared-hf/checkpoint")})
    assert argv[:5] == ["/usr/bin/env", "MODEL_PATH=/data/shared-hf/checkpoint",
                        "python", "-m", "sash.server"]
    assert argv[argv.index("--kv-window") + 1] == "131072"
    assert argv[argv.index("--idle-reset-secs") + 1] == "10"
    assert argv[argv.index("--action-window-frames") + 1] == "120"
    assert argv[argv.index("--reasoning-history-rounds") + 1] == "15"
    assert "--reasoning" in argv
    assert spec["max_containers"] == 1
    assert spec["max_inputs"] == 2 and spec["target_inputs"] == 1
    assert requires_proxy_auth_for_spec(spec)
    assert spec["service"] not in model_specs()
    assert spec["service"] not in model_paths()
    assert all(not name.startswith(spec["service"] + ".") for name in discover())
    with patch("orchestration.sdk.Backend") as backend:
        with pytest.raises(ValueError, match="direct HTTP"):
            check_deployment(spec)
        backend.assert_not_called()
    with pytest.raises(ValueError, match="direct HTTP"):
        Provisioner.start(None, spec)


@pytest.mark.parametrize("change", [
    {"stateful_session": "true"}, {"api_key_secret": "public-fallback"},
    {"max_containers": 2}, {"memory_snapshot": "gpu"}, {"max_inputs": 1},
    {"target_inputs": 2}, {"kind": "image"},
])
def test_stateful_unsafe_configuration_fails_closed(change):
    raw = read_json(CONFIG)
    raw.update(change)
    with pytest.raises(ValueError):
        validate(raw)


def test_deployment_registration_settings_without_cloud(monkeypatch):
    from runtime.serving import llm_runtime

    # Use the actual Modal decorators while spying on class registration;
    # no image construction, remote handles or GPU invocation.
    app = MagicMock()
    app.cls.return_value = lambda cls: cls
    image = MagicMock()
    image.add_local_file.return_value = image
    concurrent = MagicMock(return_value=lambda cls: cls)
    with patch.object(llm_runtime.modal, "App", return_value=app), \
         patch.object(llm_runtime.modal, "concurrent", concurrent), \
         patch.object(llm_runtime.modal, "web_server", wraps=llm_runtime.modal.web_server) as web, \
         patch.object(llm_runtime, "build_image", return_value=image), \
         patch.object(llm_runtime, "model_mounts", return_value={}):
        llm_runtime.create_llm_app(CONFIG)
    concurrent.assert_called_once_with(max_inputs=2, target_inputs=1)
    args = app.cls.call_args.kwargs
    assert args["max_containers"] == 1 and args["min_containers"] == 0
    assert args["secrets"] == [] and args["gpu"] == "RTX-PRO-6000"
    assert web.call_args.kwargs["requires_proxy_auth"] is True


def test_stateful_deploy_cli_recreate_offline(monkeypatch, capsys):
    from argparse import Namespace
    from cli.models import dispatch
    with patch("cli.models.subprocess.run") as runner:
        dispatch(Namespace(command="deploy", model="language-005", profile=None, dry_run=True))
        runner.assert_not_called()
    assert '"--strategy", "recreate"' in capsys.readouterr().out


def test_cpu_preflight_has_no_gpu_or_volume():
    import ast

    source = CONFIG.with_name("preflight.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    function = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute) and n.func.attr == "function"
                    and isinstance(n.func.value, ast.Name) and n.func.value.id == "app")
    kwargs = {k.arg: k.value for k in function.keywords}
    assert "gpu" not in kwargs and "volumes" not in kwargs
    assert kwargs["serialized"].value is False
    worker = (ROOT / "runtime/serving/lumine_preflight.py").read_text(encoding="utf-8")
    assert "--imports-only" in worker and "torch.cuda.is_available()" in worker


def test_packaging_profiles_share_weights_and_keep_session_boundaries():
    from runtime.config.model_cache import component_specs, cache_directory
    from runtime.serving.lumine_recipe import wheel_spec
    defaults = catalog("language-005")
    assert defaults["deployment_profile"] == "sash-portable"
    assert {r["profile"] for r in defaults["profiles"]} == {
        "sash-portable", "sash-source", "sash-wheels"}
    configs = {}
    for profile in ("sash-portable", "sash-source", "sash-wheels"):
        row = catalog("language-005", profile=profile)
        spec = validate(read_json(ROOT / "models" / row["directory"] / "model.json"))
        configs[profile] = spec
        assert row["engine"] == "sash" and row["stateful_session"]
        assert spec["stateful_session"] and spec["max_containers"] == 1
        assert requires_proxy_auth_for_spec(spec)
        assert spec["service"] not in model_specs()
        assert spec["service"] not in model_paths()
        assert spec["env"]["KV_CACHE_DTYPE"] == "fp8"
        assert (ROOT / "models" / row["directory"] / "app.py").is_file()
    portable, source, wheels = (configs[p] for p in (
        "sash-portable", "sash-source", "sash-wheels"))
    assert portable["env"]["ATTENTION_BACKEND"] == "portable"
    assert source["env"]["ATTENTION_BACKEND"] == "fa2"
    assert "ATTENTION_BACKEND" not in wheels["env"]
    assert "FLASH_ATTENTION_FORCE_BUILD=TRUE" in " ".join(source["build_commands"])
    assert wheels["build_commands"] == wheel_spec(portable)["build_commands"]
    assert all(component_specs(c) == component_specs(portable) and
               cache_directory(c) == cache_directory(portable) for c in configs.values())
    assert len({c["app_name"] for c in configs.values()}) == 3
    assert len({c["endpoint_label"] for c in configs.values()}) == 3
