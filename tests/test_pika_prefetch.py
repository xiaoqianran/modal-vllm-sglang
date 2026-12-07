"""CPU-only checks for the PRO 6000 prefetch experiment."""
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from runtime.config.model_spec import validate
from runtime.serving.pika_prefetch import (
    MIB, budget_bytes, checkpoint_files, chunks, finish_prefetch,
    memory_headroom, prefetch, start_prefetch,
)
from runtime.utils.files import read_json
from tools.pika_cold_start import BASE, check_gpu, item_for, profiles
from runtime.tasks.task_identity import intent_digest
from runtime.tasks.task_spec import prepare


def make_partition(root, name, weights):
    part = root / name
    part.mkdir()
    index = {}
    for component, size in weights.items():
        directory = part / component
        directory.mkdir()
        (directory / "model.safetensors").write_bytes(b"x" * size)
        index[component] = ["module", "Class"]
    (part / "model_index.json").write_text(json.dumps(index))
    return part


def test_selects_largest_fl2va_components_only(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    first = make_partition(root, "FL2VA", {"transformer": 40, "text_encoder": 30, "video_vae": 10})
    make_partition(root, "Ref2VA", {"transformer": 100})
    files = checkpoint_files(root, tmp_path)
    assert [p.parent.name for p, _ in files] == ["transformer", "text_encoder", "video_vae"]
    assert all(p.is_relative_to(first) for p, _ in files)
    plan = chunks(files, 45, chunk_size=16)
    assert sum(size for _, _, size in plan) == 45
    assert plan[-1][1:] == (0, 5)


def test_manifest_selects_only_named_shards(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    first = make_partition(root, "FL2VA", {"transformer": 32})
    directory = first / "transformer"
    (directory / "unused.safetensors").write_bytes(b"unneeded")
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model.safetensors", "b": "model.safetensors"}}))
    assert checkpoint_files(root, tmp_path) == [(directory / "model.safetensors", 32)]
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "../escape.safetensors"}}))
    with pytest.raises(ValueError):
        checkpoint_files(root, tmp_path)


def test_memory_limits_and_unknown_cgroup_fail_closed(tmp_path):
    group = tmp_path / "cgroup"
    group.mkdir()
    (group / "memory.current").write_text(str(8 * MIB * 1024))
    (group / "memory.max").write_text(str(16 * MIB * 1024))
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemAvailable: 12582912 kB\n")
    assert memory_headroom(24576 * MIB, cgroup=group, meminfo=meminfo) == 8192 * MIB
    assert budget_bytes(4096, 8192 * MIB) == 2048 * MIB
    (group / "memory.current").unlink()
    assert memory_headroom(24576 * MIB, cgroup=group, meminfo=meminfo) == 0


def test_prefetch_reads_exact_bytes_without_changes_and_skips_under_pressure(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    part = make_partition(root, "FL2VA", {"transformer": 40, "text_encoder": 30})
    original = (part / "transformer/model.safetensors").read_bytes()
    result = prefetch(root, tmp_path, 4096, 24576, headroom=lambda: 16 * 1024 * MIB)
    assert result["read_bytes"] == result["planned_bytes"] == 70
    assert (part / "transformer/model.safetensors").read_bytes() == original
    assert prefetch(root, tmp_path, 4096, 24576, headroom=lambda: 0)["status"] == "skipped"
    readings = iter([16 * 1024 * MIB, 0, 0])
    assert prefetch(root, tmp_path, 4096, 24576, headroom=lambda: next(readings))["read_bytes"] == 0


def test_profiles_strict_gpu_no_quality_changes_and_no_default_prefetch():
    base = read_json(BASE)
    arms = profiles(base, "test")
    assert "pika_prefetch_mib" not in base
    for name, spec in arms.items():
        assert spec["gpu"] == "RTX-PRO-6000"
        assert spec["app_name"] != base["app_name"]
        assert spec["model"] == base["model"]
        assert spec["defaults"] == base["defaults"]
        assert spec["uv_packages"] == base["uv_packages"]
        assert spec["command"] == base["command"] + ["--model-variant", "fl2va"]
        assert prepare(spec, item_for(1, 768))[0]["num_inference_steps"] == 6
    assert arms["control"]["pika_prefetch_mib"] == 0
    assert arms["prefetch"]["pika_prefetch_mib"] == 4096
    assert prepare(arms["control"], item_for(1, 768))[0] == prepare(arms["prefetch"], item_for(1, 768))[0]
    for change in ({"gpu": ["RTX-PRO-6000", "B200+"]}, {"memory_snapshot": "gpu"},
                   {"pika_prefetch_mib": 9000}, {"pika_prefetch_mib": True},
                   {"command": base["command"]},
                   {"command": base["command"] + ["--model-variant", "ref2va"]}):
        with pytest.raises(ValueError):
            validate({**arms["prefetch"], **change})


def test_no_prefetch_for_other_gpu_and_helper_launch_failure_is_nonfatal():
    spec = profiles(read_json(BASE), "test")["prefetch"]
    paths = {"model": Path("/data/model")}
    with patch("runtime.serving.pika_prefetch.sys.platform", "linux"), \
         patch("runtime.serving.pika_prefetch.subprocess.Popen") as popen:
        assert start_prefetch(spec, paths, "NVIDIA B200") is None
        popen.assert_not_called()
        popen.side_effect = OSError("unavailable")
        assert start_prefetch(spec, paths, "NVIDIA RTX PRO 6000 Blackwell Server Edition") is None
        popen.assert_called_once()
    process = Mock()
    process.poll.return_value = None
    finish_prefetch(process)
    process.terminate.assert_called_once()
    process.wait.assert_called_once()


def test_benchmark_rejects_wrong_gpu_and_identity():
    spec = profiles(read_json(BASE), "test")["prefetch"]
    info = {"spec_hash": intent_digest(spec), "cache_fingerprint": "f",
            "deployment_version": "v", "container_id": "container",
            "engine_gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition"}
    check_gpu(info, spec, "f", "v")
    with pytest.raises(RuntimeError):
        check_gpu({**info, "engine_gpu_name": "NVIDIA B200"}, spec, "f", "v")



def test_engine_health_failure_cleans_prefetch_and_engine():
    from types import SimpleNamespace
    from runtime.serving.model_runtime import ModelRuntime

    spec = profiles(read_json(BASE), "test")["prefetch"]
    runtime = SimpleNamespace(spec=spec)
    engine, helper = Mock(), Mock()
    gpu = {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition"}
    with patch("runtime.serving.model_runtime.snapshot_environment", return_value=gpu), \
         patch("runtime.serving.model_runtime.subprocess.Popen", return_value=engine), \
         patch("runtime.serving.pika_prefetch.start_prefetch", return_value=helper) as start, \
         patch("runtime.serving.pika_prefetch.finish_prefetch") as finish, \
         patch("runtime.serving.process_lifecycle.stop_process") as stop, \
         patch("runtime.serving.process_lifecycle.wait_for_health", side_effect=RuntimeError("not ready")) as health:
        with pytest.raises(RuntimeError, match="not ready"):
            ModelRuntime._prepare_engine(runtime, {"model": Path("/data/model")})
        start.assert_called_once()
        finish.assert_called_once_with(helper)
        stop.assert_called_once_with(engine)
        assert health.call_args.kwargs["interval"] == 0.5
