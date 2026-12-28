import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", params=["video-enhance-004-taomate-refvsr-tela", "video-enhance-001-seedvr2-3b-int8-tela"])
def adapter(request):
    spec = importlib.util.spec_from_file_location("test_new_sr_" + request.param[:3], ROOT / "models" / request.param / "app.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_pin_and_command(adapter):
    mod = adapter
    assert mod.TELA_VERSION == "v0.5.26"
    assert mod.TELA_SHA256 == "72379e49013b21d967f68a9345c20fce5f6837e4ef264fb8cfe7caaa52f07195"
    assert len({asset[3] for asset in mod.ASSETS}) == len(mod.ASSETS)
    for _, revision, _, _, size, sha in mod.ASSETS:
        assert len(revision) == 40 and len(sha) == 64 and size > 100_000_000
    if mod.APP_NAME.startswith("017"):
        args = mod.build_command(Path("input.mp4"), Path("ref.png"), Path("prompt.txt"), Path("out.mp4"))
        assert "--upscaler" not in args and "-i" not in args
        assert args[args.index("--canvas") + 1] == "input.mp4"
        assert args[args.index("--latent-upscaler") + 1] == f"{mod.UPSAMPLER}:x2"
        assert args[args.index("--ref") + 1] == "ref.png:0.92mp"
        assert args[args.index("--prompt") + 1] == "@prompt.txt"
        assert args[args.index("--lora") + 1] == "none"
        assert f"{mod.ADAPTER}:1.0" in args
        with pytest.raises(ValueError):
            mod.build_command("in.mp4", "ref.png", "p.txt", "out.mp4", scale=3)
    else:
        assert mod.build_command("in.mp4", "out.mp4") == [
            "tela", "render", "-i", "in.mp4", "--upscaler",
            f"{mod.CHECKPOINT_PATH}:x2:quant=int8:vae={mod.VAE_PATH}", "-o", "out.mp4"]
        with pytest.raises(ValueError):
            mod.build_command("in.mp4", "out.mp4", scale=4)


def test_prepare_assets_pinned_and_cache_is_verified(adapter, monkeypatch, tmp_path):
    mod = adapter
    body = b"synthetic-not-model"
    digest = hashlib.sha256(body).hexdigest()
    target = tmp_path / "weights" / "asset.safetensors"
    assets = [("owner/repo", "a" * 40, "asset.safetensors", target, len(body), digest)]
    calls, commits = [], []

    def download(**kwargs):
        calls.append(kwargs)
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.write_bytes(body)
        return str(path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    monkeypatch.setattr(mod, "VOLUME", SimpleNamespace(commit=lambda: commits.append(True)))
    first = mod.prepare_assets(assets)
    assert first["assets"][0]["status"] == "downloaded" and target.read_bytes() == body
    assert calls[0]["repo_id"] == "owner/repo" and calls[0]["revision"] == "a" * 40
    assert json.loads(mod.asset_receipt(target).read_text())["sha256"] == digest
    second = mod.prepare_assets(assets)
    assert second["assets"][0]["status"] == "cached" and len(calls) == 1
    target.write_bytes(b"x" * len(body))
    mod.asset_receipt(target).unlink()
    with pytest.raises(RuntimeError, match="SHA256"):
        mod.prepare_assets(assets)
    assert len(commits) == 2 and target.read_bytes() == b"x" * len(body)


def test_prepare_wrong_download_never_published(adapter, monkeypatch, tmp_path):
    target = tmp_path / "bad.safetensors"

    def download(**kw):
        path = Path(kw["local_dir"]) / kw["filename"]
        path.write_bytes(b"bad!")
        return str(path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    monkeypatch.setattr(adapter, "VOLUME", SimpleNamespace(commit=lambda: pytest.fail("must not commit")))
    with pytest.raises(RuntimeError, match="manifest"):
        adapter.prepare_assets([("owner/repo", "a" * 40, "bad.safetensors", target, 4, "0" * 64)])
    assert not target.exists()


def test_media_contract_and_volume_path(adapter, monkeypatch, tmp_path):
    mod = adapter
    before = {"width": 1024, "height": 576, "fps": "24", "audio_tracks": 1, "frames": 73}
    after = dict(before, width=2048, height=1152)
    mod.validate_output(before, after, 2)
    for mismatch in (dict(width=2049), dict(audio_tracks=0), dict(fps="25"), dict(frames=74)):
        with pytest.raises(RuntimeError):
            mod.validate_output(before, dict(after, **mismatch), 2)
    if mod.APP_NAME.startswith("017"):
        mod.validate_canvas(before)
        for mismatch in (dict(width=1000), dict(fps="25"), dict(frames=72), dict(audio_tracks=2)):
            with pytest.raises(ValueError):
                mod.validate_canvas(dict(before, **mismatch))
    monkeypatch.setattr(mod, "VOLUME_ROOT", tmp_path)
    assert mod.volume_file("/inference/abc.mp4") == tmp_path / "inference/abc.mp4"
    for path in ("../../out.mp4", "a/../out.mp4", "a//b.mp4", r"a\..\out.mp4", "D:/target.mp4"):
        with pytest.raises(ValueError):
            mod.volume_file(path)


def test_gpu_wrapper_rejects_corrupt_result_without_publishing(adapter, monkeypatch, tmp_path):
    mod = adapter
    source, ref = tmp_path / "input.mp4", tmp_path / "ref.png"
    source.write_bytes(b"video")
    ref.write_bytes(b"image")
    before = {"width": 1024, "height": 576, "fps": "24", "audio_tracks": 1, "frames": 73}
    monkeypatch.setattr(mod, "VOLUME_ROOT", tmp_path)
    monkeypatch.setattr(mod, "require_assets", lambda _: None)
    monkeypatch.setattr(mod, "media_info", lambda path: before if path == source else dict(before, width=1024))
    monkeypatch.setattr(mod, "VOLUME", SimpleNamespace(commit=lambda: pytest.fail("must not commit")))
    if mod.APP_NAME.startswith("017"):
        monkeypatch.setattr(mod.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0))

    def fake_render(command, source, temporary, log_path):
        assert command[0:2] == ["tela", "render"]
        temporary.write_bytes(b"invalid")
        log_path.write_text("fixture")
        return {}

    monkeypatch.setattr(mod, "render", fake_render)
    with pytest.raises(RuntimeError, match="dimensions"):
        if mod.APP_NAME.startswith("017"):
            mod.refine_video.local("input.mp4", "ref.png", "positive prompt", "run/output.mp4")
        else:
            mod.upscale_video.local("input.mp4", "run/output.mp4")
    assert not (tmp_path / "run/output.mp4").exists()
    assert list((tmp_path / "run").glob("*.mp4")) == []


def test_local_download_is_atomic_on_truncated_result(adapter, tmp_path):
    out = tmp_path / "result.mp4"
    out.write_bytes(b"existing")
    volume = SimpleNamespace(read_file=lambda key: iter((b"bad",)))
    with pytest.raises(RuntimeError, match="size mismatch"):
        adapter.download_output(volume, "run/out.mp4", out, 12, "0" * 64)
    assert out.read_bytes() == b"existing"
    assert len(list(tmp_path.iterdir())) == 1


def test_gpu_wrapper_success_durable_receipt(adapter, monkeypatch, tmp_path):
    mod = adapter
    source, ref = tmp_path / "input.mp4", tmp_path / "ref.png"
    source.write_bytes(b"video")
    ref.write_bytes(b"image")
    before = {"width": 1024, "height": 576, "fps": "24", "audio_tracks": 1, "frames": 73}
    after = dict(before, width=2048, height=1152)
    monkeypatch.setattr(mod, "VOLUME_ROOT", tmp_path)
    monkeypatch.setattr(mod, "require_assets", lambda _: None)
    monkeypatch.setattr(mod, "media_info", lambda path: before if path == source else after)
    commits = []
    monkeypatch.setattr(mod, "VOLUME", SimpleNamespace(commit=lambda: commits.append(True)))
    if mod.APP_NAME.startswith("017"):
        monkeypatch.setattr(mod.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0))

    def render(command, source, temporary, log_path):
        temporary.write_bytes(b"synthetic-media")
        log_path.write_bytes(b"synthetic-log")
        return {"output_bytes": temporary.stat().st_size}

    monkeypatch.setattr(mod, "render", render)
    if mod.APP_NAME.startswith("017"):
        result = mod.refine_video.local("input.mp4", "ref.png", "positive prompt", "run/output.mp4")
    else:
        result = mod.upscale_video.local("input.mp4", "run/output.mp4")
    assert commits == [True]
    assert result["receipt_key"] == "run/output.metrics.json"
    assert result["output_sha256"] == hashlib.sha256(b"synthetic-media").hexdigest()
    assert json.loads((tmp_path / result["receipt_key"]).read_text()) == result
    assert (tmp_path / "run/output.mp4").read_bytes() == b"synthetic-media"


def test_oversized_input_and_existing_sidecars_reject(adapter, tmp_path):
    p = tmp_path / "input.mp4"
    p.write_bytes(b"12345")
    with pytest.raises(ValueError, match="bytes"):
        adapter.require_input(p, 4)
    adapter.require_input(p, 5)
    target = tmp_path / "out.mp4"
    target.with_suffix(".metrics.json").write_text("{}")
    with pytest.raises(FileExistsError, match="sidecar"):
        adapter.ensure_output_available(target)
