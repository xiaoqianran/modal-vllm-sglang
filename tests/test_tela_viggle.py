import importlib.util
import hashlib
from pathlib import Path

import pytest


@pytest.fixture()
def viggle():
    file = Path(__file__).resolve().parents[1] / "models/video-003-viggle-remake-tela/app.py"
    spec = importlib.util.spec_from_file_location("viggle_remake_app", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def arguments(command, flag):
    return [command[i + 1] for i, value in enumerate(command[:-1]) if value == flag]


def test_exact_release_and_mode_specific_weights(viggle):
    assert viggle.TELA_VERSION == "v0.5.26"
    swap = viggle.assets("swap")
    edit = viggle.assets("edit")
    assert swap["checkpoint"][2] == "int8/viggle_remake_swap_pruned_int8_convrot.safetensors"
    assert edit["checkpoint"][2] == "int8/viggle_remake_edit_pruned_int8_convrot.safetensors"
    assert swap["checkpoint"][5] != edit["checkpoint"][5]
    assert all(swap[name] == edit[name] for name in ("text", "video_vae", "audio_vae"))


def test_swap_preserves_order_and_forced_guide_audio(viggle):
    paths = {name: "/models/" + name for name in viggle.assets("swap")}
    command = viggle.render_command("swap", "replace character", 90, "0.57mp", 104, "",
                                    "/volume/guide.mp4", ["/volume/sheet.png"], paths, "/volume/out.mp4", "/tmp/prompt.txt", "0.28mp")
    assert command[:4] == ["tela", "render", "--preset", "viggle-remake"]
    assert arguments(command, "--ref") == ["/volume/guide.mp4:0.28mp", "/volume/sheet.png"]
    assert arguments(command, "--audio") == ["forced"]
    assert arguments(command, "--video-vae-decode") == [paths["video_vae"]]
    assert "--offline" in command
    assert arguments(command, "--prompt") == ["@/tmp/prompt.txt"]
    assert "--knots" not in command and "--pins" not in command
    assert command[-2:] == ["-o", "/volume/out.mp4"]


def test_edit_uses_official_sigma_schedule_and_partial_pins(viggle):
    paths = {name: "/models/" + name for name in viggle.assets("edit")}
    command = viggle.render_command("edit", "edit guide", 226, "1024x576", 7, "off,184",
                                    "guide.mp4", ["sheet.png", "key.png"], paths, "out.mp4", "prompt.txt")
    assert arguments(command, "--ref") == ["guide.mp4", "sheet.png", "key.png"]
    assert arguments(command, "--pins") == ["none,184"]
    assert arguments(command, "--knots") == [viggle.EDIT_KNOTS]
    assert arguments(command, "--checkpoint") == [paths["checkpoint"]]


@pytest.mark.parametrize("pins,count,frames", [("0", 2, 90), ("-1", 1, 90), ("90", 1, 90), ("3,3", 2, 90), ("none,,3", 3, 90)])
def test_reject_invalid_pins(viggle, pins, count, frames):
    with pytest.raises(ValueError):
        viggle.normalize_pins(pins, count, frames)


@pytest.mark.parametrize("frames,size,seed,mp", [(89, "0.57mp", 1, ""), (243, "0.57mp", 1, ""),
                                               (90, "1023x576", 1, ""), (90, "5mp", 1, ""),
                                               (90, "0.57mp", 0, ""), (90, "0.57mp", 1, "abc")])
def test_validate_bounds_before_allocating(viggle, frames, size, seed, mp):
    with pytest.raises(ValueError):
        viggle.validate_request("swap", "prompt", frames, size, seed, "", 1, mp)


def test_run_keys_reject_path_traversal_and_type_confusion(viggle):
    guide, refs, out = viggle.run_keys("0123456789ab", ".mp4", [".png", ".jpg"])
    assert guide.endswith("/guide.mp4") and refs[1].endswith("/ref1.jpg") and out.endswith("/output.mp4")
    with pytest.raises(ValueError):
        viggle.run_keys("../escape", ".mp4", [".png"])
    with pytest.raises(ValueError):
        viggle.run_keys("0123456789ab", ".mp4", [".mp4"])


def test_references_are_ordered_and_local(viggle, tmp_path):
    guide, first, second = tmp_path / "g.mp4", tmp_path / "a.png", tmp_path / "b.jpg"
    for path in (guide, first, second):
        path.write_bytes(b"test")
    import json
    _, paths = viggle.stage_inputs(str(guide), json.dumps([str(first), str(second)]))
    assert paths == [first.resolve(), second.resolve()]
    with pytest.raises(ValueError):
        viggle.stage_inputs(str(guide), "[]")
    with pytest.raises(ValueError):
        viggle.stage_inputs(str(guide), str(guide))


def test_verified_cache_reuse_and_reject_same_size_wrong_hash(viggle, monkeypatch, tmp_path):
    payload = b"good"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(viggle, "MODEL_ROOT", tmp_path / "models")
    monkeypatch.setattr(viggle, "HF_ROOT", tmp_path / "hf")
    spec = ("owner/repo", "revision", "model.safetensors", "diffusion_models/model.safetensors", len(payload), digest)
    shared = viggle.MODEL_ROOT / spec[3]
    shared.parent.mkdir(parents=True)
    shared.write_bytes(payload)
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        fetched = viggle.HF_ROOT / "hub/models--owner--repo/snapshots/revision/model.safetensors"
        fetched.parent.mkdir(parents=True, exist_ok=True)
        fetched.write_bytes(payload)
        return str(fetched)

    assert viggle.prepare_asset(spec, download)["status"] == "cached"
    assert not calls
    shared.write_bytes(b"evil")
    receipt = viggle.prepare_asset(spec, download)
    assert receipt["status"] == "downloaded"
    assert calls[0]["revision"] == "revision"
    assert shared.read_bytes() == b"evil"
    fetched = Path(receipt["path"])
    def no_hash(path):
        raise AssertionError("Verified snapshot should not be rehashed")
    with monkeypatch.context() as ctx:
        ctx.setattr(viggle, "sha256", no_hash)
        assert viggle.prepare_asset(spec, download)["status"] == "cached"
    fetched.unlink()

    def corrupt(**kwargs):
        return str(shared)

    with pytest.raises(RuntimeError):
        viggle.prepare_asset(spec, corrupt)



def test_resolved_asset_cannot_escape_roots(viggle, monkeypatch, tmp_path):
    monkeypatch.setattr(viggle, "MODEL_ROOT", tmp_path / "models")
    monkeypatch.setattr(viggle, "HF_ROOT", tmp_path / "hf")
    viggle.MODEL_ROOT.mkdir()
    outside = tmp_path / "model.safetensors"
    outside.write_bytes(b"data")
    spec = ("owner/repo", "revision", "model.safetensors", "model.safetensors", 4, "expected")
    escaping = viggle.MODEL_ROOT / ".." / "model.safetensors"
    with pytest.raises(ValueError, match="escapes"):
        viggle.asset_path(escaping, spec)
