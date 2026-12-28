"""CPU tests for model 016; no Modal calls, downloads or GPU allocation."""
import importlib.util
import sys
from pathlib import Path

import pytest
from PIL import Image

MODEL = Path(__file__).resolve().parents[1] / "models/image-004-ideogram-4.6-dev-tela"
spec = importlib.util.spec_from_file_location("ideogram_contract", MODEL / "ideogram_contract.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


def request(**changes):
    args = dict(prompt="A poster", size="", seed=42, steps=12, reference_names=None, canvas_name="",
                mask_name="", snapback=True, denoise=1.0, mask_feather=0, facefix=False)
    return c.validate_request(**(args | changes))


def test_pins_and_root():
    assert len(c.ASSETS) == 3
    assert len(c.REVISION) == 40
    assert len(c.TELA_SHA256) == 64
    assert all(0 < size and len(digest) == 64 for size, digest in c.ASSETS.values())
    assert c.MODEL_ROOT.name == c.REVISION


def test_t2i_and_ref_and_inpaint_cli_paths(tmp_path):
    base = dict(model_root=tmp_path / "models", directory=tmp_path, prompt_file=tmp_path / "prompt.txt",
                output_file=tmp_path / "out.png")
    argv = c.build_command(**base, size="1024x1024")
    assert argv[:2] == ["tela", "render"]
    assert argv[argv.index("--size")+1] == "1024x1024"
    assert argv[argv.index("--prompt")+1].startswith("@")
    assert argv[argv.index("--vae")+1].endswith("flux2-vae.safetensors")
    assert argv[argv.index("--frames")+1] == "1"
    assert "--ref" not in argv and "--canvas" not in argv
    assert argv[-2:] == ["-o", str(tmp_path / "out.png")]

    argv = c.build_command(**base, reference_names=["a.png", "b.jpg"], snapback=False)
    assert "--size" not in argv
    assert [argv[i+1] for i, flag in enumerate(argv) if flag == "--ref"] == [
        str(tmp_path / "a.png"), str(tmp_path / "b.jpg")]
    assert argv[argv.index("--snapback")+1] == "off"

    argv = c.build_command(**base, canvas_name="a.png", mask_name="mask.png", denoise=0.9,
                           mask_feather=20, facefix=True)
    assert argv[argv.index("--canvas")+1] == str(tmp_path / "a.png")
    assert argv[argv.index("--mask")+1] == str(tmp_path / "mask.png") + ":feather=20"
    assert argv[argv.index("--facefix")+1] == "on"
    assert argv[argv.index("--denoise")+1] == "0.9"
    assert "--ref" not in argv


@pytest.mark.parametrize("overrides", [
    {"size":"123x456"}, {"size":"8192x8192"}, {"size":"4096x256"}, {"size":"1023x1024"},
    {"seed":True}, {"seed":-1}, {"steps":0}, {"prompt":" "}, {"reference_names":"a.png"},
    {"reference_names":["../secret.png"]}, {"reference_names":["x.png"],"canvas_name":"a.png"},
    {"mask_name":"mask.png"}, {"canvas_name":"a.png","mask_name":"mask.jpg"},
    {"denoise":0.8}, {"denoise":float("nan")}, {"facefix":True}, {"mask_feather":1},
])
def test_rejects_invalid_arguments(overrides):
    with pytest.raises(ValueError):
        request(**overrides)


def test_validation_allows_supported_modes():
    assert request() == ([], "", "")
    assert request(size="1536x2048", reference_names=["a.png", "b.webp"], snapback=False) == (
        ["a.png", "b.webp"], "", "")
    assert request(canvas_name="a.jpg", mask_name="mask.png", denoise=0.9, mask_feather=20, facefix=True) == (
        [], "a.jpg", "mask.png")


def test_containment_and_input_validation(tmp_path):
    with pytest.raises(ValueError):
        c.run_path("../other")
    assert c.run_path("1"*32).endswith("1"*32)
    Image.new("RGB", (256,256), "red").save(tmp_path / "a.png")
    Image.new("L", (256,256), 255).save(tmp_path / "mask.png")
    info = c.validate_images(tmp_path, [], "a.png", "mask.png")
    assert info["a.png"] == ((256,256), "PNG")
    Image.new("L", (512,256), 255).save(tmp_path / "mask.png")
    with pytest.raises(ValueError, match="match canvas"):
        c.validate_images(tmp_path, [], "a.png", "mask.png")
    (tmp_path / "bad.png").write_bytes(b"not an image")
    with pytest.raises(OSError):
        c.image_info(tmp_path / "bad.png")


def test_prepared_receipt_rejects_missing_or_forged(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(c, "ASSETS", {"x": (3, "a"*64)})
    with pytest.raises(FileNotFoundError):
        c.check_prepared(tmp_path)
    (tmp_path / "x").write_bytes(b"abc")
    receipt = {"repo": c.REPO, "revision": c.REVISION, "assets": {"x": {"bytes": 3, "sha256": "a"*64}}}
    (tmp_path / "prepared.json").write_text(json.dumps(receipt))
    assert c.check_prepared(tmp_path) == receipt
    (tmp_path / "x").write_bytes(b"abcd")
    with pytest.raises(FileNotFoundError):
        c.check_prepared(tmp_path)


def _load_app():
    spec = importlib.util.spec_from_file_location("ideogram_app_cpu_test", MODEL / "app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    return app


def test_local_preflight_rejects_bad_destination_and_reference_budget(tmp_path, monkeypatch):
    app = _load_app()

    class NoCloud:
        def __getattr__(self, name):
            raise AssertionError("Preflight should not dispatch cloud work: " + name)

    monkeypatch.setattr(app, "VOLUME", NoCloud())
    monkeypatch.setattr(app, "render_image", NoCloud())
    with pytest.raises(ValueError, match="end in .png"):
        app.main(prompt="poster", output_path=str(tmp_path / "out.jpg"))
    existing = tmp_path / "existing.png"
    existing.write_bytes(b"untouched")
    with pytest.raises(FileExistsError):
        app.main(prompt="poster", output_path=str(existing))
    assert existing.read_bytes() == b"untouched"
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    a.touch()
    b.touch()
    a.write_bytes(b"input")
    b.write_bytes(b"input")
    monkeypatch.setattr(app, "image_info", lambda path: ((4096,4096), "PNG"))
    with pytest.raises(ValueError, match="reference tokens"):
        app.main(prompt="poster", references=f"{a}|{b}", output_path=str(tmp_path / "valid.png"))


def test_local_mocked_readback_no_overwrite_and_integrity(tmp_path, monkeypatch):
    import json
    import hashlib
    app = _load_app()
    data = b"mocked engine bytes"
    calls = []

    class Volume:
        def read_file(self, key):
            if key.endswith("prepared.json"):
                return iter([json.dumps(c.prepared_manifest()).encode()])
            assert key.endswith("/output.png")
            return iter([data])

    class Renderer:
        @staticmethod
        def remote(*args):
            calls.append(args)
            return {"output_key": c.run_path(args[0])+"/output.png", "output_bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest()}

    monkeypatch.setattr(app, "VOLUME", Volume())
    monkeypatch.setattr(app, "render_image", Renderer())
    destination = tmp_path / "out.png"
    app.main(prompt="poster", output_path=str(destination))
    assert len(calls) == 1 and destination.read_bytes() == data
    with pytest.raises(FileExistsError):
        app.main(prompt="poster", output_path=str(destination))
    assert len(calls) == 1

    class BadRenderer(Renderer):
        @staticmethod
        def remote(*args):
            return Renderer.remote(*args) | {"sha256": "0"*64}

    monkeypatch.setattr(app, "render_image", BadRenderer())
    bad = tmp_path / "bad.png"
    with pytest.raises(RuntimeError, match="integrity mismatch"):
        app.main(prompt="poster", output_path=str(bad))
    assert not bad.exists() and not list(tmp_path.glob("*.partial"))
