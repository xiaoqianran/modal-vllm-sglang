import hashlib
import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("test_h3_tela_expansion", ROOT / "models/video-002-minimax-h3-tela/app.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def opts(**overrides):
    return dict(kind="video", operation="generate", prompt="original synthetic scene", size="", seed=7,
                frames=124, shots=[], extend_frames=39, denoise=0.65, feather=12, plato="off",
                step_cache="off", spectral="off", spark=False, dit="auto", attention="auto", steps=0,
                image_vae="minimax") | overrides


def cmd(options, **overrides):
    _, files = mod.advanced_assets(options)
    paths = {k: Path("/models") / item[3] / item[2] for k, item in files.items()}
    paths["encoder"] = Path("/models/encoder")
    return mod.advanced_command(options, paths, Path("/run/result.mp4"), Path("/run/prompt.txt"),
                                Path("/run/source.mp4"), Path("/run/mask.png"), Path("/run/shots.json"),
                                **overrides)


def value(command, flag):
    return command[command.index(flag) + 1]


def test_release_and_legacy_assets():
    assert mod.TAG == "v0.5.26"
    assert mod.SHA256 == "72379e49013b21d967f68a9345c20fce5f6837e4ef264fb8cfe7caaa52f07195"
    assert mod.assets("video")[1][0].endswith("minimax_h3_fl2va_bf16.safetensors")
    assert mod.assets("image")[1][0].endswith("minimax_h3_image_pruned_int8_convrot.safetensors")


def test_extended_video_uses_fl2va_turbo_and_inherits_size():
    command = cmd(opts(operation="extend"))
    assert "fl2va_pruned_int8" in value(command, "--checkpoint")
    assert value(command, "--extend").endswith(":39")
    assert value(command, "--knots") == mod.EXTEND_SPEC
    assert "--size" not in command
    assert "--video-vae-decode" in command
    assert any("fl2v_turbo_8step" in x and x.endswith(":1.0:fold") for x in command)


def test_dub_uses_ref2va_and_source_inherited_geometry():
    command = cmd(opts(operation="dub"))
    assert "ref2va_pruned_int8" in value(command, "--checkpoint")
    assert value(command, "--dub").endswith("source.mp4")
    assert "--frames" not in command and "--size" not in command and "--audio" not in command


def test_storyboard_uses_file_and_no_conflicting_prompt():
    command = cmd(opts(operation="shots", shots=[{"prompt": "first", "frames": 39}, {"prompt": "second", "seconds": 2}]))
    assert value(command, "--shots").endswith("shots.json")
    assert "--prompt" not in command
    assert value(command, "--frames") == "124"
    assert value(command, "--audio") == "generate"
    with pytest.raises(ValueError):
        mod.validate_shots([{"prompt": "a", "ref": "/etc/passwd"}])


@pytest.mark.parametrize("op", ["inpaint", "facefix"])
def test_image_edit_has_video_encoder_and_optional_ostris(op):
    command = cmd(opts(kind="image", operation=op, image_vae="ostris"))
    assert "image_pruned_int8" in value(command, "--checkpoint")
    assert "ostris_h3_image_vae_fp16" in value(command, "--image-vae")
    assert "--video-vae" in command
    assert value(command, "--frames") == "1"
    assert value(command, "--audio") == "none"
    assert value(command, "--mask").endswith(":feather=12")
    assert ("--facefix" in command) == (op == "facefix")


def test_video_edit_preserves_existing_audio_or_no_track():
    yes = cmd(opts(operation="facefix"), source_has_audio=True)
    no = cmd(opts(operation="facefix"), source_has_audio=False)
    assert value(yes, "--audio").endswith("source.mp4")
    assert value(no, "--audio") == "none"


@pytest.mark.parametrize("steps", [2, 4])
def test_pi_h3_uses_correct_adapter_no_video_vae(steps):
    command = cmd(opts(operation="pi-h3", steps=steps))
    assert f"pi_h3_1_5_{steps}step_dwd_adapter" in value(command, "--dwd-adapter")
    assert value(command, "--sampler") == "piflow"
    assert value(command, "--steps") == str(steps)
    assert value(command, "--cfg") == "1.0"
    assert "--video-vae" not in command and "--video-vae-decode" not in command


@pytest.mark.parametrize("size", ["2b", "4b", "8b"])
def test_plato_pinned_data_asset(size):
    options = opts(plato=size)
    _, files = mod.advanced_assets(options)
    assert files["plato_key"][0] == "sfumato-ai/tela-showcase"
    assert files["plato_key"][4] == "dataset"
    assert len(files["plato_key"][5]) == 64
    assert f"qwen3vl_{size}_to_h3_32b_ridge" in value(cmd(options), "--plato-key")


def test_acceleration_is_explicit_and_nvfp4_uses_real_checkpoint():
    command = cmd(opts(dit="nvfp4", attention="fp4", spark=True, step_cache="liteca"))
    assert "fl2va-nvfp4.safetensors" in value(command, "--checkpoint")
    assert "dit=nvfp4" in command and "attn=fp4" in command
    assert value(command, "--spark") == "on"
    assert value(command, "--step-cache") == "liteca"
    assert value(cmd(opts(spectral="speed")), "--spectral") == "speed"
    assert value(cmd(opts(step_cache="tea")), "--step-cache") == "tea"


@pytest.mark.parametrize("invalid", [
    dict(kind="image", step_cache="liteca"),
    dict(step_cache="liteca", spectral="on"),
    dict(operation="dub", spectral="on"),
    dict(operation="dub", size="864x480"),
    dict(operation="extend", extend_frames=40),
    dict(operation="extend", extend_frames=124),
    dict(operation="facefix", dit="nvfp4"),
    dict(operation="pi-h3", steps=3),
    dict(size="48x64"),
    dict(kind="image", operation="dub"),
    dict(kind="image", dit="bf16"),
    dict(kind="video", image_vae="ostris"),
])
def test_incompatible_options_rejected_before_remote(invalid):
    with pytest.raises(ValueError):
        mod.validate_advanced(opts(**invalid))


def test_media_stage_receipt_checks_ext_hash_and_size(tmp_path):
    path = tmp_path / "source.mp4"
    path.write_bytes(b"original")
    _, receipt = mod.media_receipt(path, mod.VIDEO_SUFFIXES)
    mod.validate_media(opts(operation="dub"), receipt, {})
    assert mod.verify_input(tmp_path, "source", receipt) == path
    path.write_bytes(b"changed!")
    with pytest.raises(ValueError):
        mod.verify_input(tmp_path, "source", receipt)
    with pytest.raises(ValueError):
        mod.validate_media(opts(operation="dub"), dict(receipt, suffix=".exe"), {})
    with pytest.raises(ValueError):
        mod.run_key("../escape")


def test_volume_download_is_atomic_and_hash_checked(tmp_path):
    data = bytes.fromhex("000000186674797069736f6d") + b"test fixture"
    class Volume:
        def read_file(self, key):
            assert key == "run/result.mp4"
            return iter([data[:6], data[6:]])
    output = tmp_path / "output.mp4"
    receipt = {"output_key": "run/result.mp4", "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    mod.download_verified(Volume(), receipt, output, "video")
    assert output.read_bytes() == data
    with pytest.raises(RuntimeError):
        mod.download_verified(Volume(), dict(receipt, sha256="0"*64), output, "video")
    assert output.read_bytes() == data and list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("steps", [0, 4])
def test_anyflow2_uses_pinned_ref2va_schedule(steps):
    options = opts(operation="anyflow2", steps=steps)
    dit, files = mod.advanced_assets(options)
    assert dit == "int8"
    assert "ref2va_pruned_int8" in files["checkpoint"][2]
    assert files["lora"] == ("sfumato-ai/AnyFlow2-H3-safetensors",
                             "307aed09492004934638de633180ac1b718b82fb",
                             "anyflow2_h3_ref2va_33b_4step_bf16.safetensors", "", "model",
                             "edd7064a18d9d491be483fae8474800cd3d9a60ef6295c9b2d46493448251262")
    command = cmd(options)
    assert value(command, "--sampler") == "euler"
    assert value(command, "--steps") == "4"
    assert value(command, "--shift") == "12/3"
    assert value(command, "--cfg") == "1.0"
    assert value(command, "--size") == "864x480"
    assert value(command, "--audio") == "generate"
    assert "--knots" not in command
    assert any("anyflow2_h3_ref2va" in x and x.endswith(":1.0:fold") for x in command)


@pytest.mark.parametrize("override", [
    {"kind": "image"}, {"steps": 2}, {"frames": 125}, {"plato": "2b"},
    {"dit": "bf16"}, {"step_cache": "tea"},
])
def test_anyflow2_rejects_unsupported_settings(override):
    with pytest.raises(ValueError):
        mod.validate_advanced(opts(operation="anyflow2", **override))


def test_anyflow2_uses_revision_scoped_cache_and_verifies_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "ANYFLOW_ROOT", tmp_path)
    _, files = mod.advanced_assets(opts(operation="anyflow2"))
    path = tmp_path / files["lora"][2]
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        mod.asset_path(files["lora"])
    with pytest.raises(ValueError):
        mod.validate_media(opts(operation="anyflow2"), {"unexpected": True}, {})


def singularity_opts(**overrides):
    return opts(operation=mod.SINGULARITY_OP, seed=42) | overrides


def test_singularity_v3_full_int8_pinned_and_explicit_native_schedule():
    options = singularity_opts()
    dit, files = mod.advanced_assets(options)
    assert dit == "int8"
    assert files["checkpoint"] == ("DataifyResearch/Minimax-h3_Singularity_V3",
                                   "6a071b1cab44c5ace5b611644673683005d42653",
                                   "Minimax-h3_Singularity_ref2va_v3_int8.safetensors", "", "model",
                                   "ad57a3e799d568194193c5035a0f947140b2630f0ed9125465d0b95338527c48")
    assert set(files) == {"checkpoint", "video_vae", "audio_vae"}
    paths = {k: Path("/models") / item[2] for k, item in files.items()}
    paths["encoder"] = Path("/models/encoder")
    command = mod.advanced_command(options, paths, "/run/result.mp4", "/run/prompt.txt", Path("/run/ref.png"))
    assert value(command, "--ref") == str(Path("/run/ref.png")) + ":match"
    assert value(command, "--size") == "864x480"
    assert value(command, "--frames") == "124"
    assert value(command, "--seed") == "42"
    assert value(command, "--steps") == "50"
    assert value(command, "--shift") == "12/3"
    assert value(command, "--cfg") == "1.0"
    assert value(command, "--sampler") == "euler"
    assert value(command, "--lora") == "none"
    assert value(command, "--spark") == "off"
    assert value(command, "--spectral") == "off"
    assert value(command, "--step-cache") == "off"
    assert value(command, "--ref-cache") == "off"
    assert value(command, "--ref-tokens") == "full"
    assert "attn-dense=f16" in command and "text=bf16" in command and "dit=int8" in command
    assert "--knots" not in command and "--canvas" not in command and "--prompt-neg" not in command
    with pytest.raises(ValueError, match="one image"):
        mod.advanced_command(options, paths, "/run/result.mp4", "/run/prompt.txt")


@pytest.mark.parametrize("override", [
    {"kind": "image"}, {"steps": 8}, {"size": "1280x720"}, {"seed": 7},
    {"frames": 107}, {"dit": "nvfp4"}, {"plato": "4b"}, {"spark": True},
    {"attention": "fp8"}, {"step_cache": "tea"}, {"spectral": "speed"},
])
def test_singularity_v3_rejects_incomparable_benchmark_flags(override):
    with pytest.raises(ValueError):
        mod.validate_advanced(singularity_opts(**override))


def test_singularity_v3_requires_exactly_one_image_reference(tmp_path):
    ref = tmp_path / "ref.png"
    ref.write_bytes(b"owned fixture")
    _, receipt = mod.media_receipt(ref, mod.IMAGE_SUFFIXES)
    mod.validate_media(singularity_opts(), receipt, {})
    assert mod.verify_input(tmp_path, "ref", receipt) == ref
    for source, mask in (({}, {}), (dict(receipt, suffix=".mp4"), {}), (receipt, receipt)):
        with pytest.raises(ValueError):
            mod.validate_media(singularity_opts(), source, mask)


def test_singularity_v3_revision_scoped_cache_requires_size_and_sha(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "SINGULARITY_ROOT", tmp_path)
    _, files = mod.advanced_assets(singularity_opts())
    path = tmp_path / files["checkpoint"][2]
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="byte count mismatch"):
        mod.asset_path(files["checkpoint"])
    monkeypatch.setattr(mod, "SINGULARITY_BYTES", len(b"invalid"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        mod.asset_path(files["checkpoint"])
    item = (*files["checkpoint"][:-1], hashlib.sha256(b"invalid").hexdigest())
    assert mod.asset_path(item) == path


def test_singularity_candidate_can_report_actual_frame_count_and_audio(monkeypatch):
    from types import SimpleNamespace
    import json
    fixture = {"streams": [
        {"codec_type": "video", "width": 864, "height": 480, "nb_frames": "124", "avg_frame_rate": "24/1"},
        {"codec_type": "audio", "sample_rate": "32000", "channels": 2},
    ], "format": {"duration": "5.167"}}
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=json.dumps(fixture)))
    result = mod.singularity_video_metrics("out.mp4")
    assert result["actual_frames"] == 124 and result["audio_channels"] == 2
    assert result["duration"] == 5.167
    fixture["streams"].pop()
    with pytest.raises(RuntimeError, match="audio"):
        mod.singularity_video_metrics("out.mp4")


def test_singularity_cpu_preflight_checks_each_native_int8_marker(tmp_path):
    import json
    path = tmp_path / "header-fixture.safetensors"
    def fixture(last_groupsize):
        header, payload = {}, bytearray()
        for i in range(250):
            stem = f"test.{i}" + (".adaln_proj.linear" if i == 0 else ".attn.qkv_proj")
            groupsize = 64 if i == 0 else (last_groupsize if i == 249 else 256)
            header[stem + ".weight"] = {"dtype": "I8", "shape": [1, 2688 if i == 0 else 5376]}
            header[stem + ".weight_scale"] = {"dtype": "F32", "shape": [1, 1]}
            marker = json.dumps({"format": "int8_tensorwise", "convrot": True,
                                 "convrot_groupsize": groupsize}).encode()
            header[stem + ".comfy_quant"] = {"dtype": "U8", "data_offsets": [len(payload), len(payload)+len(marker)]}
            payload.extend(marker)
        raw = json.dumps(header).encode()
        path.write_bytes(len(raw).to_bytes(8, "little") + raw + payload)
    fixture(256)
    assert mod.check_singularity_quant_layout(path) == 250
    fixture(64)
    with pytest.raises(ValueError, match="does not support"):
        mod.check_singularity_quant_layout(path)


def test_singularity_failure_persists_bounded_tail_and_original_error(tmp_path, monkeypatch, capsys):
    import json
    from types import SimpleNamespace
    (tmp_path / "tela.log").write_bytes(b"PREFIX_SHOULD_NOT_PRINT" + b"x"*16384 + b"NATIVE FAILURE")
    seen = []
    monkeypatch.setattr(mod, "VOLUME", SimpleNamespace(commit=lambda: seen.append("commit")))
    mod.persist_singularity_failure(tmp_path, RuntimeError("native render failed"))
    printed = capsys.readouterr().out
    assert "NATIVE FAILURE" in printed and "PREFIX_SHOULD_NOT_PRINT" not in printed
    record = json.loads((tmp_path / "failure.json").read_text())
    assert record == {"status": "failed", "error_type": "RuntimeError",
                      "error": "native render failed", "log": "tela.log"}
    assert seen == ["commit"]


def test_singularity_prepare_only_uses_cpu_region_and_no_gpu(monkeypatch):
    from types import SimpleNamespace
    calls = []
    def options(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(remote=lambda spec: {"checkpoint": "/volume/shared/model"})
    monkeypatch.setattr(mod, "prepare_advanced", SimpleNamespace(with_options=options))
    monkeypatch.setattr(mod, "render_advanced", None)
    result = mod.run_advanced_local(singularity_opts(), "", "", prepare_only=True)
    assert calls == [{"region": "ap-southeast", "retries": 0, "volumes": {"/volume": mod.VOLUME}}]
    assert result["status"] == "prepared" and result["gpu_called"] is False
    with pytest.raises(ValueError, match="omit source"):
        mod.run_advanced_local(singularity_opts(), "fixture.png", "", prepare_only=True)
    with pytest.raises(ValueError, match="requires Singularity"):
        mod.run_advanced_local(opts(), "", "", prepare_only=True)


def test_singularity_v3_full_bf16_pinned_and_same_native_schedule():
    options = singularity_opts(dit="bf16")
    dit, files = mod.advanced_assets(options)
    assert dit == "bf16"
    assert files["checkpoint"] == ("DataifyResearch/Minimax-h3_Singularity_V3",
                                   "6a071b1cab44c5ace5b611644673683005d42653",
                                   "Minimax-h3_Singularity_ref2va_v3_bf16.safetensors", "", "model",
                                   "e518adb99f77b51317bc97a39c96f521b270d873712c0c060bc7e423a03466fa")
    paths = {k: Path("/models") / item[2] for k, item in files.items()}
    paths["encoder"] = Path("/models/encoder")
    command = mod.advanced_command(options, paths, "/run/result.mp4", "/run/prompt.txt", Path("/run/ref.png"))
    assert set(files) == {"checkpoint", "video_vae", "audio_vae"}
    assert value(command, "--ref") == str(Path("/run/ref.png")) + ":match"
    for flag, expected in (("--steps", "50"), ("--shift", "12/3"), ("--cfg", "1.0"),
                           ("--frames", "124"), ("--size", "864x480"), ("--seed", "42"),
                           ("--sampler", "euler"), ("--lora", "none"), ("--spark", "off"),
                           ("--step-cache", "off"), ("--spectral", "off")):
        assert value(command, flag) == expected
    assert "dit=bf16" in command and "dit=int8" not in command
    assert "text=bf16" in command and "attn-dense=f16" in command
    receipt = mod.singularity_checkpoint_receipt("bf16")
    assert receipt == {"dit": "bf16", "checkpoint_filename": files["checkpoint"][2],
                       "checkpoint_bytes": 66280502560, "checkpoint_sha256": files["checkpoint"][5]}
    assert mod.singularity_checkpoint_receipt("auto")["dit"] == "int8"


def test_singularity_bf16_uses_sibling_cache_without_invalidating_int8(tmp_path, monkeypatch):
    int8_root = tmp_path / "model"
    int8_root.mkdir()
    (int8_root / mod.SINGULARITY_FILE).write_bytes(b"int8 fixture")
    monkeypatch.setattr(mod, "SINGULARITY_ROOT", int8_root)
    _, files = mod.advanced_assets(singularity_opts(dit="bf16"))
    bf16_root = tmp_path / "bf16"
    bf16_root.mkdir()
    path = bf16_root / files["checkpoint"][2]
    path.write_bytes(b"bf16 fixture")
    assert list(int8_root.iterdir()) == [int8_root / mod.SINGULARITY_FILE]
    with pytest.raises(ValueError, match="byte count mismatch"):
        mod.asset_path(files["checkpoint"])
    monkeypatch.setattr(mod, "SINGULARITY_BF16_BYTES", len(b"bf16 fixture"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        mod.asset_path(files["checkpoint"])
    item = (*files["checkpoint"][:-1], hashlib.sha256(b"bf16 fixture").hexdigest())
    assert mod.asset_path(item) == path


def test_singularity_cpu_bf16_preflight_requires_full_unpruned_header(tmp_path):
    import json
    path = tmp_path / "synthetic-bf16-header.safetensors"
    prefix = "model.diffusion_model."
    header = {
        prefix + "audio_patch_proj.weight": {"dtype": "F32", "shape": [5376, 32]},
        prefix + "time_embedder.proj_in.weight": {"dtype": "F32", "shape": [5376, 256]},
        prefix + "time_embedder.proj_out.weight": {"dtype": "F32", "shape": [2688, 5376]},
        prefix + "final_layer.adaln_proj.linear.weight": {"dtype": "BF16", "shape": [10752, 2688]},
        prefix + "token_refiner.blocks.0.attn.qkv_proj.weight": {"dtype": "BF16", "shape": [21504, 5376]},
    }
    for i in range(50):
        header[prefix + f"blocks.{i}.adaln_proj.linear.weight"] = {"dtype": "BF16", "shape": [96768, 2688]}
        header[prefix + f"blocks.{i}.attn.qkv_proj.weight"] = {"dtype": "BF16", "shape": [21504, 5376]}
    for i in range(420):
        header[f"synthetic_bf16.{i}"] = {"dtype": "BF16", "shape": [1]}
    for i in range(10):
        header[f"synthetic_f32.{i}"] = {"dtype": "F32", "shape": [1]}
    def write():
        raw = json.dumps(header).encode()
        path.write_bytes(len(raw).to_bytes(8, "little") + raw)
    write()
    assert mod.check_singularity_bf16_layout(path) == {"BF16": 522, "F32": 13}
    key = prefix + "blocks.49.adaln_proj.linear.weight"
    header[key]["shape"] = [96768, 8]  # pruned variant must not pass as full
    write()
    with pytest.raises(ValueError, match="tensor layout"):
        mod.check_singularity_bf16_layout(path)
    header[key]["dtype"] = "I8"
    write()
    with pytest.raises(ValueError, match="layout"):
        mod.check_singularity_bf16_layout(path)


def test_singularity_prepare_bf16_records_actual_artifact(monkeypatch):
    from types import SimpleNamespace
    calls = []
    def options(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(remote=lambda spec: {"checkpoint": "/volume/shared/bf16"})
    monkeypatch.setattr(mod, "prepare_advanced", SimpleNamespace(with_options=options))
    monkeypatch.setattr(mod, "render_advanced", None)
    result = mod.run_advanced_local(singularity_opts(dit="bf16"), "", "", prepare_only=True)
    assert result["dit"] == "bf16" and result["gpu_called"] is False
    assert result["checkpoint_sha256"] == mod.SINGULARITY_BF16_SHA256
    assert result["checkpoint_bytes"] == mod.SINGULARITY_BF16_BYTES
    assert calls == [{"region": "ap-southeast", "retries": 0, "volumes": {"/volume": mod.VOLUME}}]


def warm_opts(**overrides):
    return singularity_opts(dit="bf16", warm_benchmark=True) | overrides


def test_warm_benchmark_only_accepts_full_bf16():
    mod.validate_advanced(warm_opts())
    for override in ({"dit": "int8"}, {"dit": "auto"}, {"operation": "generate"},
                     {"steps": 8}, {"seed": 7}, {"spark": True}, {"warm_benchmark": 1}):
        with pytest.raises(ValueError):
            mod.validate_advanced(warm_opts(**override))


def test_warm_server_and_http_request_preserve_baseline():
    options = warm_opts()
    _, files = mod.advanced_assets(options)
    paths = {k: Path("/models") / item[2] for k, item in files.items()}
    paths["encoder"] = Path("/models/encoder")
    ref = Path("/run/ref.png")
    command, body = mod.singularity_warm_request(options, paths, ref, Path("/run/server"))
    assert command[:2] == ["tela", "serve"]
    assert "--allow-local-paths" in command
    assert value(command, "--listen") == "127.0.0.1:8765"
    assert value(command, "--preload-codecs") == "on"
    assert value(command, "--max-queue") == "2"
    assert value(command, "--checkpoint") == str(paths["checkpoint"])
    assert value(command, "--video-vae-decode") == str(paths["video_vae"])
    for flag, expected in (("--steps", "50"), ("--shift", "12/3"), ("--cfg", "1.0"),
                           ("--sampler", "euler"), ("--lora", "none"), ("--spark", "off"),
                           ("--step-cache", "off"), ("--spectral", "off"), ("--ref-cache", "off"),
                           ("--ref-tokens", "full")):
        assert value(command, flag) == expected
    for fmt in ("dit=bf16", "text=bf16", "attn-dense=f16", "vae-video-enc=fp16", "vae-video-dec=fp16"):
        assert fmt in command
    for flag in ("--seed", "--prompt", "--ref", "--frames", "--size", "--audio", "-o", "--knots"):
        assert flag not in command
    assert body == {"prompt": options["prompt"], "refs": [str(ref) + ":match"], "size": "864x480",
                    "frames": 124, "seed": 42, "audio": "generate", "preview": False,
                    "steps": 50, "cfg": 1.0, "sampler": "euler", "shift": "12/3"}


def test_warm_http_normalizes_prompt_like_cli_file():
    opts = warm_opts(prompt="\ufefffirst\r\nsecond\rthird\t \r\n")
    _, files = mod.advanced_assets(opts)
    paths = {k: Path("/models") / item[2] for k, item in files.items()}
    paths["encoder"] = Path("/models/encoder")
    _, body = mod.singularity_warm_request(opts, paths, Path("/run/ref.png"), Path("/run/server"))
    assert body["prompt"] == "first\nsecond\nthird"
    with pytest.raises(ValueError, match="NUL"):
        mod.normalize_tela_prompt_file_text("invalid\0prompt")


def test_warm_preflight_checks_expected_variant_and_file_mtime(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "SINGULARITY_ROOT", tmp_path / "model")
    bf16 = tmp_path / "bf16"
    bf16.mkdir()
    file = bf16 / mod.SINGULARITY_BF16_FILE
    file.write_bytes(b"synthetic fixture")
    monkeypatch.setattr(mod, "SINGULARITY_BF16_BYTES", file.stat().st_size)
    receipt = {**mod.singularity_checkpoint_receipt("bf16"), "mtime_ns": file.stat().st_mtime_ns}
    assert mod.checked_warm_checkpoint(receipt) == file
    with pytest.raises(ValueError, match="CPU preflight"):
        mod.checked_warm_checkpoint(None)
    with pytest.raises(ValueError, match="changed"):
        mod.checked_warm_checkpoint(dict(receipt, mtime_ns=receipt["mtime_ns"] - 1))


def test_warm_two_jobs_one_process_and_receipts(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import json
    calls, commits, stopped = [], [], []
    fake_proc = SimpleNamespace(poll=lambda: None if not stopped else 0,
                                terminate=lambda: stopped.append("terminated"),
                                wait=lambda timeout: 0, kill=lambda: stopped.append("killed"))
    monkeypatch.setattr(mod.subprocess, "Popen", lambda *a, **kw: fake_proc)
    monkeypatch.setattr(mod.subprocess, "check_output", lambda *a, **kw: "1234")
    monkeypatch.setattr(mod, "resource_snapshot", lambda: {"host_current_bytes": 42})
    body_bytes = bytes.fromhex("000000186674797069736f6d") + b"test fixture"
    monkeypatch.setattr(mod, "singularity_video_metrics", lambda path: {
        "width": 864, "height": 480, "actual_frames": 124, "audio_sample_rate": "32000", "audio_channels": 2,
    })
    monkeypatch.setattr(mod, "VOLUME", SimpleNamespace(commit=lambda: commits.append(True)))
    def fake_request(path, data=None, timeout=1800, binary=False, method=None):
        if path == "/readyz":
            return {"ready": True}
        if path == "/health":
            return {"ready": True, "residency": {"preload_requested": True}, "renders": len(calls)}
        if path == "/v1/videos" and data:
            calls.append(dict(data))
            return {"id": "video_" + str(len(calls))}
        if path.endswith("/content"):
            return body_bytes
        if method == "DELETE":
            return b"{}"
        return {"status": "completed", "model": mod.SINGULARITY_BF16_FILE, "elapsed_s": 10,
                "tela": {"wall_ms": 10000, "dit_ms": 9000}}
    monkeypatch.setattr(mod, "request", fake_request)
    options = warm_opts()
    _, files = mod.advanced_assets(options)
    paths = {k: Path("/models") / item[2] for k, item in files.items()}
    paths["encoder"] = Path("/models/encoder")
    run_id = "a"*32
    result = mod.run_singularity_warm(options, paths, Path("/run/ref.png"), {"sha256": "0"*64}, run_id,
                                      "run/"+run_id, tmp_path, mod.time.perf_counter(), 0.01)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert result["warm_benchmark"] and result["startup_health"]["residency"]["preload_requested"]
    assert result["memory_request_mib"] == 49152 and result["memory_cap_explicit"] is None
    assert result["records"][0]["native_stage_ms"]["dit_ms"] == 9000
    assert result["records"][1]["native_model"] == mod.SINGULARITY_BF16_FILE
    assert (tmp_path / "result-1.mp4").read_bytes() == (tmp_path / "result-2.mp4").read_bytes() == body_bytes
    assert len(commits) == 1 and stopped == ["terminated"]
    assert json.loads((tmp_path / "receipt.json").read_text())["records"] == result["records"]


def test_ordinary_tela_assets_require_the_requested_revision(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "MODELS", tmp_path / "models")
    monkeypatch.setattr(mod, "CACHE", tmp_path / "hf")
    item = ("org/model", "b" * 40, "vae/test.safetensors", "", "model", "")
    flat = mod.MODELS / item[2]
    stale = mod.CACHE / "hub/models--org--model/snapshots" / ("a" * 40) / item[2]
    for path in (flat, stale):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"old")
    with pytest.raises(FileNotFoundError, match=item[1]):
        mod.asset_path(item)
    receipt = mod.MODELS / ".cache/huggingface/download" / (item[2] + ".metadata")
    receipt.parent.mkdir(parents=True)
    receipt.write_text(f"{item[1]}\nhash\n{flat.stat().st_mtime - 5}\n")
    with pytest.raises(FileNotFoundError):
        mod.asset_path(item)
    receipt.write_text(f"{item[1]}\nhash\n{flat.stat().st_mtime}\n")
    assert mod.asset_path(item) == flat
    exact = mod.CACHE / "hub/models--org--model/snapshots" / item[1] / item[2]
    exact.parent.mkdir(parents=True)
    exact.write_bytes(b"current")
    assert mod.asset_path(item) == exact


@pytest.mark.parametrize("kind", ["video", "image"])
def test_empty_volume_prepares_original_encoder_on_cpu(tmp_path, monkeypatch, kind):
    import huggingface_hub
    monkeypatch.setattr(mod, "MODELS", tmp_path / "models")
    monkeypatch.setattr(mod, "CACHE", tmp_path / "hf")
    monkeypatch.setattr(mod, "SHARED_PIKA_ENCODER", tmp_path / "pika")
    monkeypatch.setattr(mod, "SHARED_HF_ROOT", tmp_path / "shared")
    monkeypatch.setattr(mod, "H3_ENCODER_DERIVED", tmp_path / "derived")
    validated = []
    def validate(path, *, verify_payload=False):
        validated.append(verify_payload)
        return path
    monkeypatch.setattr(mod, "validate_h3_encoder_file", validate)
    calls = []
    def fetch(repo, *, filename, revision, repo_type, cache_dir):
        calls.append((repo, revision, filename))
        path = Path(cache_dir) / ("models--" + repo.replace("/", "--")) / "snapshots" / revision / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"weight fixture")
        return str(path)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    prepared = mod.basic_assets(kind, download=True)
    assert (mod.BASE, mod.BASE_REV, "text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors") in calls
    assert mod.basic_assets(kind) == prepared
    assert len(calls) == len(mod.assets(kind)[1]) + 1
    assert validated == [True, False]


def test_ordinary_encoder_never_uses_complete_64_layer_fallback(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(mod, "MODELS", tmp_path / "models")
    monkeypatch.setattr(mod, "CACHE", tmp_path / "hf")
    monkeypatch.setattr(mod, "SHARED_HF_ROOT", tmp_path / "shared")
    monkeypatch.setattr(mod, "H3_ENCODER_DERIVED", tmp_path / "derived")
    monkeypatch.setattr(mod, "SHARED_PIKA_ENCODER", tmp_path)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"model.language_model.layers.63.input_layernorm.weight": "shard.safetensors"}}))
    with pytest.raises(FileNotFoundError, match="50-layer"):
        mod.advanced_encoder({"plato": "off"})
    (tmp_path / "shard.safetensors").write_bytes(b"shard")
    assert mod.complete_sharded_encoder(tmp_path)
    with pytest.raises(FileNotFoundError, match="50-layer"):
        mod.advanced_encoder({"plato": "off"})


def test_exact_original_encoder_header_and_cpu_payload_are_required(tmp_path, monkeypatch):
    import hashlib
    raw = b'{"__metadata__":{"minimax_h3_te":"test"}}'.ljust(103408, b" ")
    payload = len(raw).to_bytes(8, "little") + raw + b"weights"
    path = tmp_path / "encoder.safetensors"
    path.write_bytes(payload)
    monkeypatch.setattr(mod, "H3_ENCODER_BYTES", len(payload))
    monkeypatch.setattr(mod, "H3_ENCODER_HEADER_SHA", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(mod, "H3_ENCODER_SHA", hashlib.sha256(payload).hexdigest())
    assert mod.validate_h3_encoder_file(path, verify_payload=True) == path
    path.write_bytes(payload[:-1] + b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        mod.validate_h3_encoder_file(path, verify_payload=True)
    path.write_bytes(payload[:9] + b"x" + payload[10:])
    with pytest.raises(ValueError, match="pre-norm 50-layer"):
        mod.validate_h3_encoder_file(path)
    path.write_bytes(b"64 layers")
    with pytest.raises(ValueError, match="byte count"):
        mod.validate_h3_encoder_file(path)


def test_shared_immutable_original_prioritized_over_derived_view(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "MODELS", tmp_path / "models")
    monkeypatch.setattr(mod, "CACHE", tmp_path / "hf")
    monkeypatch.setattr(mod, "SHARED_HF_ROOT", tmp_path / "shared")
    monkeypatch.setattr(mod, "H3_ENCODER_DERIVED", tmp_path / "derived")
    exact = mod.SHARED_HF_ROOT / "full/cache" / mod.BASE / mod.BASE_REV / "model" / mod.H3_ENCODER_FILE
    exact.parent.mkdir(parents=True)
    exact.write_bytes(b"fixture")
    mod.H3_ENCODER_DERIVED.mkdir()
    (mod.H3_ENCODER_DERIVED / "manifest.json").write_text("{}")
    monkeypatch.setattr(mod, "validate_h3_encoder_file", lambda path, **_:path)
    assert mod.advanced_encoder({"plato":"off"}) == exact


def _encoder_view_fixture(tmp_path, monkeypatch, *, extra=False):
    import json
    source, dest, view = tmp_path/"source", tmp_path/"derived", tmp_path/"view"
    source.mkdir();dest.mkdir()
    monkeypatch.setattr(mod,"SHARED_PIKA_ENCODER",source)
    monkeypatch.setattr(mod,"H3_ENCODER_DERIVED",dest)
    monkeypatch.setattr(mod,"H3_ENCODER_VIEW",view)
    source_names=[f"model-{i:05d}-of-00014.safetensors" for i in (*range(1,12),14)]
    pure_names=source_names[:10]
    derived_names=sorted(mod.H3_ENCODER_MIXED_SHARDS)
    actual_names=pure_names+derived_names
    names=[f"model.language_model.layers.{i}.input_layernorm.weight" for i in range(50)]
    names += [f"fixture.tensor.{i}" for i in range(852)]
    mapping={k:actual_names[i % 12] for i,k in enumerate(names)}
    source_mapping={k: (source_names[10+derived_names.index(v)] if v in derived_names else v) for k,v in mapping.items()}
    def write_shard(path, keys):
        header={k:{"dtype":"BF16","shape":[1],"data_offsets":[i*2,i*2+2]} for i,k in enumerate(keys)}
        b=json.dumps(header).encode()
        path.write_bytes(len(b).to_bytes(8,"little")+b+b"\0"*(2*len(keys)))
    for name in source_names:
        keys=[k for k,v in source_mapping.items() if v==name]
        # Original mixed files contain extra layers; they must be physically sliced.
        if name not in pure_names:
            keys.append("model.language_model.layers.50.input_layernorm.weight")
        if extra and name==pure_names[0]:
            keys.append("model.language_model.layers.63.input_layernorm.weight")
        write_shard(source/name,keys)
    for name in derived_names:
        write_shard(dest/name,[k for k,v in mapping.items() if v==name])
    (source/"model.safetensors.index.json").write_text(json.dumps({"weight_map":source_mapping}))
    monkeypatch.setattr(mod,"H3_ENCODER_SOURCE_INDEX_SHA",mod.file_sha(source/"model.safetensors.index.json"))
    (dest/"config.json").write_text(json.dumps({"text_config":{"num_hidden_layers":50}}))
    (dest/"model.safetensors.index.json").write_text(json.dumps({"weight_map":mapping}))
    def ident(path):
        stat=path.stat();return {"bytes":stat.st_size,"mtime_ns":stat.st_mtime_ns}
    receipt={"status":"verified","canonical_file_sha256":mod.H3_ENCODER_SHA,"canonical_file_bytes":mod.H3_ENCODER_BYTES,
        "layer_count":50,"tensor_count":902,"base_revision":mod.H3_ENCODER_BASE_REV,"comfy_revision":mod.BASE_REV,
        "source_index_sha256":mod.H3_ENCODER_SOURCE_INDEX_SHA,"source_files":{n:ident(source/n) for n in source_names},
        "derived_files":{n:{**ident(dest/n),"sha256":mod.file_sha(dest/n)} for n in derived_names},
        "config_sha256":mod.file_sha(dest/"config.json"),"index_sha256":mod.file_sha(dest/"model.safetensors.index.json")}
    (dest/"manifest.json").write_text(json.dumps(receipt))
    return view


def test_derived_view_rejects_unindexed_physical_layer(tmp_path, monkeypatch):
    _encoder_view_fixture(tmp_path,monkeypatch,extra=True)
    with pytest.raises(ValueError,match="exactly the official 50-layer"):
        mod.encoder50_view()


def test_verified_derived_view_reuses_only_physical_50_layer_shards(tmp_path, monkeypatch):
    view=_encoder_view_fixture(tmp_path,monkeypatch)
    try:
        probe=tmp_path/"symlink-probe";probe.symlink_to(mod.H3_ENCODER_DERIVED/"config.json");probe.unlink()
    except OSError:
        pytest.skip("Local test environment cannot create file symlinks")
    assert mod.encoder50_view(verify_payload=True)==view
    assert mod.encoder50_view()==view
    assert len(list(view.iterdir()))==14
    assert all(p.is_symlink() for p in view.iterdir())
    (view/"unexpected").write_bytes(b"x")
    with pytest.raises(ValueError,match="extra files"):
        mod.encoder50_view()


@pytest.mark.parametrize(("stream", "key", "value"), [
    (0, "width", 128), (0, "height", 96), (0, "nb_frames", "2"), (0, "nb_frames", "N/A"),
    (0, "avg_frame_rate", "10/1"), (0, "avg_frame_rate", "0/0"),
    (1, "sample_rate", "8000"), (1, "channels", 1),
])
def test_singularity_benchmark_rejects_wrong_stream_contract(monkeypatch, stream, key, value):
    from types import SimpleNamespace
    import json
    streams = [{"codec_type": "video", "width": 864, "height": 480, "nb_frames": "124", "avg_frame_rate": "48/2"},
               {"codec_type": "audio", "sample_rate": "32000", "channels": 2}]
    streams[stream][key] = value
    response = {"streams": streams, "format": {"duration": "5.167"}}
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=json.dumps(response)))
    with pytest.raises(RuntimeError, match="Unexpected Singularity benchmark media"):
        mod.singularity_video_metrics("out.mp4")


@pytest.mark.parametrize("text", ["\ufeff\n\t", "hi\x00"])
def test_invalid_prompt_is_rejected_in_local_spec(text):
    with pytest.raises(ValueError):
        mod.validate_advanced(singularity_opts(prompt=text))


def test_invalid_basic_benchmark_count_never_prepares(monkeypatch):
    from unittest.mock import Mock
    prepare = Mock()
    monkeypatch.setitem(mod.main.info.raw_f.__globals__, "prepare", prepare)
    with pytest.raises(ValueError, match="count"):
        mod.main("hello", benchmark=True, count=0)
    prepare.remote.assert_not_called()



@pytest.mark.parametrize("kind", ["image", "video"])
def test_basic_http_gateway_preserves_native_engine_and_stops(monkeypatch, kind):
    import threading
    from types import SimpleNamespace
    from runtime.serving import inference_gateway

    stopped = threading.Event()
    captured = []
    events = []

    class FakeServer:
        def serve_forever(self):
            stopped.wait(5)

        def shutdown(self):
            events.append("shutdown")
            stopped.set()

        def server_close(self):
            events.append("close")

    def make(spec):
        captured.append(spec)
        return FakeServer()

    monkeypatch.setattr(inference_gateway, "make_server", make)
    owner = SimpleNamespace(kind=kind)
    raw = mod.H3._get_user_cls()
    raw.serve._get_raw_f()(owner)
    try:
        assert captured == [{"kind": kind, "port": 8765, "proxy_port": 8766, "tela": True}]
        assert owner.http_thread.is_alive()
        assert owner.http_thread.daemon
    finally:
        raw.stop._get_raw_f()(owner)
    assert events == ["shutdown", "close"]
    assert not owner.http_thread.is_alive()


def test_basic_http_gateway_requires_modal_proxy_auth():
    import ast

    tree = ast.parse((ROOT / "models/video-002-minimax-h3-tela/app.py").read_text(encoding="utf-8"))
    h3 = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "H3")
    serve = next(node for node in h3.body if isinstance(node, ast.FunctionDef) and node.name == "serve")
    decorator = serve.decorator_list[0]
    assert ast.unparse(decorator.func) == "modal.web_server"
    assert decorator.args[0].value == 8766
    options = {kw.arg: ast.literal_eval(kw.value) for kw in decorator.keywords}
    assert options["requires_proxy_auth"] is True
    assert options["label"] == "010-minimax-h3-tela-serve"
