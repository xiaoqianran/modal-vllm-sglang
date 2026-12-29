"""Model family numbers are source organization, never remote deployment identity."""
import json
from pathlib import Path

import pytest

from runtime.config.catalog import catalog
from runtime.config.model_directories import MOVED_DIRECTORIES, RETIRED_NUMBERS, LEGACY_GROUPS, canonical_selector, family_number, import_model_module, resolve_model_file
from runtime.config.model_spec import ROOT, discover, validate
from runtime.tasks.task_identity import intent_digest
from runtime.utils.files import read_json


# Digests captured from the original deployed-spec manifests at 1f4159b.
ORIGINAL_HASHES = {
    "006-minimax-h3-image-vllm": "3b444c8205694a5757263bcd19e7d12887844c66b1087edb609d0f018dc36617",
    "032-qwen-image-21-vllm": "26dbff60049a2bc5fda167865d3bc20344c309278dd29b2cc1a940c75368d1fc",
    "033-flux-3-image-klein-vllm": "66b701e88b91fbdafd689f64ff9ce05810c9d9f139a1dff83f988eb6319e3dcc",
    "034-flux-3-image-klein-resident": "f72a3353d36f78dd0f16dcdd9719630888d508a5fd4a915007d9fab57e72773a",
}


@pytest.mark.parametrize("old,digest", list(ORIGINAL_HASHES.items()))
def test_historical_selector_uses_new_source_and_old_deployment_hash(old, digest):
    new = MOVED_DIRECTORIES[old]
    row = catalog(old)
    assert row == catalog(old.partition("-")[0]) == catalog(new) == catalog(row["service"])
    assert row["directory"] == new
    assert row["app_name"] == old
    spec = validate(read_json(ROOT / "models" / new / "model.json"))
    assert intent_digest(spec) == digest
    assert spec["service_directory"] == old
    assert (ROOT / "models" / new / "app.py").is_file()


@pytest.mark.parametrize("old,new", list(MOVED_DIRECTORIES.items()))
def test_no_retired_directory_and_local_legacy_manifest_path(old, new):
    assert not (ROOT / "models" / old).exists()
    target = ROOT / "models" / new
    assert target.is_dir()
    for manifest in target.glob("model*.json"):
        assert resolve_model_file(ROOT / "models" / old / manifest.name, ROOT) == manifest
    external = ROOT / "other" / "models" / old / "model.json"
    assert resolve_model_file(external, ROOT) == external


def test_numeric_defaults_and_independent_candidate_boundaries():
    assert catalog("005")["directory"] == "image-002-minimax-h3-image-sglang"
    assert catalog("024")["directory"] == "image-005-qwen-image-21"
    assert catalog("025")["directory"] == "image-006-flux-3-image-klein"
    assert catalog("025", profile="vllm")["directory"] == "image-006-flux-3-image-klein-vllm"
    assert catalog("025", profile="sglang-resident")["directory"] == "image-006-flux-3-image-klein-resident"
    for selector in ("018", "021", "010", "011"):
        with pytest.raises(ValueError):
            catalog(selector)
    # The fixed legacy mapping covers historical families, never future IDs.
    assert set(LEGACY_GROUPS.values()) <= {family_number(p.name)
               for p in (ROOT / "models").iterdir() if p.is_dir() and p.name != "__pycache__"}


def _write(root, directory, service, model, profile=None):
    path = root / "models" / directory / "model.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = dict(service=service, kind="image", model=model, command=["sglang"])
    if profile:
        spec["deployment_profile"] = profile
    path.write_text(json.dumps(spec), encoding="utf-8")


def test_numeric_group_must_be_same_family_and_unique_profile(tmp_path):
    _write(tmp_path, "image-006-one", "one", "org/model", "sglang-a")
    _write(tmp_path, "image-006-two", "two", "org/different", "sglang-b")
    with pytest.raises(ValueError, match="Ambiguous model family"):
        catalog("025", root=tmp_path, profile="sglang-a")
    _write(tmp_path, "image-006-two", "two", "org/model", "sglang-a")
    with pytest.raises(ValueError, match="Duplicate deployment profile"):
        catalog("image-006-one", root=tmp_path)


def test_retired_number_cannot_be_reused_by_catalog_discovery_or_scaffold(tmp_path, monkeypatch):
    _write(tmp_path, "006-unrelated", "one", "org/model")
    with pytest.raises(ValueError, match="Retired"):
        catalog("006", root=tmp_path)
    with pytest.raises(ValueError, match="Retired"):
        discover(tmp_path)
    from tools import new_model
    monkeypatch.setattr(new_model, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="Retired"):
        new_model.scaffold("032-new", "new", "sglang", "image", "org/model", "main")
    assert not (tmp_path / "models" / "032-new").exists()


def test_scaffold_requires_same_family_number(tmp_path, monkeypatch):
    _write(tmp_path, "image-006-existing", "first", "org/model", "sglang-primary")
    from tools import new_model
    monkeypatch.setattr(new_model, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="existing model family number image-006"):
        new_model.scaffold("image-007-new", "new", "vllm", "image", "org/model", "main")
    with pytest.raises(ValueError, match="another model family"):
        new_model.scaffold("image-006-new", "new", "vllm", "image", "org/other", "main")
    assert not (tmp_path / "models" / "image-007-new").exists()


def test_categories_have_contiguous_family_numbers_and_keep_previous_full_selectors():
    from collections import defaultdict
    groups = defaultdict(set)
    legacy = {new: old for old, new in LEGACY_GROUPS.items()}
    for folder in (ROOT / "models").iterdir():
        if not folder.is_dir() or folder.name == "__pycache__":
            continue
        code = family_number(folder.name)
        category, _, number = code.rpartition("-")
        groups[category].add(int(number))
        if code in legacy:
            previous = legacy[code] + folder.name[len(code):]
            assert canonical_selector(previous) == folder.name
            for manifest in folder.glob("*.json"):
                assert resolve_model_file(ROOT / "models" / previous / manifest.name, ROOT) == manifest
    assert set(groups) == {"image", "video", "video-enhance", "audio", "music", "language", "world", "3d"}
    for numbers in groups.values():
        assert numbers == set(range(1, len(numbers) + 1))
    for previous, current in LEGACY_GROUPS.items():
        try:
            row = catalog(current)
        except ValueError:
            # Standalone candidates have no registered production route.
            with pytest.raises(ValueError):
                catalog(previous)
        else:
            assert catalog(previous) == row
    assert catalog("image-006", profile="vllm") == catalog("033")
    assert catalog("image-001") == catalog("001")
    assert catalog("language-001") == catalog("007")
    with pytest.raises(ValueError):
        catalog("002", profile="vllm")  # legacy Pika, not image-002


def test_historical_plugin_path_is_importable_and_in_deployment_dependencies():
    from orchestration.deployment_state import dependency_files
    for row in catalog():
        path = ROOT / "models" / row["directory"] / row["manifest"]
        spec = read_json(path)
        for key in ("validator_module", "client_module", "cache_implementation"):
            if spec.get(key):
                module = import_model_module(spec[key])
                assert Path(module.__file__).is_file()
                if key != "cache_implementation":
                    assert Path(module.__file__) in dependency_files(ROOT, [spec[key]])


def test_scaffold_rejects_wrong_category_and_family_gap(tmp_path, monkeypatch):
    from tools import new_model
    monkeypatch.setattr(new_model, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="Directory category"):
        new_model.scaffold("video-enhance-001-new", "new", "vllm", "video", "org/model", "main")
    with pytest.raises(ValueError, match="next model family number image-001"):
        new_model.scaffold("image-004-new", "new", "vllm", "image", "org/model", "main")


def test_direct_download_script_accepts_old_manifest_without_cloud():
    import subprocess
    import sys
    result = subprocess.check_output([sys.executable, "tools/download_models.py",
                                      "models/002-pika-h3-flex/model.json"],
                                     cwd=ROOT, text=True)
    assert result.startswith("PLAN ")
    plan = json.loads(result[5:])
    assert plan["service"] == "pika"
    assert plan["execute"] is False
    assert plan["base"] == "/data/models/002-pika-h3-flex/downloads"


def test_music_category_split_preserves_legacy_full_paths_and_global_ids():
    from runtime.config.model_directories import CATEGORY_MOVES, require_current_directory
    for previous, current in CATEGORY_MOVES.items():
        with pytest.raises(ValueError, match="Retired model directory"):
            require_current_directory(previous)
        assert catalog(previous) == catalog(current)
        assert resolve_model_file(ROOT / "models" / previous / catalog(current)["manifest"], ROOT) == (
            ROOT / "models" / current / catalog(current)["manifest"])
    for short, historical, service in [
        ("music-001", "009", "ace-music"),
        ("audio-001", "020", "qwen-audio-jev"),
        ("audio-002", "026", "hunyuan-foley"),
        ("audio-003", "027", "neutts-mini"),
    ]:
        assert catalog(short) == catalog(historical)
        assert catalog(short)["service"] == service
    with pytest.raises(ValueError):
        catalog("audio-004")
