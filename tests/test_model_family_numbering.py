"""Model family numbers are source organization, never remote deployment identity."""
import json
from pathlib import Path

import pytest

from runtime.config.catalog import catalog
from runtime.config.model_directories import MOVED_DIRECTORIES, RETIRED_NUMBERS, resolve_model_file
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
    assert catalog("005")["directory"] == "005-minimax-h3-image-sglang"
    assert catalog("024")["directory"] == "024-qwen-image-21"
    assert catalog("025")["directory"] == "025-flux-3-image-klein"
    assert catalog("025", profile="vllm")["directory"] == "025-flux-3-image-klein-vllm"
    assert catalog("025", profile="sglang-resident")["directory"] == "025-flux-3-image-klein-resident"
    for selector in ("018", "021", "010", "011"):
        with pytest.raises(ValueError):
            catalog(selector)
    assert all(p.name.partition("-")[0] not in RETIRED_NUMBERS
               for p in (ROOT / "models").iterdir() if p.is_dir())


def _write(root, directory, service, model, profile=None):
    path = root / "models" / directory / "model.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = dict(service=service, kind="image", model=model, command=["sglang"])
    if profile:
        spec["deployment_profile"] = profile
    path.write_text(json.dumps(spec), encoding="utf-8")


def test_numeric_group_must_be_same_family_and_unique_profile(tmp_path):
    _write(tmp_path, "025-one", "one", "org/model", "sglang-a")
    _write(tmp_path, "025-two", "two", "org/different", "sglang-b")
    with pytest.raises(ValueError, match="Ambiguous model family"):
        catalog("025", root=tmp_path, profile="sglang-a")
    _write(tmp_path, "025-two", "two", "org/model", "sglang-a")
    with pytest.raises(ValueError, match="Duplicate deployment profile"):
        catalog("025-one", root=tmp_path)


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
    _write(tmp_path, "025-existing", "first", "org/model", "sglang-primary")
    from tools import new_model
    monkeypatch.setattr(new_model, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="existing model family number 025"):
        new_model.scaffold("035-new", "new", "vllm", "image", "org/model", "main")
    with pytest.raises(ValueError, match="another model family"):
        new_model.scaffold("025-new", "new", "vllm", "image", "org/other", "main")
    assert not (tmp_path / "models" / "035-new").exists()
