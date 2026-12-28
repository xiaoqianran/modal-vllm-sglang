"""Build an offline ACE backend comparison plan; never allocate or deploy GPU resources."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.config.model_spec import parameters, validate
from runtime.tasks.task_identity import intent_digest, safe_id
from runtime.utils.files import read_json

MODEL_DIR = ROOT / "models/audio-001-ace-music-v1-flash"
FIXTURE = ROOT / "tests/fixtures/ace-music-backend-eval-v1.json"


def build_plan(backend, fixture=None):
    if backend not in {"nanovllm", "vllm"}:
        raise ValueError("Unsupported ACE evaluation backend")
    spec_path = MODEL_DIR / f"model.{backend}-eval.json"
    spec = validate(read_json(spec_path))
    fixture = read_json(FIXTURE) if fixture is None else fixture
    if (fixture["model"] != "ACE-Music-V1-Flash" or fixture["gpu"] != spec["gpu"]
            or fixture["precision"] != "BF16" or fixture["duration"] != 30
            or fixture["seeds"] != [42, 123] or len(fixture["items"]) != 6):
        raise ValueError("Expected the fixed six-sample BF16 L40S fixture")
    ids, pairs = set(), set()
    for item in fixture["items"]:
        item_id = safe_id(item["id"])
        prompt, seed = item["prompt"], item["seed"]
        if (not isinstance(prompt, str) or not prompt.strip()
                or type(seed) is not int or seed not in fixture["seeds"]
                or item_id in ids or (prompt, seed) in pairs):
            raise ValueError("Invalid or duplicate benchmark sample")
        params = parameters(spec, item["params"])
        if params["duration"] != fixture["duration"] or params["lyrics"] or params["abc"]:
            raise ValueError("Fixture requires matching instrumental requests")
        ids.add(item_id)
        pairs.add((prompt, seed))
    if len({prompt for prompt, _ in pairs}) != 3:
        raise ValueError("Expected three prompts with two seeds each")
    return {
        "mode": "offline-plan",
        "backend": backend,
        "config": spec_path.relative_to(ROOT).as_posix(),
        "entrypoint": f"models/audio-001-ace-music-v1-flash/app_{backend}_eval.py",
        "app_name": spec["app_name"],
        "spec_digest": intent_digest(spec),
        "fixture_digest": intent_digest(fixture),
        "sample_count": len(ids),
        "fixture": fixture,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["nanovllm", "vllm"], required=True)
    args = parser.parse_args()
    print(json.dumps(build_plan(args.backend), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
