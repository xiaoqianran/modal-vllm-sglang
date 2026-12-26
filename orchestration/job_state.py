"""Validate a plan snapshot and commit job transitions under the scene lock."""
from orchestration import model_capabilities, state
from runtime.tasks.task_identity import intent_digest
from runtime.utils.files import read_json
from runtime.telemetry.schema import utc_now


def snapshot(directory):
    with state.lock(directory, timeout=10):
        plan = read_json(directory / "plan.json")
        current = read_json(directory / "state.json")
        from runtime.config.storage import runtime_volume_name, VOLUME_SUB_PATH
        if (plan.get("transport") != "sdk" or plan.get("volume") != runtime_volume_name()
                or plan.get("volume_sub_path") != VOLUME_SUB_PATH
                or plan.get("adapter_version") != model_capabilities.VERSION
                or intent_digest({k: v for k, v in plan.items() if k != "hash"}) != plan["hash"]
                or current["plan_hash"] != plan["hash"]):
            raise ValueError("SDK plan/storage changed; refusing execution")
        from orchestration.protocol import bindings
        if current["endpoints"] != {k: v["endpoint"] for k, v in bindings(plan).items()}:
            raise ValueError("SDK deployment binding changed")
        return plan, current


def update(directory, key, *, checkpoint=None, **changes):
    with state.lock(directory, timeout=10):
        current = read_json(directory / "state.json")
        record = current["jobs"][key]
        if changes.get("status") in {"completed", "failed"} and "finished_at" not in record:
            changes.setdefault("finished_at", utc_now())
        changed = any(field not in record or record[field] != value for field, value in changes.items())
        if changed:
            record.update(changes)
            state.save(directory / "state.json", current)
    if changed:
        state.record_event(directory, key, changes)
    if checkpoint is not None:
        checkpoint(directory)
