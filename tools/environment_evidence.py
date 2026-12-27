"""Summarize environment benchmark receipts locally; never estimates missing timings or cost."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

SCALARS = ("first_deploy_s", "repeat_deploy_s", "container_startup_s", "weights_s",
           "jit_s", "first_infer_s", "billed_gpu_s")
WARM = "warm_infer_s"


def _text(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing {key}")
    return value


def _seconds(value, key):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{key} must be finite nonnegative seconds or null")
    return value


def summarize(receipts):
    """Median across containers; warm latency first takes the median within each container."""
    identity, seen, groups, excluded = None, set(), {}, []
    for row in receipts:
        if not isinstance(row, dict):
            raise ValueError("Expected one receipt object per file")
        arm, status = _text(row, "arm"), _text(row, "status")
        if arm not in ("A", "B", "C", "D"):
            raise ValueError(f"Unknown arm: {arm}")
        brief = {"arm": arm, "status": status, "app_id": row.get("app_id")}
        if status != "passed":
            excluded.append({**brief, "reason": "not passed"})
            continue
        current = tuple(_text(row, k) for k in ("experiment", "workload_id", "cache_fingerprint"))
        if identity is not None and current != identity:
            raise ValueError("Mismatched experiment, workload identity, or model-cache fingerprint")
        identity = current
        recipe, app, container = (_text(row, k) for k in ("recipe_id", "app_id", "container_id"))
        if (app, container) in seen:
            raise ValueError("Duplicate app/container receipt")
        seen.add((app, container))
        state = "baseline"
        if arm == "D":
            state = row.get("snapshot_state")
            if state != "restored":
                excluded.append({**brief, "reason": "snapshot restore not confirmed"})
                continue
        if arm == "C":
            state = row.get("compile_cache_state")
            if state not in ("empty", "primed"):
                excluded.append({**brief, "reason": "compile cache state unknown"})
                continue
        metrics = row.get("metrics")
        if not isinstance(metrics, dict):
            raise ValueError("Missing metrics object")
        values = {k: _seconds(metrics[k], k) for k in SCALARS if metrics.get(k) is not None}
        sources = row.get("metric_sources") or {}
        if not isinstance(sources, dict):
            raise ValueError("Invalid metric_sources")
        if "billed_gpu_s" in values and (
            sources.get("billed_gpu_s") not in
            ("modal_billing_export", "modal_usage_dashboard") or not _text(row, "billing_evidence")
        ):
            raise ValueError("Billed GPU seconds require an attributable Modal usage record")
        warm = metrics.get(WARM)
        if warm is not None and not isinstance(warm, list):
            raise ValueError("warm_infer_s must be a list of elapsed seconds or null")
        if warm:
            values[WARM] = median(_seconds(x, WARM) for x in warm)
        scope = row.get("measurement_scope", "unspecified")
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("Invalid measurement_scope")
        key = (arm, recipe, state, scope)
        group = groups.setdefault(key, {"metrics": {k: [] for k in (*SCALARS, WARM)}, "runs": []})
        group["runs"].append({"app_id": app, "container_id": container,
                              "warm_samples": len(warm or []),
                              "billing_evidence": row.get("billing_evidence") if "billed_gpu_s" in values else None})
        for k, v in values.items():
            group["metrics"][k].append(v)
    return {"schema_version": 1, "experiment": identity[0] if identity else None,
            "workload_id": identity[1] if identity else None,
            "cache_fingerprint": identity[2] if identity else None,
            "groups": [{"arm": arm, "recipe_id": recipe, "state": state, "measurement_scope": scope,
                        "runs": data["runs"],
                        "metrics": {k: {"median_s": median(v) if v else None, "n": len(v)}
                                    for k, v in data["metrics"].items()}}
                       for (arm, recipe, state, scope), data in sorted(groups.items())], "excluded": excluded}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", nargs="+", type=Path, help="Per-run report.json files")
    args = parser.parse_args(argv)
    try:
        report = summarize(json.loads(p.read_text(encoding="utf-8-sig")) for p in args.receipts)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Invalid benchmark evidence: {exc}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
