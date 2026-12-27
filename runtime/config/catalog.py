"""Read-only inventory. Never import model code or print arbitrary environment data."""
from pathlib import Path

from runtime.config.model_spec import ROOT, active_deployment
from runtime.engines.profiles import engine_name
from runtime.utils.files import read_json

_FIELDS = ("service", "kind", "operation", "model", "revision", "app_name",
           "gpu", "region", "min_containers", "max_containers", "scaledown_window",
           "memory_snapshot", "model_storage", "deployment_profile")


def catalog(selector=None, *, root=ROOT, profile=None):
    rows = []
    for path in sorted((Path(root) / "models").glob("*/*.json")):
        if path.name not in {"model.json", "decision.json"}:
            continue
        spec = read_json(path)
        row = {"directory": path.parent.name, "manifest": path.name,
               "archived": not active_deployment(spec), "engine": engine_name(spec)}
        keys = _FIELDS if selector is not None else ("service", "kind", "deployment_profile")
        row.update({k: spec[k] for k in keys if k in spec})
        rows.append(row)
    if selector is None:
        return rows
    matches = [r for r in rows if selector in (
        r["directory"].partition("-")[0], r["directory"], r["service"])]
    if len(matches) != 1:
        raise ValueError(f"Expected one model for {selector!r}, found {len(matches)}")
    chosen = matches[0]
    # Profiles reference complete, existing deployments. Never combine an
    # engine's image or cache with another deployment's weights or credentials.
    variants = [r for r in rows if chosen.get("model") and not r["archived"]
                and r.get("model") == chosen["model"] and r.get("kind") == chosen.get("kind")]
    if profile is not None:
        selected = [r for r in variants if r.get("deployment_profile", r["engine"]) == profile]
        if chosen["archived"] or len(selected) != 1:
            raise ValueError(f"Unavailable or ambiguous profile {profile!r} for {selector}")
        chosen = selected[0]
    return {**chosen, "profiles": [{"engine": r["engine"], "directory": r["directory"],
                                     **({"profile": r["deployment_profile"]} if "deployment_profile" in r else {})}
                                   for r in variants]}
