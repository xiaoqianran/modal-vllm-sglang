"""Read-only inventory. Never import model code or print arbitrary environment data."""
from pathlib import Path

from runtime.config.model_spec import ROOT, active_deployment
from runtime.config.model_directories import (FAMILY_DEFAULTS, canonical_selector, family_number, require_current_directory)
from runtime.engines.profiles import engine_name
from runtime.utils.files import read_json

_FIELDS = ("service", "kind", "operation", "model", "revision", "app_name",
           "gpu", "region", "routing_region", "min_containers", "max_containers", "scaledown_window",
           "memory_snapshot", "model_storage", "deployment_profile", "stateful_session")


def catalog(selector=None, *, root=ROOT, profile=None):
    rows = []
    for path in sorted((Path(root) / "models").glob("*/*.json")):
        if path.name not in {"model.json", "decision.json"}:
            continue
        require_current_directory(path.parent.name)
        spec = read_json(path)
        row = {"directory": path.parent.name, "manifest": path.name,
               "archived": not active_deployment(spec), "engine": engine_name(spec)}
        keys = _FIELDS if selector is not None else ("service", "kind", "deployment_profile")
        row.update({k: spec[k] for k in keys if k in spec})
        rows.append(row)
    if selector is None:
        return rows
    resolved = canonical_selector(selector)
    matches = [r for r in rows if resolved in (
        family_number(r["directory"]), r["directory"], r["service"])]
    if len(matches) > 1:
        identities = {(r.get("model"), r.get("kind")) for r in matches}
        if (resolved not in {family_number(r["directory"]) for r in matches} or len(identities) != 1
                or not matches[0].get("model") or not matches[0].get("kind")):
            raise ValueError(f"Ambiguous model family {selector!r}")
        if profile is None:
            matches = [r for r in matches if r["directory"] == FAMILY_DEFAULTS.get(resolved)]
        else:
            matches = [r for r in matches if not r["archived"]
                       and r.get("deployment_profile", r["engine"]) == profile]
    if len(matches) != 1:
        raise ValueError(f"Expected one model for {selector!r}, found {len(matches)}")
    chosen = matches[0]
    # Profiles reference complete, existing deployments. Never combine an
    # engine's image or cache with another deployment's weights or credentials.
    variants = [r for r in rows if chosen.get("model") and not r["archived"]
                and r.get("model") == chosen["model"] and r.get("kind") == chosen.get("kind")]
    names = [r.get("deployment_profile", r["engine"]) for r in variants]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate deployment profile for {selector!r}")
    if profile is not None:
        selected = [r for r in variants if r.get("deployment_profile", r["engine"]) == profile]
        if chosen["archived"] or len(selected) != 1:
            raise ValueError(f"Unavailable or ambiguous profile {profile!r} for {selector}")
        chosen = selected[0]
    return {**chosen, "profiles": [{"engine": r["engine"], "directory": r["directory"],
                                     **({"profile": r["deployment_profile"]} if "deployment_profile" in r else {})}
                                   for r in variants]}
