"""Read-only inventory. Never import model code or print arbitrary environment data."""
from pathlib import Path

from runtime.config.model_spec import ROOT, active_deployment
from runtime.utils.files import read_json

_FIELDS = ("service", "kind", "operation", "model", "revision", "app_name",
           "gpu", "region", "min_containers", "max_containers", "scaledown_window",
           "memory_snapshot", "model_storage")


def catalog(selector=None, *, root=ROOT):
    rows = []
    for path in sorted((Path(root) / "models").glob("*/*.json")):
        if path.name not in {"model.json", "decision.json"}:
            continue
        directory = path.parent.name
        number = directory.partition("-")[0]
        spec = read_json(path)
        if selector is not None and selector not in (number, directory, spec["service"]):
            continue
        row = {"directory": directory, "manifest": path.name,
               "archived": not active_deployment(spec)}
        keys = _FIELDS if selector is not None else ("service", "kind")
        row.update({k: spec[k] for k in keys if k in spec})
        rows.append(row)
    if selector is None:
        return rows
    if len(rows) != 1:
        raise ValueError(f"Expected one model for {selector!r}, found {len(rows)}")
    return rows[0]
