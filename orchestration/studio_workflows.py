"""Discover single-step creative workflows from their actual task contracts."""
from pathlib import Path
from runtime.config.resolution import catalog, apply_render_preset
from orchestration.model_capabilities import MODEL_SPECS, parameters
from runtime.tasks.artifacts import IMAGE_FIELDS, image_limit
from runtime.utils.files import read_json


def image_workflows(root):
    """Historical API name: returns image and video workflows, without cloud calls."""
    models = {}
    for path in sorted((Path(root) / "workflows").glob("*.json")):
        workflow = read_json(path)
        steps = workflow.get("steps", [])
        if len(steps) != 1 or workflow.get("id") != path.stem:
            continue
        step = steps[0]
        uses = step.get("uses", "")
        spec = MODEL_SPECS.get(uses)
        if not spec or spec["kind"] not in {"image", "video"} or spec.get("download_policy") == "archived":
            continue
        mode = spec["operation"]
        expected = spec["inputs"]
        if expected.get("prompt") != "string" or any(
            field != "prompt" and (field not in IMAGE_FIELDS or kind != "image")
            for field, kind in expected.items()
        ):
            continue
        bindings = step.get("inputs", {})
        if not expected.keys() <= bindings.keys() or bindings.keys() - expected.keys() - {"seed"}:
            continue
        if any(value != {"ref": "input." + key} for key, value in bindings.items()):
            continue
        if not any(value == {"ref": step["id"] + "." + spec["kind"]} for value in workflow.get("outputs", {}).values()):
            continue
        canvases = {}
        for tier, ratios in catalog(spec).items():
            for ratio, size in ratios.items():
                try:
                    supplied = dict(step.get("params", {}))
                    prepared = {"id": step["id"], "uses": uses,
                                "supplied_params": supplied, "params": parameters(uses, supplied)}
                    apply_render_preset({"resolution": tier, "aspect_ratio": ratio},
                                        {step["id"]: prepared}, MODEL_SPECS, parameters)
                    result = prepared["params"]
                except ValueError:
                    continue
                dims = list(map(int, size.split("x")))
                if spec["kind"] == "image" and result.get("size") != size:
                    continue
                if spec["kind"] == "video" and (result.get("target", {}).get("short_edge") != min(dims)
                        or result["target"].get("aspect_ratio") != ratio):
                    continue
                canvases.setdefault(tier, {})[ratio] = dims
        if not canvases:
            continue
        service = spec["service"]
        entry = models.setdefault(service, {"id": service, "label": spec["model"].rsplit("/", 1)[-1] + " · " + {"minimax": "SGLang", "minimax-omni": "vLLM Omni"}.get(service, service),
                                            "workflows": {}, "canvases": {}, "seeds": {},
                                            "kind": spec["kind"], "inputs": {}, "controls": {}})
        if mode in entry["workflows"] and path.stem != service + "-" + mode:
            continue
        entry["workflows"][mode] = path.stem
        entry["canvases"][mode] = canvases
        entry["seeds"][mode] = True
        entry["inputs"][mode] = {field: image_limit(field) for field in expected if field in IMAGE_FIELDS}
        # Expose only explicitly supported task-level controls, not engine internals.
        rules = spec.get("options", {})
        controls = {}
        if spec["kind"] == "video" and rules.get("seconds", {}).get("type") == "integer":
            rule = rules["seconds"]
            defaults = parameters(uses, step.get("params", {}))
            if isinstance(rule.get("minimum"), int) and isinstance(rule.get("maximum"), int):
                controls["seconds"] = {"minimum": rule["minimum"], "maximum": rule["maximum"],
                                       "default": defaults["seconds"]}
        entry["controls"][mode] = controls
    return list(models.values())
