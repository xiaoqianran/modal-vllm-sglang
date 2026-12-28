"""Inspect existing cached bytes with the pinned engine, without initializing CUDA."""
import ast
from collections import Counter
from importlib.metadata import distribution
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

from benchmark import CHECKPOINT, WEIGHT_BYTES, native_model_view, spec
from runtime.config.model_cache import verify_cache


def installed_validator(package):
    """Use exact pure filesystem validator from installed wheel, not a reimplementation."""
    file = package.locate_file("sglang/multimodal_gen/runtime/utils/hf_diffusers_utils.py")
    tree = ast.parse(file.read_text(encoding="utf-8"))
    names = {"_local_model_index_path", "external_component_path", "_read_model_index",
             "verify_model_config_and_directory", "_EXTERNAL_COMPONENT_OPTIONAL_KEYS",
             "_EXTERNAL_COMPONENT_REQUIRED_KEYS"}
    nodes = [node for node in tree.body if getattr(node, "name", None) in names or (
        isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in names
                                             for target in node.targets))]
    scope = {"os": os, "json": json, "Any": Any, "cast": cast,
             "logger": logging.getLogger("singularity.cached-preflight")}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(file), "exec"), scope)
    return scope["verify_model_config_and_directory"]


def installed_hybrid_subfolder(package):
    file = package.locate_file("sglang/multimodal_gen/runtime/pipelines/minimax_h3_pipeline.py")
    tree = ast.parse(file.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "MiniMaxH3Pipeline")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                  and node.name == "model_subfolder_for_variant")
    method.decorator_list = []
    scope = {"MINIMAX_H3_DUAL_VARIANT": "fl2va+ref2va"}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(file), "exec"), scope)
    return scope["model_subfolder_for_variant"]("hybrid")


def preflight_remote():
    config = spec(Path("/opt/model.candidate.json"))
    paths, fingerprint = verify_cache(config, phase="candidate_cpu_preflight")
    checkpoint = paths["singularity"] / CHECKPOINT
    if checkpoint.stat().st_size != WEIGHT_BYTES:
        raise RuntimeError("Wrong checkpoint size")
    package = distribution("sglang")
    if "2d0875fb4a" not in package.version:
        raise RuntimeError(f"Unexpected SGLang wheel version {package.version}")
    verified = {"engine_version": package.version, "cache_fingerprint": fingerprint,
                "checkpoint_size": checkpoint.stat().st_size, "gpu_used": False}
    with TemporaryDirectory(prefix="sv3-native-preflight-") as d:
        view = native_model_view(paths["model"], Path(d)/"MiniMax-H3")
        verify = installed_validator(package)
        native = verify(str(view))
        partition = installed_hybrid_subfolder(package)
        part = verify(str(view/partition))
        verified["layout"] = {"root_pipeline": native["_class_name"], "variant": partition,
                              "partition": part["_minimax_h3"]["partition"]}
        # Actual engine registry import may be unavailable on CPU-only hosts.
        # Do not hide such an import failure or present it as a GPU result.
        try:
            from sglang.multimodal_gen.registry import get_model_info
            model = get_model_info(str(view), backend="sglang", model_id=config["model"])
            if model is None:
                raise RuntimeError("Native registry returned no model")
            verified["registry"] = {"status": "passed",
                                    "pipeline": model.pipeline_cls.__name__,
                                    "config": model.pipeline_config_cls.__name__}
        except Exception as exc:
            verified["registry"] = {"status": "not_verified", "error": str(exc)[:1000]}
        try:
            from sglang.multimodal_gen.runtime.loader.minimax_h3_weights import (
                inspect_minimax_h3_safetensors, resolve_minimax_h3_checkpoint_quantization,
                validate_minimax_h3_checkpoint_variant)
            validate_minimax_h3_checkpoint_variant([str(checkpoint)], "hybrid")
            curve, markers = inspect_minimax_h3_safetensors([str(checkpoint)])
            quant = resolve_minimax_h3_checkpoint_quantization(markers)
            verified["quantization"] = {"status": "passed", "adaln_curve_shape": curve,
                "formats": dict(Counter(str(marker.get("format")) for marker in markers.values())),
                "marker_count": len(markers), "quant_config": type(quant).__name__}
        except Exception as exc:
            verified["quantization"] = {"status": "not_verified", "error": str(exc)[:1000]}
    return verified
