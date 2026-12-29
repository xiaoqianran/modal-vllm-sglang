"""One declarative contract for deployment, SDK and HTTP orchestration."""
import copy
import math
import re
import json
from pathlib import Path

from runtime.utils.files import read_json
from runtime.config.image_source import modal_image_id
from runtime.config.model_directories import CATEGORY_PATTERN, import_model_module, require_current_directory

ROOT = Path(__file__).resolve().parents[2]
IDENTIFIER = re.compile(r"[a-z][a-z0-9_-]*")


def validate_revision(value):
    """Accept a commit, branch or tag; resolve its existence during CPU download."""
    if (not isinstance(value, str) or not value or value.startswith("REPLACE_")
            or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value)):
        raise ValueError("revision must be a commit, branch or tag without whitespace or template placeholders")


def active_deployment(spec):
    """Archived manifests remain readable for cache checks, not for provisioning."""
    return spec.get("download_policy") != "archived"


def require_active_deployment(spec):
    if spec is not None and not active_deployment(spec):
        raise ValueError(f"{spec['service']} is archived; use its model directory's documented deployment entrypoint")


def operations(spec):
    return spec.get("operations", {spec["operation"]: {}})


def operation_spec(spec, operation=None):
    operation = operation or spec["operation"]
    if operation not in operations(spec):
        raise ValueError(f"Unsupported operation: {operation}")
    override = operations(spec)[operation]
    result = copy.deepcopy(spec)
    result["operation"] = operation
    result["defaults"] = {**result.get("defaults", {}), **override.get("defaults", {})}
    result.setdefault("options", {})
    result["inputs"] = override.get("inputs", {"prompt": "string"})
    return result


def decision_load_options(spec):
    """Allow only vLLM 0.19.1's opt-in, lossless weight-loading controls."""
    config = spec.get("decision_load", {})
    if not isinstance(config, dict) or config.keys() - {"safetensors_load_strategy", "threads"}:
        raise ValueError("decision_load must contain only safetensors_load_strategy or threads")
    if len(config) > 1:
        raise ValueError("Choose either safetensors_load_strategy or threads, not both")
    if "safetensors_load_strategy" in config:
        strategy = config["safetensors_load_strategy"]
        if strategy not in ("auto", "eager", "prefetch"):
            raise ValueError("Invalid decision safetensors_load_strategy")
        if strategy == "prefetch" and (type(spec.get("memory")) is not int or spec["memory"] < 81920):
            raise ValueError("Decision prefetch requires at least 80 GiB host RAM")
        return {} if strategy == "auto" else {"safetensors_load_strategy": strategy}
    if "threads" in config:
        threads = config["threads"]
        if type(threads) is not int or not 2 <= threads <= 4:
            raise ValueError("Decision loading threads must be 2..4")
        return {"model_loader_extra_config": {"enable_multithread_load": True, "num_threads": threads}}
    return {}


def validate(spec):
    required = {"service", "operation", "kind", "model", "revision", "image"}
    if not isinstance(spec, dict) or spec.get("kind") not in {"decision", "tts", "foley", "mesh"}:
        required.add("command")
    if not isinstance(spec, dict) or required - spec.keys():
        raise ValueError(f"Model spec needs {sorted(required)}")
    json.dumps(spec, allow_nan=False)
    spec = copy.deepcopy(spec)
    if "environment_benchmark" in spec:
        from runtime.serving.environment_probe import validate_benchmark
        validate_benchmark(spec)
    spec.setdefault("defaults", {})
    directory = spec.get("service_directory")
    if directory is not None and (not isinstance(directory, str)
            or not re.fullmatch(rf"(?:{CATEGORY_PATTERN}-)?[0-9]{{3}}-[a-z0-9-]+", directory)):
        raise ValueError("Invalid service_directory")
    profile = spec.get("deployment_profile")
    if profile is not None:
        from runtime.engines.profiles import engine_name
        engine = engine_name(spec)
        if (not isinstance(profile, str) or not IDENTIFIER.fullmatch(profile)
                or not profile.startswith(engine + "-")):
            raise ValueError("deployment_profile must be a named engine variant")
    spec.setdefault("options", {})
    if "metrics_interval" in spec:
        raise ValueError("Use telemetry_interval for telemetry sampling")
    from runtime.config.storage import VOLUME_NAME
    if spec.get("volume_name", VOLUME_NAME) != VOLUME_NAME:
        raise ValueError(f"volume_name must be {VOLUME_NAME}")
    if spec.get("model_storage", "legacy") not in ("legacy", "shared"):
        raise ValueError("model_storage must be legacy or shared")
    if spec.get("model_storage") == "shared" and (
            spec.get("cache", {}).get("mode") == "sglang_overlay"
            or any(c.get("mode") == "sglang_overlay" for c in spec.get("components", {}).values())):
        raise ValueError("SGLang Overlay requires writable materialization storage")
    gpu = spec.get("gpu", "RTX-PRO-6000")
    candidates = gpu if isinstance(gpu, list) else [gpu]
    if (not candidates or not all(isinstance(v, str) and v.strip() and not any(c.isspace() for c in v)
                                  for v in candidates) or len(set(candidates)) != len(candidates)):
        raise ValueError("gpu must be a nonempty string or ordered list of unique GPU strings")
    if "pika_prefetch_mib" in spec:
        budget = spec["pika_prefetch_mib"]
        if (type(budget) is not int or not 0 <= budget <= 8192
                or spec["service"] != "pika"
                or spec.get("gpu") != "RTX-PRO-6000"
                or spec.get("memory_snapshot", "off") != "off"):
            raise ValueError("Pika prefetch requires single RTX-PRO-6000, snapshot off and 0..8192 MiB")
    if spec.get("memory_snapshot", "off") not in ("off", "gpu"):
        raise ValueError("memory_snapshot must be off or gpu")
    if ("download_workers" in spec and
            spec["download_workers"] != "auto" and
            (type(spec["download_workers"]) is not int
             or not 1 <= spec["download_workers"] <= 8)):
        raise ValueError("download_workers must be auto or an integer between 1 and 8")
    if "hf_secret_name" in spec:
        secret = spec["hf_secret_name"]
        if secret is not None and (not isinstance(secret, str) or not secret.strip() or secret != secret.strip()):
            raise ValueError("hf_secret_name must be null or a nonempty Secret name")
    if spec.get("download_policy", "active") not in ("active", "archived"):
        raise ValueError("download_policy must be active or archived")
    for key in ("service", "operation"):
        if not isinstance(spec[key], str) or not IDENTIFIER.fullmatch(spec[key]):
            raise ValueError(f"Invalid model {key}")
    if spec["kind"] not in {"image", "video", "audio", "llm", "decision", "tts", "foley", "mesh"}:
        raise ValueError("Unknown model kind")
    client_module = spec.get("client_module")
    if spec["kind"] == "audio":
        if (not isinstance(client_module, str) or not directory
                or client_module != f"models.{directory}.model_impl.client"
                or spec["operation"] != "t2a"
                or spec.get("modal_class") != "Audio"
                or spec.get("max_inputs", 1) != 1
                or spec.get("target_inputs", 1) != 1
                or spec.get("enable_image_edits")):
            raise ValueError("Audio requires its own client module and serial SDK-only t2a runtime")
    elif client_module is not None:
        raise ValueError("Custom client modules are currently supported for audio only")
    if spec["kind"] == "llm" and spec["operation"] != "chat":
        raise ValueError("LLM only supports chat")
    # Modal Function routing is immutable after initial deployment; only
    # standalone HTTP LLM services avoid the async SDK spawn-based media path.
    if "routing_region" in spec:
        route = spec["routing_region"]
        if spec["kind"] != "llm" or not active_deployment(spec):
            raise ValueError("routing_region is supported only by active standalone HTTP LLM services")
        if route not in ("us-east", "us-west", "eu-west", "ap-south"):
            raise ValueError("Invalid Function routing_region; choose us-east, us-west, eu-west or ap-south")
        if route != "us-east":
            for key in ("app_name", "endpoint_label"):
                value = spec.get(key)
                if not isinstance(value, str) or not value.endswith("-" + route):
                    raise ValueError(f"Regional routing requires a new {key} ending in -{route}")
    if "stateful_session" in spec:
        if type(spec["stateful_session"]) is not bool:
            raise ValueError("stateful_session must be boolean")
        if spec["stateful_session"] and (
                spec["kind"] != "llm" or spec.get("api_key_secret")
                or spec.get("max_containers", 1) != 1
                or spec.get("max_inputs") != 2 or spec.get("target_inputs") != 1
                or spec.get("memory_snapshot", "off") != "off"):
            raise ValueError("Stateful session requires one private direct HTTP service without snapshots")
    if "health_requires_loaded" in spec and (spec["kind"] != "llm" or type(spec["health_requires_loaded"]) is not bool):
        raise ValueError("health_requires_loaded must be boolean for LLM services")
    for key in ("model", "revision", "image"):
        if not isinstance(spec[key], str) or not spec[key].strip():
            raise ValueError(f"Missing {key}")
    validate_revision(spec["revision"])
    if "cache_directory" in spec:
        from pathlib import PurePosixPath
        directory = PurePosixPath(spec["cache_directory"])
        if (not directory.is_absolute() or ".." in directory.parts or "\\" in str(directory)
                or not directory.is_relative_to("/data") or str(directory) == "/data"):
            raise ValueError("cache_directory must be inside /data")
    if ("decision_load" in spec or "decision_profile" in spec) and spec["kind"] != "decision":
        raise ValueError("decision_load and decision_profile are for decision services only")
    if "edit_prompt_prefix" in spec and (spec["kind"] != "image" or spec.get("enable_image_edits") is not True
            or not isinstance(spec["edit_prompt_prefix"], str) or len(spec["edit_prompt_prefix"]) > 64):
        raise ValueError("edit_prompt_prefix is only for image edit adapters")
    if spec["kind"] == "decision":
        decision_load_options(spec)
        if type(spec.get("decision_profile", False)) is not bool:
            raise ValueError("decision_profile must be a boolean")
        if (spec["operation"] != "decide" or "command" in spec or spec.get("operations")
                or spec.get("memory_snapshot", "off") != "off"):
            raise ValueError("Decision requires native SDK-only decide without a CLI server")
    elif spec["kind"] in {"tts", "foley"}:
        if (spec["operation"] != {"tts": "tts", "foley": "v2a"}[spec["kind"]]
                or "command" in spec or "operations" in spec or spec.get("modal_class") != "NativeAudio"
                or ("cpu" == gpu) != (spec["kind"] == "tts") or "gpu" not in spec
                or spec.get("memory_snapshot", "off") != "off" or spec.get("max_inputs", 1) != 1):
            raise ValueError("Native audio requires an explicit device, private SDK and serial inference")
    elif spec["kind"] == "mesh":
        if (spec["operation"] != "i2mesh" or "command" in spec or spec.get("operations")
                or spec.get("gpu") != "RTX-PRO-6000" or spec.get("research_only") is not True
                or spec.get("memory_snapshot", "off") != "off"):
            raise ValueError("Research mesh requires private native single GPU acceptance")
    elif not isinstance(spec["command"], list) or not spec["command"] or not all(isinstance(x, str) for x in spec["command"]):
        raise ValueError("command must be a nonempty argv list")
    if spec.get("pika_prefetch_mib"):
        argv = spec["command"]
        if (argv.count("--model-variant") != 1
                or argv.index("--model-variant") + 1 >= len(argv)
                or argv[argv.index("--model-variant") + 1] != "fl2va"
                or "--model-subfolder" in argv
                or any(flag.startswith(("--component-paths.", "--component-weights-paths.",
                                        "--transformer-weights-path")) for flag in argv)):
            raise ValueError("Pika prefetch requires explicit FL2VA without component overrides")
    overrides = spec.get("gpu_command_overrides", {})
    if not isinstance(overrides, dict):
        raise ValueError("gpu_command_overrides must be an object")
    for gpu_name, rule in overrides.items():
        if not re.fullmatch(r"[A-Z0-9]+", gpu_name) or not isinstance(rule, dict) or not rule:
            raise ValueError("Invalid GPU command override")
        for flag, value in rule.items():
            argv = spec["command"]
            if (not flag.startswith("--") or argv.count(flag) != 1
                    or argv.index(flag) + 1 >= len(argv)
                    or argv[argv.index(flag) + 1].startswith("--")
                    or not isinstance(value, str) or value.startswith("--")
                    or "{" in value or "}" in value):
                raise ValueError("GPU command override must replace an existing option value")
    if not isinstance(spec["defaults"], dict) or not isinstance(spec["options"], dict):
        raise ValueError("defaults/options must be objects")
    if not all(isinstance(rule, dict) for rule in spec["options"].values()):
        raise ValueError("Option rules must be objects")
    if not isinstance(spec.get("cache", {}), dict):
        raise ValueError("cache must be an object")
    if not isinstance(spec.get("operations", {}), dict) or spec["operation"] not in operations(spec):
        raise ValueError("Default operation must be declared")
    if spec.get("frame_transport") not in (None, "keyframes"):
        raise ValueError("Unknown frame transport")
    validator = spec.get("validator")
    validator_module = spec.get("validator_module")
    if validator is not None and (not isinstance(validator, str) or not IDENTIFIER.fullmatch(validator)):
        raise ValueError("Invalid parameter validator")
    if bool(validator) != bool(validator_module):
        raise ValueError("Each parameter validator requires an explicit validator_module")
    if validator_module and (not isinstance(validator_module, str)
            or not re.fullmatch(rf"models\.(?:{CATEGORY_PATTERN}-)?[0-9]{{3}}-[a-z0-9-]+\.[a-z][a-z0-9_]*\.params", validator_module)):
        raise ValueError("Invalid parameter validator_module")
    implementation = spec.get("cache_implementation")
    if implementation is not None:
        if (not isinstance(implementation, str)
                or not re.fullmatch(rf"models\.(?:{CATEGORY_PATTERN}-)?[0-9]{{3}}-[a-z0-9-]+\.model_impl", implementation)):
            raise ValueError("Invalid cache_implementation")
        if spec.get("cache", {}).get("mode") != "sglang_overlay":
            raise ValueError("cache_implementation is only for specialized Overlay models")
        if validator_module and not validator_module.startswith(implementation + "."):
            raise ValueError("Cache implementation and validator must belong to the same model")
    for key in ("model", "prompt", "seed", "first_frame", "last_frame", "image"):
        if key in spec["defaults"] or key in spec["options"]:
            raise ValueError(f"{key} belongs to task inputs")
    for key in ("port", "proxy_port"):
        if key in spec and (type(spec[key]) is not int or not 1 <= spec[key] <= 65535):
            raise ValueError(f"Invalid {key}")
    for key in ("cpu", "memory", "timeout", "startup_timeout", "scaledown_window", "max_inputs", "target_inputs", "max_containers", "telemetry_interval"):
        if key in spec and (type(spec[key]) is not int or spec[key] <= 0):
            raise ValueError(f"{key} must be a positive integer")
    if "buffer_containers" in spec and (type(spec["buffer_containers"]) is not int
            or not 0 <= spec["buffer_containers"] < spec.get("max_containers", 1)):
        raise ValueError("buffer_containers must be a nonnegative integer below max_containers")
    if spec.get("target_inputs", 1) > spec.get("max_inputs", 1):
        raise ValueError("target_inputs must not exceed max_inputs")
    if spec.get("startup_timeout", 3600) <= 180:
        raise ValueError("startup_timeout must leave time for model loading and proxy startup")
    if not isinstance(spec.get("env", {}), dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in spec.get("env", {}).items()):
        raise ValueError("env must map strings to strings")
    if not isinstance(spec.get("build_commands", []), list) or not all(isinstance(v, str) for v in spec.get("build_commands", [])):
        raise ValueError("build_commands must be a string list")
    apt_packages = spec.get("apt_packages", [])
    if (not isinstance(apt_packages, list)
            or not all(isinstance(v, str) and re.fullmatch(r"[a-z0-9][a-z0-9+.-]*", v)
                       for v in apt_packages)
            or len(set(apt_packages)) != len(apt_packages)):
        raise ValueError("apt_packages must be a list of unique Debian package names")
    if (not isinstance(spec.get("uv_packages", []), list)
            or not all(isinstance(v, str) and v.strip() and not v.startswith("-")
                       for v in spec.get("uv_packages", []))):
        raise ValueError("uv_packages must be a list of nonempty package requirements")
    modal_image_id(spec["image"])
    if spec["image"] == "debian_slim":
        version = spec.get("python_version")
        if not isinstance(version, str) or not re.fullmatch(r"3\.\d{1,2}", version):
            raise ValueError("debian_slim requires an explicit Python minor version, e.g. 3.12")
        if not spec.get("uv_packages"):
            raise ValueError("debian_slim requires uv_packages for the inference engine")
    elif "python_version" in spec:
        version = spec["python_version"]
        if (not re.search(r"@sha256:[0-9a-f]{64}$", spec["image"])
                or not isinstance(version, str) or not re.fullmatch(r"3\.\d{1,2}", version)):
            raise ValueError("Registry Python injection needs an immutable OCI digest and explicit Python minor version")
    if "uv_torch_backend" in spec:
        backend = spec["uv_torch_backend"]
        if not spec.get("uv_packages") or not isinstance(backend, str) or not re.fullmatch(r"cu\d{3}", backend):
            raise ValueError("uv_torch_backend requires uv_packages and an explicit CUDA backend, e.g. cu130")
    if "uv_only_binary" in spec:
        binary = spec["uv_only_binary"]
        if (not spec.get("uv_packages") or
                not (type(binary) is bool or (
                    isinstance(binary, list) and binary and
                    all(isinstance(name, str) and re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", name)
                        for name in binary) and len(set(binary)) == len(binary)))):
            raise ValueError("uv_only_binary must be a boolean or unique package names and requires uv_packages")
    if "uv_requirements" in spec:
        lock = spec["uv_requirements"]
        if (not spec.get("uv_packages") or not isinstance(lock, str)
                or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*\.txt", lock)):
            raise ValueError("uv_requirements must name an engine requirements file")
    if "uv_extra_index_url" in spec:
        from urllib.parse import urlsplit
        url = spec["uv_extra_index_url"]
        if (not isinstance(url, str) or not spec.get("uv_packages")
                or any(c.isspace() for c in url)):
            raise ValueError("uv_extra_index_url requires uv_packages and an HTTPS index URL")
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.fragment or parsed.query:
            raise ValueError("uv_extra_index_url must be an HTTPS index URL without credentials")
    if "persistent_kernel_cache" in spec:
        if (spec["persistent_kernel_cache"] != "vllm"
                or not any(p.startswith("vllm==") for p in spec.get("uv_packages", []))
                or not isinstance(spec.get("gpu"), str) or ":" in spec["gpu"]
                or spec.get("max_containers", 1) != 1
                or spec.get("memory_snapshot", "off") != "off"):
            raise ValueError("Persistent vLLM kernel cache requires a pinned single-GPU unsnapshotted service")
    if spec.get("proxy_port") == spec.get("port", 8000):
        raise ValueError("Proxy and engine must use distinct ports")
    if "proxy_port" not in spec and spec.get("port", 8000) == 65535:
        raise ValueError("Port 65535 requires an explicit proxy_port")
    if spec.get("cache", {}).get("mode", "hf") not in {"hf", "sglang_overlay"}:
        raise ValueError("Unsupported cache preparation mode")
    if spec.get("cache", {}).keys() - {"mode", "allow_patterns", "required_files"}:
        raise ValueError("Unknown cache options")
    profiles = spec.get("resolution_profiles", {})
    if not isinstance(profiles, dict):
        raise ValueError("resolution_profiles must map preset names to aspect-ratio canvases")
    for preset, canvases in profiles.items():
        if not isinstance(preset, str) or not isinstance(canvases, dict):
            raise ValueError("Invalid resolution profile")
        for ratio, dims in canvases.items():
            if (not isinstance(ratio, str) or not re.fullmatch(r"[1-9][0-9]*:[1-9][0-9]*", ratio)
                    or not isinstance(dims, list) or len(dims) != 2
                    or any(type(value) is not int or value <= 0 for value in dims)):
                raise ValueError("Resolution canvas must contain a ratio and positive [width, height]")
    components = spec.get("components", {})
    if not isinstance(components, dict):
        raise ValueError("components must be an object")
    for name, config in components.items():
        if not IDENTIFIER.fullmatch(name) or name == "model" or not isinstance(config, dict):
            raise ValueError("Invalid component name/configuration")
        if not all(isinstance(config.get(k), str) and config[k] for k in ("model", "revision")):
            raise ValueError("Each component needs model and revision")
        validate_revision(config["revision"])
    for config in [spec.get("cache", {}), *components.values()]:
        for key in ("allow_patterns", "required_files"):
            if key in config and (not isinstance(config[key], list) or not all(isinstance(p, str) and p and not Path(p).is_absolute() and ".." not in Path(p).parts for p in config[key])):
                raise ValueError(f"{key} must contain relative file patterns")
    if "local_encoder_view" in spec and (
            type(spec["local_encoder_view"]) is not bool
            or (spec["local_encoder_view"] and "encoder" not in components)):
        raise ValueError("local_encoder_view requires an encoder component")
    if "snapshot_warmup" in spec:
        warmup = spec["snapshot_warmup"]
        if (spec["kind"] != "image"
                or not isinstance(warmup, dict)
                or set(warmup) != {"params"} or not isinstance(warmup["params"], dict)
                or spec["operation"] != "t2i"):
            raise ValueError("snapshot_warmup requires a text-to-image params object")
        parameters(spec, warmup["params"])
    if spec["kind"] in {"decision", "tts", "foley", "mesh"}:
        return spec
    for name, config in operations(spec).items():
        if not IDENTIFIER.fullmatch(name) or not isinstance(config, dict):
            raise ValueError("Invalid operation declaration")
        inputs = config.get("inputs", {"prompt": "string"})
        if inputs.get("prompt") != "string" or any(k not in {"prompt", "first_frame", "last_frame", "image"} or v not in {"string", "image"} for k, v in inputs.items()):
            raise ValueError("Unsupported operation inputs")
        if "image" in inputs and (name != "i2i" or spec["kind"] != "image" or spec.get("enable_image_edits") is not True or inputs["image"] != "image" or set(inputs) != {"prompt", "image"}):
            raise ValueError("Image editing requires an enabled image operation")
        if name == "i2i" and "image" not in inputs:
            raise ValueError("Image editing requires an image input")
        parameters(spec, {}, name)
    return spec


def parameters(spec, supplied, operation=None):
    spec = operation_spec(spec, operation)
    if not isinstance(supplied, dict) or supplied.keys() - spec["options"].keys():
        raise ValueError("Unsupported model parameters")
    result = {"model": spec["model"], **copy.deepcopy(spec["defaults"]), **copy.deepcopy(supplied)}
    validator = (import_model_module(spec["validator_module"])
                 if spec.get("validator_module") else None)
    if validator is not None and hasattr(validator, "normalize"):
        validator.normalize(result, supplied)
    for key, rule in spec["options"].items():
        if key not in result:
            continue
        value = result[key]
        types = {"integer": (int,), "number": (int, float), "string": (str,), "object": (dict,), "boolean": (bool,)}
        if rule.get("type") not in types or type(value) not in types[rule["type"]]:
            raise ValueError(f"Invalid type for {key}")
        if type(value) in (float, int):
            if not math.isfinite(value) or value < rule.get("minimum", -math.inf) or value > rule.get("maximum", math.inf):
                raise ValueError(f"Out of range: {key}")
        if "enum" in rule and value not in rule["enum"]:
            raise ValueError(f"Invalid value for {key}")
        if "pattern" in rule and (not isinstance(value, str) or not re.fullmatch(rule["pattern"], value)):
            raise ValueError(f"Invalid format for {key}")
    if validator is not None:
        validator.validate(result)
    return result


def discover(root=ROOT):
    result = {}
    for path in sorted(Path(root).glob("models/*/model.json")):
        require_current_directory(path.parent.name)
        spec = validate(read_json(path))
        if not active_deployment(spec) or spec["kind"] in {"llm", "decision", "tts", "foley", "mesh"}:
            continue
        for operation in operations(spec):
            key = f"{spec['service']}.{operation}"
            if key in result:
                raise ValueError(f"Duplicate model capability: {key}")
            result[key] = operation_spec(spec, operation)
    return result
