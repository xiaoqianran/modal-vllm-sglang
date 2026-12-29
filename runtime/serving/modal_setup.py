"""Reuse Modal Volume and code mounting without coupling model engines."""
from pathlib import Path
import re

import modal
from runtime.config.image_source import modal_image_id
from runtime.config.storage import VOLUME_MOUNT, VOLUME_VERSION, VOLUME_SUB_PATH, runtime_volume_name

ROOT = Path(__file__).resolve().parents[1]


# Omni is the compatibility authority, not the newest vLLM nightly.
# Add a new tuple only with an upstream-compatible pair and a corresponding
# CUDA wheel set. Dependency resolution alone cannot validate Python APIs/ABI.
OMNI_COMPATIBILITY = {
    "vllm-omni==0.34.0": ("vllm==0.34.0", "cu130"),
}


def validate_omni_lock(requirements, backend):
    """Reject unapproved locked Omni/vLLM/CUDA combinations before image build."""
    omni = {line for line in requirements if re.match(r"^vllm-omni(?:==|\s+@\s+)", line)}
    if not omni:
        return
    engines = {line for line in requirements if re.match(r"^vllm(?:==|\s+@\s+)", line)}
    compatible = any(
        omni == {release} and engines == {engine} and backend == cuda
        for release, (engine, cuda) in OMNI_COMPATIBILITY.items()
    )
    if not compatible:
        raise ValueError(
            f"Unsupported Omni compatibility combination: {sorted(omni)}, "
            f"{sorted(engines)}, {backend}; select an upstream-compatible engine and CUDA wheel set"
        )


def validate_cuda_lock(requirements, backend):
    """Reject a stale or mixed CUDA lock before creating the inference image."""
    if not backend:
        return
    from urllib.parse import unquote

    torch_versions = []
    for requirement in requirements:
        line = unquote(requirement)
        name = re.split(r"==|\s+@\s+", line, maxsplit=1)[0]
        if name == "torch":
            match = re.fullmatch(r"torch==[^+\s]+\+(cu\d{3})", line)
            if not match:
                raise ValueError(f"Engine requirements must pin torch with +{backend}")
            torch_versions.append(match.group(1))
        # Version tags in explicit pins and wheel filenames are evidence of
        # the intended CUDA build. Untagged wheels still need resolver/GPU checks.
        if " @ " in line:
            line = line.split(" @ ", 1)[1].split("#", 1)[0].rsplit("/", 1)[-1]
        for variant in re.findall(r"\+(cu\d{3})(?=[.\-\s]|$)", line):
            if variant != backend:
                raise ValueError(f"CUDA lock mismatch: {name} uses {variant}, expected {backend}")
    if torch_versions != [backend]:
        raise ValueError(f"Engine requirements must pin exactly one torch +{backend} build")


def model_volume():
    """Project storage shared by model workers and SDK clients."""
    return modal.Volume.from_name(runtime_volume_name(), create_if_missing=True, version=VOLUME_VERSION)


def model_mounts(spec):
    """All services mount the same writable V2 Volume once."""
    return {VOLUME_MOUNT: model_volume().with_mount_options(sub_path=VOLUME_SUB_PATH)}


def runtime_image(base, *, env, files=(), commands=(), uv_packages=(), apt_packages=(),
                  python_version=None, uv_torch_backend=None,
                  uv_extra_index_url=None, uv_only_binary=False, uv_requirements=None,
                  attach_runtime_source=True, build_command_cache=None):
    """Build either a native wheel recipe or a pinned prebuilt runtime."""
    environment = dict(env)
    paths = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = ":".join(filter(None, (paths, "/opt")))
    existing_id = modal_image_id(base)
    if existing_id:
        image = modal.Image.from_id(existing_id).entrypoint([])
    elif base == "debian_slim":
        image = modal.Image.debian_slim(python_version=python_version)
    else:
        # Explicit Python minor also enables bare CUDA base images; existing registry images keep their own Python.
        options = {"add_python": python_version} if python_version else {}
        image = modal.Image.from_registry(base, **options).entrypoint([])
    if apt_packages:
        # Keep stable OS dependencies before the more frequently changing Python stack.
        packages = " ".join(apt_packages)
        image = image.run_commands("apt-get update && apt-get install -y --no-install-recommends "
                                   + packages + " && rm -rf /var/lib/apt/lists/*")
    if uv_packages:
        # SGLang's optional Rust extensions are not needed by the image
        # diffusion runtime. The build flag must precede uv_pip_install:
        # otherwise building the pinned Git source can require Cargo.
        if any("sglang[diffusion]" in package and "git+" in package
               for package in uv_packages):
            image = image.env({"SGLANG_BUILD_RUST_EXTS": "none"})
        # Explicit wheel/index policies preserve the same dependency layer
        # across services and reject an unexpected source build.
        flags = []
        if uv_torch_backend:
            # Modal's upstream uv image may lag new CUDA backend aliases.
            if uv_torch_backend == "cu134" and uv_requirements:
                flags.extend(("--extra-index-url=https://download.pytorch.org/whl/cu134",
                              "--index-strategy=unsafe-best-match"))
            else:
                flags.append(f"--torch-backend={uv_torch_backend}")
        if uv_only_binary:
            packages = ":all:" if uv_only_binary is True else ",".join(sorted(uv_only_binary))
            flags.append(f"--only-binary={packages}")
        if uv_requirements:
            if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*\.txt", uv_requirements):
                raise ValueError("Invalid engine requirements filename")
            lock = ROOT / "serving" / "locks" / uv_requirements
            if not lock.is_file():
                raise ValueError(f"Missing engine requirements: {uv_requirements}")
            # Reject stale locks when the model's declared engine pins change.
            locked = {re.sub(r"\[[^\]]*\]", "", line.rstrip(" \\"))
                      for line in lock.read_text(encoding="utf-8").splitlines()
                      if line and not line[0].isspace() and not line.startswith(("#", "-"))}
            for package in uv_packages:
                if re.sub(r"\[[^\]]*\]", "", package) not in locked:
                    raise ValueError(f"Engine requirements do not match {package}; refresh {uv_requirements}")
            validate_cuda_lock(locked, uv_torch_backend)
            validate_omni_lock(locked, uv_torch_backend)
            flags.append("--require-hashes")
        options = {"extra_options": " ".join(flags)} if flags else {}
        if uv_extra_index_url:
            options["extra_index_url"] = uv_extra_index_url
        if uv_requirements:
            options["requirements"] = [str(lock)]
            options["index_url"] = "https://pypi.org/simple"
            # Use the Modal SDK default (official uv:latest); wheel hashes stay pinned.
            image = image.uv_pip_install(**options)
        else:
            image = image.uv_pip_install(*uv_packages, **options)
    # Engine-specific commands run only after Python dependencies are installed.
    for command in commands:
        if build_command_cache is None:
            image = image.run_commands(command)
        else:
            volume, namespace = build_command_cache
            root = f"/build-cache/{namespace}"
            image = image.run_commands(command, volumes={"/build-cache": volume},
                                       env={"UV_CACHE_DIR": root + "/uv",
                                            "PIP_CACHE_DIR": root + "/pip",
                                            "CCACHE_DIR": root + "/ccache"})
    image = image.env(environment)
    for local_file, remote_file in files:
        image = image.add_local_file(str(local_file), remote_file, copy=False)
    if not attach_runtime_source:
        return image
    return image.add_local_dir(str(ROOT), "/opt/runtime", copy=False, ignore=['**/__pycache__/**', '**/*.pyc', '**/*.pyo'])
