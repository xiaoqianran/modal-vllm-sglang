"""Build the missing SGLang cu134 wheels once; publish to the shared Volume V2.

Docker Buildx is a build-only dependency, not an inference image dependency.
Run from the project root: python -m tools.build_sglang_wheels
Use --fetch DIR to retrieve and verify a published wheel set for lock generation.
"""
import argparse
import hashlib
import io
import json
import re
import subprocess
import tempfile
import uuid
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

from runtime.config.storage import VOLUME_VERSION, runtime_volume_name, volume_key


RECIPE = {
    "schema": 1,
    "sglang": "a9d2d835385b4b8a997045fc0511768593b70a10",
    "deepgemm": "d66c3ada7739c496c23638f93e0b3b3ec761adf0",
    "deepep": "ece7e40b2f4e53a2910a442d2bbc33fe4130c3e0",
    "builder": "pytorch/manylinux2_28-builder@sha256:0d8aded53d8fd1a75de9cedba99d2085e85cb55317c865d6046cb2e857245b14",
    "torch": "2.15.0+cu134",
    "cuda": "13.4",
    "python": "cp312",
    "platform": "linux/amd64",
    "kernel_source_torch_pin": True,
    "nccl": "2.31.2",
    "gdrcopy": "2.5.1",
}
EXPECTED = {"sglang-kernel": "0.4.11", "sgl-deep-gemm": "0.2.9", "sgl-deep-ep": "0.1.3"}


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


CACHE_KEY = hashlib.sha256(canonical_json(RECIPE)).hexdigest()
CACHE_ROOT = volume_key(f"/wheels/sglang/cu134/cp312/x86_64/{CACHE_KEY}")


def sha256_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def wheel_identity(filename):
    name, version, _, tags = parse_wheel_filename(filename)
    if name not in EXPECTED or version.public != EXPECTED[name] or version.local not in (None, "cu134"):
        raise ValueError(f"Unexpected wheel distribution/version: {filename}")
    if not any(
        t.platform.endswith("_x86_64") and t.platform.startswith(("linux_", "manylinux"))
        and (t.interpreter in ("cp312", "py3", "py312") or
             (t.abi == "abi3" and t.interpreter in ("cp38", "cp39", "cp310", "cp311")))
        for t in tags
    ):
        raise ValueError(f"Wheel does not support CPython 3.12 / Linux x86_64: {filename}")
    return name, version


def inspect_wheels(directory):
    """Validate wheel identities, native payloads and build-time Torch metadata."""
    entries = []
    names = set()
    for path in sorted(directory.glob("*.whl")):
        name, version = wheel_identity(path.name)
        if name in names:
            raise ValueError(f"Duplicate wheel: {name}")
        names.add(name)
        with ZipFile(path) as wheel:
            metadata = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
            if len(metadata) != 1 or not any(n.endswith(".so") for n in wheel.namelist()):
                raise ValueError(f"Invalid native wheel: {path.name}")
            info = BytesParser().parsebytes(wheel.read(metadata[0]))
            if canonicalize_name(info["Name"]) != name or Version(info["Version"]) != version:
                raise ValueError(f"Wheel metadata identity mismatch: {path.name}")
            torch = [r for v in info.get_all("Requires-Dist", []) if (r := Requirement(v)).name.lower() == "torch"]
            if ((name in ("sglang-kernel", "sgl-deep-ep") and not torch) or
                any(not r.specifier.contains(RECIPE["torch"], prereleases=True) for r in torch)):
                raise ValueError(f"Incompatible Torch metadata: {path.name}")
        entries.append({"name": path.name, "size": path.stat().st_size, "sha256": sha256_file(path)})
    if names != set(EXPECTED):
        raise ValueError(f"Expected exactly {sorted(EXPECTED)}, got {sorted(names)}")
    return entries


def verify_remote_files(volume, base, files):
    present = {PurePosixPath(f.path).name: f.size for f in volume.listdir(base)}
    if any(present.get(f["name"]) != f["size"] for f in files):
        raise ValueError("Published wheel cache is incomplete or damaged")


def read_manifest(volume):
    try:
        manifest = json.loads(b"".join(volume.read_file(f"{CACHE_ROOT}/manifest.json")))
    except FileNotFoundError:
        return None
    if manifest.get("recipe") != RECIPE or not re.fullmatch(r"[0-9a-f]{32}", manifest.get("generation", "")):
        raise ValueError("Invalid wheel cache manifest identity")
    files = manifest["files"]
    names = [wheel_identity(f["name"])[0] for f in files]
    if len(names) != len(EXPECTED) or set(names) != set(EXPECTED):
        raise ValueError("Incomplete wheel cache manifest")
    for entry in files:
        if (PurePosixPath(entry["name"]).name != entry["name"] or
            not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) or
            type(entry["size"]) is not int or entry["size"] <= 0):
            raise ValueError("Invalid wheel cache entry")
    base = f"{CACHE_ROOT}/{manifest['generation']}"
    verify_remote_files(volume, base, files)
    return manifest


def publish(volume, directory):
    """Publish an immutable generation; the manifest is the only commit point."""
    entries = inspect_wheels(directory)
    existing = read_manifest(volume)
    if existing is not None:
        return existing
    manifest = {"recipe": RECIPE, "generation": uuid.uuid4().hex, "files": entries}
    base = f"{CACHE_ROOT}/{manifest['generation']}"
    # Never overwrite another builder's files or marker. Failed generations
    # have no manifest and are not reusable; retain them for manual cleanup.
    with volume.batch_upload(force=False) as batch:
        for entry in entries:
            batch.put_file(directory / entry["name"], f"{base}/{entry['name']}")
    verify_remote_files(volume, base, entries)
    try:
        with volume.batch_upload(force=False) as batch:
            batch.put_file(io.BytesIO(canonical_json(manifest)), f"{CACHE_ROOT}/manifest.json")
    except Exception:
        # A concurrent builder may have published first, or the response may
        # have been lost after commit. Accept only a validated committed set.
        existing = read_manifest(volume)
        if existing is None:
            raise
        return existing
    return read_manifest(volume)


def fetch(volume, manifest, directory):
    """Stream and hash all wheel bytes before publishing a local manifest."""
    directory = directory.resolve()
    directory.parent.mkdir(parents=True, exist_ok=True)
    marker = directory / "manifest.json"
    if marker.exists():
        if json.loads(marker.read_bytes()) != manifest:
            raise ValueError("Destination contains a different wheel generation")
        if inspect_wheels(directory) == manifest["files"]:
            return
        raise ValueError("Destination wheel bytes do not match manifest")
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise ValueError("Fetch destination must be empty")
    base = f"{CACHE_ROOT}/{manifest['generation']}"
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        staging = Path(tmp) / "wheels"
        staging.mkdir()
        for entry in manifest["files"]:
            name = entry["name"]
            target = staging / name
            with target.open("wb") as out:
                for chunk in volume.read_file(f"{base}/{name}"):
                    out.write(chunk)
            if target.stat().st_size != entry["size"] or sha256_file(target) != entry["sha256"]:
                raise ValueError(f"Wheel integrity failure: {name}")
        if inspect_wheels(staging) != manifest["files"]:
            raise ValueError("Wheel manifest mismatch")
        # Publish only a verified complete local set.
        (staging / "manifest.json").write_bytes(canonical_json(manifest))
        if directory.exists():
            directory.rmdir()
        staging.rename(directory)


def run(*args, cwd=None):
    subprocess.run(args, cwd=cwd, check=True)


def pinned_clone(dockerfile, repo, destination, ref_arg, commit):
    old = (
        'RUN git clone --recursive --depth 1 --branch "${' + ref_arg + '}" \\\n'
        '        https://${GITHUB_ARTIFACTORY}/sgl-project/' + repo + '.git ' + destination
    )
    new = (
        f"RUN git init {destination} && git -C {destination} remote add origin "
        f"https://github.com/sgl-project/{repo}.git "
        f"&& git -C {destination} fetch --depth 1 origin {commit} "
        f"&& git -C {destination} checkout --detach FETCH_HEAD "
        f"&& test \"$(git -C {destination} rev-parse HEAD)\" = {commit} "
        f"&& git -C {destination} submodule update --init --recursive"
    )
    if dockerfile.count(old) != 1:
        raise ValueError(f"Upstream Dockerfile clone recipe changed: {repo}")
    return dockerfile.replace(old, new, 1)


def prepare_source(source):
    git = ("git", "-c", "core.autocrlf=false", "-c", "core.longpaths=true", "-C", str(source))
    source.mkdir()
    run(*git, "init", "--quiet")
    run(*git, "fetch", "--depth", "1", "https://github.com/sgl-project/sglang.git", RECIPE["sglang"])
    run(*git, "checkout", "--detach", "FETCH_HEAD")
    # Align source declarations with the Torch actually used to compile it.
    # This is a new source-built wheel, never a retagged upstream binary.
    kernel = source / "python/sglang/kernels/aot/pyproject.toml"
    text = kernel.read_text(encoding="utf-8")
    if text.count("torch==2.14.1") != 2:
        raise ValueError("Upstream kernel Torch declarations changed")
    kernel.write_text(text.replace("torch==2.14.1", f"torch=={RECIPE['torch']}"), encoding="utf-8", newline="\n")
    dockerfile = (source / "docker/Dockerfile.cu134").read_text(encoding="utf-8")
    dockerfile = pinned_clone(dockerfile, "DeepGEMM", "/deepgemm", "DEEPGEMM_REF", RECIPE["deepgemm"])
    dockerfile = pinned_clone(dockerfile, "DeepEP", "/deepep-source", "DEEPEP_SOURCE_REF", RECIPE["deepep"])
    # Export only wheels, not the full official inference image or build tools.
    dockerfile += """
FROM scratch AS modal_wheel_export
COPY --from=cu134_wheel_sglkernel /wheels/ /
COPY --from=cu134_wheel_deepgemm /wheels/ /
COPY --from=cu134_wheel_deepep /wheels/ /
"""
    path = source / "Dockerfile.modal-wheels"
    path.write_text(dockerfile, encoding="utf-8", newline="\n")
    return path


def build(directory, jobs):
    # Fail before cloning anything when Docker Desktop/BuildKit is unavailable.
    run("docker", "info", "--format", "{{.OSType}}/{{.Architecture}}")
    run("docker", "buildx", "version")
    with tempfile.TemporaryDirectory(prefix="sgl-cu134-") as tmp:
        source = Path(tmp) / "source"
        dockerfile = prepare_source(source)
        run("docker", "buildx", "build", "--platform", RECIPE["platform"],
            "--file", str(dockerfile), "--target", "modal_wheel_export",
            "--build-arg", f"MANYLINUX_IMAGE={RECIPE['builder']}",
            "--build-arg", f"TORCH_VERSION={RECIPE['torch']}",
            "--build-arg", f"SGL_NCCL_VERSION={RECIPE['nccl']}",
            "--build-arg", f"GDRCOPY_VERSION={RECIPE['gdrcopy']}",
            "--build-arg", f"BUILD_JOBS={jobs}", "--build-arg", f"MAX_JOBS={jobs}",
            "--build-arg", f"NVCC_THREADS={min(jobs, 4)}",
            "--output", f"type=local,dest={directory}", str(source))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", type=Path, metavar="DIR", help="Fetch the committed cache without building")
    parser.add_argument("--jobs", type=int, default=4, help="Parallel compiler jobs")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    import modal
    volume = modal.Volume.from_name(runtime_volume_name(), create_if_missing=True, version=VOLUME_VERSION)
    manifest = read_manifest(volume)
    if args.fetch:
        if manifest is None:
            parser.error("No committed wheel cache; build it first")
        fetch(volume, manifest, args.fetch)
    elif manifest is None:
        with tempfile.TemporaryDirectory(prefix="sgl-wheels-") as tmp:
            directory = Path(tmp).resolve()
            build(directory, args.jobs)
            manifest = publish(volume, directory)
    if manifest is None:
        raise RuntimeError("Wheel publication did not produce a manifest")
    print(json.dumps({"volume": runtime_volume_name(), "cache": CACHE_ROOT, **manifest}, indent=2))


if __name__ == "__main__":
    main()
