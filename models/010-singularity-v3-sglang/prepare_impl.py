"""Prepare pinned shared HF components, then use the repository's cache publisher."""
from concurrent.futures import ThreadPoolExecutor
import fnmatch
import hashlib
import os
from pathlib import Path, PurePosixPath
import time
from runtime.config.model_cache import cache_directory, component_specs
from runtime.config.cache_publication import publish_cache
from runtime.config.storage import VOLUME_MOUNT
from benchmark import CHECKPOINT, WEIGHT_BYTES, WEIGHT_SHA256


def check_file(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    with path.open("rb") as stream:
        if item["lfs_sha256"]:
            return hashlib.file_digest(stream, "sha256").hexdigest() == item["lfs_sha256"]
        digest = hashlib.sha1()
        digest.update(f"blob {item['size']}\0".encode("ascii"))
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        return digest.hexdigest() == item["blob_id"]


def metadata(config, info):
    if info.sha != config["revision"] or info.gated not in (False, None):
        raise RuntimeError("Pinned public Hugging Face snapshot is not anonymously accessible")
    result = {}
    for f in info.siblings:
        name = f.rfilename
        if not any(fnmatch.fnmatchcase(name, p) for p in config["allow_patterns"]):
            continue
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or not f.size:
            raise RuntimeError("Invalid Hub component metadata")
        item = {"size": f.size, "lfs_sha256": getattr(f.lfs, "sha256", None), "blob_id": f.blob_id}
        if not (item["lfs_sha256"] or item["blob_id"]):
            raise RuntimeError("No model file digest")
        if name == CHECKPOINT and (item["size"], item["lfs_sha256"]) != (WEIGHT_BYTES, WEIGHT_SHA256):
            raise RuntimeError("V3 checkpoint metadata mismatch")
        result[name] = item
    if not result or any(not any(fnmatch.fnmatchcase(name,p) for name in result)
                         for p in config["required_files"]):
        raise RuntimeError("Official model metadata lacks required files")
    return result


def prepare_shared(spec, volume, *, base=None):
    from huggingface_hub import HfApi, hf_hub_download
    base = Path(base or (VOLUME_MOUNT + "/shared-hf"))
    began = time.perf_counter()
    models = {}
    for name, config in component_specs(spec).items():
        repo = config["model"]
        revision = config["revision"]
        entries = metadata(config, HfApi().model_info(repo, revision=revision, files_metadata=True, token=False))
        root = base / repo / revision
        model = root / "model"
        staging = root / "download-stage"
        model.mkdir(parents=True, exist_ok=True)
        staging.mkdir(parents=True, exist_ok=True)
        def prepare_one(pair):
            relative, item = pair
            target = model / relative
            # Never replace a possibly concurrently used shared weight.
            if target.exists():
                if not check_file(target, item):
                    raise RuntimeError(f"Invalid existing shared file: {relative}")
                return 0
            downloaded = Path(hf_hub_download(repo_id=repo, filename=relative, revision=revision,
                                              local_dir=str(staging), token=False))
            if not downloaded.resolve().is_relative_to(staging.resolve()) or not check_file(downloaded, item):
                raise RuntimeError(f"Model file checksum mismatch: {relative}")
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(downloaded, target)
            return item["size"]
        # Only one writer app is invoked by coordinator. Parallelize files, not competing writers.
        with ThreadPoolExecutor(max_workers=4) as pool:
            downloaded = sum(pool.map(prepare_one, entries.items()))
        volume.commit()
        print(f"{name}: {len(entries)} verified files, downloaded {downloaded} bytes", flush=True)
        models[name] = {"repo_id": repo, "revision": revision,
                        "files": {p: {"size": e["size"]} for p,e in entries.items()}}
    receipt = publish_cache(spec, models, base, cache_directory(spec), volume)
    return {**receipt, "seconds": time.perf_counter() - began,
            "models": models, "region": os.getenv("MODAL_REGION"), "cpu_only": True}


def prepare_remote():
    from benchmark import spec
    from runtime.serving.modal_setup import model_volume
    return prepare_shared(spec(Path("/opt/model.candidate.json")), model_volume())
