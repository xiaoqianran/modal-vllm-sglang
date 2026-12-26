"""Download standalone super-resolution results without truncating past runs."""
import os
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from runtime.utils.files import atomic_json, download_volume_file, replace_with_retry


def sr_destinations(destination, log_suffix, *, source=None, overwrite=False):
    destination = Path(destination)
    targets = (destination, destination.with_suffix(log_suffix), destination.with_suffix(".metrics.json"))
    if len(set(targets)) != len(targets):
        raise ValueError("Output video and sidecar paths must be different")
    for target in targets:
        if source is not None and target.exists() and target.samefile(source):
            raise ValueError(f"Input cannot be an output: {target}")
        if os.path.lexists(target) and not overwrite:
            raise FileExistsError(f"Output already exists: {target}; choose another name or pass --overwrite")
    return targets


def collect_sr_outputs(volume, output_key, destination, result, log_suffix, *, source=None, overwrite=False):
    log_key = str(PurePosixPath(output_key).with_suffix(log_suffix))
    if result.get("output_key") != output_key or result.get("log_key") != log_key:
        raise ValueError("Super-resolution receipt does not match requested output")
    size = result.get("output_bytes")
    if type(size) is not int or size <= 0:
        raise ValueError("Expected a positive output_bytes in the worker receipt")
    destination, log, metrics = sr_destinations(destination, log_suffix, source=source, overwrite=overwrite)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Stage the whole delivery on the destination filesystem. Transfer failure
    # leaves every prior file alone; final replacement is atomic per file.
    with TemporaryDirectory(dir=destination.parent, prefix=".sr-") as stage:
        stage = Path(stage)
        video = download_volume_file(volume, output_key, stage / "video", kind="video", max_bytes=size)
        if video["downloaded_bytes"] != size:
            raise ValueError("Downloaded video size does not match worker receipt")
        download_volume_file(volume, log_key, stage / "log")
        atomic_json(stage / "metrics", result)
        files = ((stage / "log", log), (stage / "metrics", metrics), (stage / "video", destination))
        if overwrite:
            sr_destinations(destination, log_suffix, source=source, overwrite=True)
            for staged, target in files:
                replace_with_retry(staged, target)
        else:
            # Same-filesystem links publish completed files without a race-prone
            # exists/replace pair. Publish the visible video last.
            linked = []
            try:
                for staged, target in files:
                    os.link(staged, target)
                    linked.append((staged, target))
            except OSError:
                for staged, target in reversed(linked):
                    if target.exists() and target.samefile(staged):
                        target.unlink()
                raise
    return metrics
