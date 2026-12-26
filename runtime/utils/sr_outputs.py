"""Download standalone super-resolution results without truncating past runs."""
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from runtime.utils.files import atomic_json, download_volume_file, replace_with_retry


def collect_sr_outputs(volume, output_key, destination, result, log_suffix):
    log_key = str(PurePosixPath(output_key).with_suffix(log_suffix))
    if result.get("output_key") != output_key or result.get("log_key") != log_key:
        raise ValueError("Super-resolution receipt does not match requested output")
    size = result.get("output_bytes")
    if type(size) is not int or size <= 0:
        raise ValueError("Expected a positive output_bytes in the worker receipt")
    destination = Path(destination)
    metrics = destination.with_suffix(".metrics.json")
    log = destination.with_suffix(log_suffix)
    if destination in (metrics, log):
        raise ValueError("Output video and sidecar paths must be different")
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
        for name, target in (("video", destination), ("log", log), ("metrics", metrics)):
            replace_with_retry(stage / name, target)
    return metrics
