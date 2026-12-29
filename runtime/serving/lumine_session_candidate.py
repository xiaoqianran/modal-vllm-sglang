"""Opt-in Sessioned Server candidate, separate from the direct SASH catalog.

Do not enable GPU snapshots or share one process between different owners.
The candidate requires a session-aware client and cloud protocol acceptance.
"""
import json
from pathlib import Path
import socket
import subprocess
import threading
import time

import modal

from runtime.config.model_cache import command_argv, verify_cache
from runtime.config.model_spec import validate
from runtime.config.storage import VOLUME_MOUNT, VOLUME_SUB_PATH, runtime_volume_name
from runtime.serving.image_builder import build_image
from runtime.serving.process_lifecycle import stop_process
from runtime.utils.files import read_json


APP_NAME = "lumine2-sash-sessioned-experiment"
WRAPPER_MODULE = "runtime.serving.lumine_session_guard"


def guarded_argv(spec, paths):
    """Retain the validated wheels engine argv; replace only the ASGI entrypoint."""
    argv = command_argv(spec, paths)
    if argv[2:5] != ["python", "-m", "sash.server"]:
        raise ValueError("Unexpected SASH native startup command")
    argv[4] = WRAPPER_MODULE
    return argv


def wait_for_listen(process, port, *, timeout):
    """Wait for the native engine's port without sending a fake session request."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"SASH exited during startup: {process.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                if process.poll() is None:
                    return
        except OSError:
            pass
        time.sleep(min(0.25, max(0, deadline - time.monotonic())))
    raise TimeoutError("SASH port did not become ready")


class GpuObservation:
    """Bounded telemetry; no CUDA context allocation in the parent process."""
    def __init__(self):
        self.done = threading.Event()
        self.peak = 0
        self.thread = None

    def sample(self):
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,uuid",
             "--format=csv,noheader,nounits"], text=True, timeout=5
        ).strip().splitlines()
        if len(raw) != 1 or "PRO 6000" not in raw[0]:
            raise RuntimeError("Unexpected GPU assignment")
        name, driver, total, used, uuid = (x.strip() for x in raw[0].split(","))
        self.peak = max(self.peak, int(used))
        return {"gpu":name, "driver":driver, "memory_total_mib":int(total),
                "memory_used_mib":int(used), "gpu_uuid":uuid, "peak_memory_used_mib":self.peak}

    def start(self):
        print(json.dumps({"event":"sessioned_gpu_actual",**self.sample()}),flush=True)
        def monitor():
            last = time.monotonic()
            while not self.done.wait(0.25):
                try:
                    row = self.sample()
                    if time.monotonic()-last >= 3:
                        print(json.dumps({"event":"sessioned_gpu_observation",**row}),flush=True)
                        last=time.monotonic()
                except Exception:
                    pass
        self.thread = threading.Thread(target=monitor,daemon=True)
        self.thread.start()

    def stop(self):
        self.done.set()
        if self.thread is not None:
            self.thread.join(timeout=6)
        print(json.dumps({"event":"sessioned_gpu_peak","peak_memory_used_mib":self.peak}),flush=True)


class SessionedSash:
    @modal.enter()
    def start(self):
        spec = validate(read_json(Path("/opt/model.json")))
        paths, fingerprint = verify_cache(spec, phase="sessioned_engine_start")
        started = time.monotonic()
        self.observation = GpuObservation()
        self.observation.start()
        try:
            self.process = subprocess.Popen(guarded_argv(spec, paths))
            wait_for_listen(self.process, spec["port"], timeout=spec["startup_timeout"] - 60)
        except BaseException:
            self.stop_native()
            raise
        print(f"SASH sessioned port ready; model={fingerprint}; "
              f"startup={time.monotonic() - started:.3f}s", flush=True)

    @modal.exit()
    def stop(self):
        self.stop_native()

    def stop_native(self):
        try:
            if getattr(self, "process", None) is not None:
                stop_process(self.process)
        finally:
            if getattr(self, "observation", None) is not None:
                self.observation.stop()


def create_candidate(config_path, *, native_overlap_probe=False):
    spec = validate(read_json(Path(config_path)))
    if (spec.get("deployment_profile") != "sash-wheels"
            or spec.get("stateful_session") is not True
            or spec.get("memory_snapshot", "off") != "off"
            or spec.get("gpu") != "RTX-PRO-6000"
            or spec.get("api_key_secret") is not None):
        raise ValueError("Candidate requires validated single PRO6000 SASH wheels without snapshots")
    app = modal.App("lumine2-sash-sessioned-overlap-acceptance" if native_overlap_probe else APP_NAME)
    image = build_image(spec, offline=True).add_local_file(
        str(config_path), "/opt/model.json", copy=False
    )
    volume = modal.Volume.from_name(runtime_volume_name(), create_if_missing=False)
    server = app.server(
        image=image, gpu=spec["gpu"], cpu=spec["cpu"], memory=spec["memory"],
        env={"LUMINE_SESSIONED_EXPERIMENT": "1",
             "LUMINE_NATIVE_OVERLAP_PROBE": "1" if native_overlap_probe else "0"},
        port=spec["port"], startup_timeout=spec["startup_timeout"],
        volumes={VOLUME_MOUNT: volume.with_mount_options(
            read_only=True, sub_path=VOLUME_SUB_PATH)},
        min_containers=0, max_containers=1, buffer_containers=0,
        target_concurrency=1, max_concurrency=1,
        scaledown_window=spec["scaledown_window"],
        unauthenticated=False, restrict_modal_access=True,
        enable_memory_snapshot=False,
        serialized=False,
    )(modal.sessioned()(SessionedSash))
    return app, server
