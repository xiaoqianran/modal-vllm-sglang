"""Opt-in, isolated GPU snapshot experiment for the already accepted SASH wheels."""
import json
import os
from pathlib import Path
import socket
import time

import modal

from runtime.config.model_cache import verify_cache
from runtime.config.model_spec import validate
from runtime.config.storage import VOLUME_MOUNT, VOLUME_SUB_PATH, runtime_volume_name
from runtime.serving.image_builder import build_image
from runtime.serving.lumine_session_candidate import GpuObservation, guarded_argv, wait_for_listen
from runtime.serving.lumine_snapshot_gate import StartupGate
from runtime.utils.files import read_json

APP_NAME = "lumine2-sash-sessioned-snapshot-acceptance"
FINGERPRINT = "a931ddf75b301b2ca34896ce971403676a9e694c84f6dcc26e53731c3c7cf6da"


def cpu_memory():
    result = {}
    for key in ("current", "peak"):
        path = Path("/sys/fs/cgroup/memory." + key)
        try:
            result["cpu_memory_"+key+"_mib"] = round(int(path.read_text().strip())/1048576,3)
        except (OSError, ValueError):
            result["cpu_memory_"+key+"_mib"] = None
    return result


class SnapshotObservation(GpuObservation):
    def sample(self):
        return {**super().sample(), **cpu_memory()}


class SnapshotSash:
    @modal.enter(snap=True)
    def init_before_snapshot(self):
        spec = validate(read_json(Path("/opt/model.json")))
        paths, fingerprint = verify_cache(spec, phase="snapshot_pre")
        if fingerprint != FINGERPRINT:
            raise RuntimeError("Unexpected model fingerprint")
        self.port = spec["port"]
        argv = guarded_argv(spec, paths)
        argv[4] = "runtime.serving.lumine_snapshot_gate"
        started = time.monotonic()
        obs = SnapshotObservation()
        obs.start()
        try:
            self.gate = StartupGate(argv, timeout=160)
            # The child has warmed up but cannot yet listen on the HTTP port.
            with socket.socket() as sock:
                sock.settimeout(0.5)
                if sock.connect_ex(("127.0.0.1", self.port)) == 0:
                    raise RuntimeError("Listener active before snapshot")
            pre = obs.sample()
        except BaseException:
            if getattr(self, "gate", None):
                self.gate.close()
            raise
        finally:
            obs.stop()
        if obs.thread is not None and obs.thread.is_alive():
            self.gate.close()
            raise RuntimeError("GPU monitor active at checkpoint")
        print(json.dumps({"event":"snapshot_pre_checkpoint", "fingerprint":fingerprint,
                          "native_init_s":time.monotonic()-started, **self.gate.receipt,
                          **pre, **cpu_memory()}), flush=True)

    @modal.enter(snap=False)
    def start_after_snapshot(self):
        began=time.monotonic()
        # Never reuse monitor threads or HTTP owner from a checkpoint.
        self.observation = SnapshotObservation()
        self.observation.start()
        try:
            self.gate.release()
            wait_for_listen(self.gate.process, self.port, timeout=20)
        except BaseException:
            self.stop_native()
            raise
        print(json.dumps({"event":"snapshot_post_ready","post_init_s":time.monotonic()-began,
                          **self.observation.sample(), **cpu_memory()}),flush=True)

    @modal.exit()
    def stop(self):
        self.stop_native()

    def stop_native(self):
        try:
            if getattr(self,"gate",None) is not None:
                self.gate.close()
        finally:
            if getattr(self,"observation",None) is not None:
                self.observation.stop()
            print(json.dumps({"event":"snapshot_shutdown",**cpu_memory()}), flush=True)


def create_snapshot_candidate(config_path):
    spec=validate(read_json(Path(config_path)))
    if (spec.get("deployment_profile")!="sash-wheels" or spec.get("stateful_session") is not True
            or spec.get("memory_snapshot","off")!="off" or spec.get("gpu")!="RTX-PRO-6000"
            or spec.get("api_key_secret") is not None):
        raise ValueError("Require baseline single-GPU validated SASH wheels profile")
    app=modal.App(APP_NAME)
    image=build_image(spec,offline=True).add_local_file(str(config_path),"/opt/model.json",copy=False)
    volume=modal.Volume.from_name(runtime_volume_name(),create_if_missing=False)
    server=app.server(
        image=image,gpu=spec["gpu"],cpu=spec["cpu"],memory=spec["memory"],
        env={"LUMINE_NATIVE_OVERLAP_PROBE":"1","TORCHINDUCTOR_COMPILE_THREADS":"1"},
        port=spec["port"],startup_timeout=240,
        volumes={VOLUME_MOUNT:volume.with_mount_options(read_only=True,sub_path=VOLUME_SUB_PATH)},
        min_containers=0,max_containers=1,buffer_containers=0,
        target_concurrency=1,max_concurrency=1,scaledown_window=5,
        unauthenticated=False,restrict_modal_access=True,
        enable_memory_snapshot=True,experimental_options={"enable_gpu_snapshot":True},
        serialized=False,
    )(modal.sessioned()(SnapshotSash))
    return app,server
