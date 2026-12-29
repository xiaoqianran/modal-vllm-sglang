"""Modal GPU lifecycle and image construction shared by all model configurations.

Remote classes are module-level and imported from source (serialized=False).
The model spec is read inside the container from /opt/model.json.
"""
from contextlib import contextmanager
from runtime.config.model_directories import canonical_model_module, import_model_module
from concurrent.futures import Future
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import modal

from runtime.engines.sglang import kernel_cache_namespace, pika_kernel_cache_env, health_options as engine_health_options
from runtime.serving.image_builder import build_image
from runtime.tasks.task_identity import intent_digest
from runtime.utils.files import read_json
from runtime.config.model_spec import ROOT, validate
from runtime.config.model_cache import cache_directory, verify_cache, command_argv
from runtime.telemetry.recorder import Recorder
from runtime.serving.inference_execution import execute, publish_telemetry
from runtime.utils.outputs import validate_path_component
from runtime.serving.deployment_probe import assert_deployment_version, register_probes


def snapshot_environment(spec):
    """Small, CPU-only identity probe; never initialize CUDA in the parent."""
    evidence = {
        "container_id": os.environ.get("MODAL_TASK_ID"),
        "deployment_version": os.environ.get("MODEL_DEPLOY_VERSION", "manual"),
        "spec_hash": intent_digest(spec),
        "requested_gpu": spec.get("gpu", "RTX-PRO-6000"),
        "region": os.environ.get("MODAL_REGION"),
        "cloud": os.environ.get("MODAL_CLOUD_PROVIDER"),
        "gpu_name": None,
        "driver_version": None,
        "cpu_model": None,
        "cpu_flags_hash": None,
    }
    if evidence["container_id"]:
        try:
            cpu = {}
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                key, sep, value = line.partition(":")
                if sep and key.strip() in {"model name", "flags"}:
                    cpu.setdefault(key.strip(), value.strip())
            evidence["cpu_model"] = cpu.get("model name")
            if cpu.get("flags"):
                evidence["cpu_flags_hash"] = intent_digest(sorted(cpu["flags"].split()))
        except (OSError, UnicodeError):
            pass
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=3, check=True,
            )
            first = next((line for line in result.stdout.splitlines() if line.strip()), "")
            parts = [part.strip() for part in first.split(",", 1)]
            evidence["gpu_name"] = parts[0] if parts else None
            evidence["driver_version"] = parts[1] if len(parts) > 1 else None
        except (OSError, UnicodeError, subprocess.SubprocessError):
            pass  # Diagnostic failure must not prevent model startup.
    return evidence


def snapshot_evidence(origin, current, capture_id):
    source, target = origin.get("container_id"), current.get("container_id")
    relation = ("unknown" if not source or not target else
                "capture_origin" if source == target else "different_container")
    return {"capture_id": capture_id, "relation": relation,
            "restored_from_capture": bool(capture_id and relation == "different_container"),
            "origin": origin, "current": current,
            "gpu_matches": (origin["gpu_name"] == current["gpu_name"]
                            if origin.get("gpu_name") and current.get("gpu_name") else None),
            "driver_matches": (origin["driver_version"] == current["driver_version"]
                               if origin.get("driver_version") and current.get("driver_version") else None),
            "cpu_flags_match": (origin["cpu_flags_hash"] == current["cpu_flags_hash"]
                                if origin.get("cpu_flags_hash") and current.get("cpu_flags_hash") else None)}


def client_kernel_cache_env(spec, identity):
    module_name = spec.get("client_module")
    if not module_name:
        return {}
    namespace = kernel_cache_namespace(identity)
    if not namespace:
        return {}
    factory = getattr(import_model_module(module_name), "kernel_cache_env", None)
    if not callable(factory):
        return {}
    return factory(spec, namespace)


def serve(self):
    """The engine gateway is started by lifecycle hooks."""
    pass


class ModelRuntime:
    """Module-level, source-imported Modal class; no local spec closure."""

    def _load_spec(self):
        return validate(read_json(Path("/opt/model.json")))

    def _prepare_engine(self, paths=None):
        from runtime.serving.process_lifecycle import stop_process, wait_for_health
        from runtime.serving.pika_prefetch import start_prefetch, finish_prefetch

        spec = self.spec
        startup = spec.get("startup_timeout", 3600)
        started = time.perf_counter()
        self.process = None
        self.gateway = None
        prefetch_process = None
        self.engine_gpu_name = None
        try:
            if paths is None:
                paths, self.cache_fingerprint = verify_cache(spec, phase="engine_start")
            client_impl = import_model_module(spec["client_module"]) if spec.get("client_module") else None
            if client_impl is not None:
                prepare_paths = getattr(client_impl, "prepare_model_paths", None)
                if callable(prepare_paths):
                    paths = prepare_paths(paths)
            if spec.get("local_encoder_view"):
                from runtime.config.model_cache import local_encoder_view
                paths = {**paths, "model": local_encoder_view(paths)}
            cache_env = {}
            if spec.get("gpu_command_overrides"):
                identity = snapshot_environment(spec)
                gpu_name = identity.get("gpu_name")
                self.engine_gpu_name = gpu_name
                argv = command_argv(spec, paths, gpu_name=gpu_name)
                cache_env = pika_kernel_cache_env(spec, identity)
                print(json.dumps({
                    "event": "gpu_command_selected",
                    "service": spec["service"],
                    "gpu_name": gpu_name,
                    "overrides": {flag: argv[argv.index(flag) + 1]
                                  for rule in spec["gpu_command_overrides"].values()
                                  for flag in rule},
                }), flush=True)
            else:
                argv = command_argv(spec, paths)
            client_cache_hook = getattr(client_impl, "kernel_cache_env", None) if client_impl else None
            if callable(client_cache_hook):
                identity = snapshot_environment(spec)
                self.engine_gpu_name = identity.get("gpu_name")
                cache_env = client_kernel_cache_env(spec, identity)
            if spec.get("persistent_kernel_cache") == "vllm":
                from runtime.engines.vllm import kernel_cache_env
                identity = snapshot_environment(spec)
                self.engine_gpu_name = identity.get("gpu_name")
                cache_env = kernel_cache_env(spec, kernel_cache_namespace(identity))
            if spec.get("environment_benchmark"):
                from runtime.serving.environment_probe import configure
                cache_env, self.bench_info, self.bench_cache = configure(spec, snapshot_environment(spec))
            if cache_env:
                try:
                    for directory in set(cache_env.values()):
                        Path(directory).mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    print(json.dumps({"event": spec["service"] + "_kernel_cache_unavailable",
                                      "error": str(exc)}), flush=True)
                    if spec.get("environment_benchmark"):
                        raise
                    cache_env = {}
            if cache_env:
                print(json.dumps({"event": spec["service"] + "_kernel_cache_configured",
                                  "root": cache_env.get("SGLANG_CACHE_DIR", cache_env.get("VLLM_CACHE_ROOT"))}), flush=True)
                self.process = subprocess.Popen(argv, env={**os.environ, **cache_env})
            else:
                self.process = subprocess.Popen(argv)
            if spec.get("pika_prefetch_mib"):
                prefetch_process = start_prefetch(spec, paths, self.engine_gpu_name)
            if spec.get("client_module"):
                import_model_module(spec["client_module"]).wait_ready(self.process, spec, timeout=startup - 60)
            else:
                health_options = engine_health_options(spec)
                wait_for_health(
                    self.process,
                    f"http://127.0.0.1:{spec.get('port', 8000)}/health",
                    timeout=startup - 60, **health_options,
                )
            self.persistent_vllm_cache = bool(spec.get("persistent_kernel_cache") == "vllm" and cache_env)
            if (callable(client_cache_hook) or self.persistent_vllm_cache) and cache_env:
                from runtime.serving.modal_setup import model_volume
                from runtime.serving.llm_runtime import commit_engine_cache
                commit_engine_cache(model_volume(), spec["service"])
            if spec.get("memory_snapshot") == "gpu" and "snapshot_warmup" in spec:
                from runtime.serving.snapshot_warmup import warm_image_engine
                warm_image_engine(spec, timeout=max(1, startup - 60 - (time.perf_counter() - started)))
        except BaseException:
            if self.process is not None:
                stop_process(self.process)
            raise
        finally:
            finish_prefetch(prefetch_process)
        self.engine_initialization_seconds = time.perf_counter() - started
        print(json.dumps({
            "event": "engine_initialized",
            "service": spec["service"],
            "engine_initialization_seconds": self.engine_initialization_seconds,
            "memory_snapshot": spec.get("memory_snapshot", "off"),
        }), flush=True)

    @modal.enter(snap=False)
    def start(self):
        from runtime.serving.modal_setup import model_volume

        self.spec = self._load_spec()
        spec = self.spec
        gpu_snapshot = spec.get("memory_snapshot", "off") == "gpu"
        self.volume = model_volume()
        container_id = os.environ.get("MODAL_TASK_ID")
        from runtime.telemetry.recorder import cloud_recorder
        self.telemetry = (
            cloud_recorder(Path("/data"), container_id)
            if container_id else Recorder()
        )
        try:
            with self.telemetry.span(
                "startup",
                mode="post_snapshot_hook" if gpu_snapshot else "lazy_runtime_setup",
                cpu=spec.get("cpu", 4),
                memory_mib=spec.get("memory", 32768),
                gpu=spec.get("gpu", "RTX-PRO-6000"),
                spec_hash=intent_digest(spec),
                model=spec["model"],
                image=spec["image"],
            ) as fields:
                self._start()
                fields.update(
                    engine_initialization_seconds=self.engine_initialization_seconds,
                    initialization_is_snapshot_history=gpu_snapshot,
                    cache_fingerprint=self.cache_fingerprint,
                    snapshot_evidence=getattr(self, "snapshot_startup_evidence", None),
                )
        except BaseException:
            self._stop_lazy_gateway()
            if hasattr(self, "result_writer"):
                try:
                    self.result_writer.close()
                except Exception:
                    pass
            if hasattr(self, "delivery_wake"):
                self.delivery_wake.close()
            if hasattr(self, "resources"):
                self.resources.stop()
            try:
                if self.telemetry.writer is not None:
                    self.telemetry.writer.flush()
                    self.volume.commit()
            except Exception:
                pass
            raise

    def _start(self):
        from runtime.telemetry.sampler import ResourceMonitor
        from runtime.serving.process_lifecycle import (
            monitor_processes, stop_process, wait_for_health,
        )

        spec = self.spec
        gpu_snapshot = spec.get("memory_snapshot", "off") == "gpu"
        startup = spec.get("startup_timeout", 3600)
        started = time.perf_counter()
        self.batch_lock = threading.Lock()
        self.output_condition = threading.Condition()
        self.active_outputs = set()
        # Media publication is a runtime concern, independent of edit capability.
        if spec["kind"] in {"image", "video"}:
            from runtime.serving.preview_batch import SerializedCommitVolume
            from runtime.serving.preview_delivery import DeliveryWake
            from runtime.delivery.v3 import notify
            self.volume = SerializedCommitVolume(self.volume, can_coalesce=self._has_concurrent_outputs)
            self.delivery_wake = DeliveryWake(lambda events: [
                notify(event["id"], event["app"]) for event in events])
        if spec["kind"] in {"image", "video"}:
            from runtime.serving.preview_batch import PreviewWriter
            self.result_writer = PreviewWriter(self.volume, Path("/data"), "", None,
                                               flush_interval=0.05)
        self.video_uncertain = False
        self.engine_lock = threading.Lock()
        self.stopping = threading.Event()
        self.resources = ResourceMonitor(
            interval=spec.get("telemetry_interval", 5), recorder=self.telemetry
        )
        self.telemetry.sampler = self.resources.request
        self.resources.start()
        self.gateway = None
        if not gpu_snapshot:
            # Validate the mounted cache without starting vLLM/SGLang.
            self._cache_paths, self.cache_fingerprint = verify_cache(spec, phase="runtime_setup")
            self.process = None
            self.engine_initialization_seconds = 0.0
            self.monitor = None
            if spec["kind"] != "audio":
                from runtime.serving.inference_gateway import make_server, serve_gateway
                self.gateway_server = make_server(spec, ensure_engine=self._ensure_engine)
                self.gateway_thread = threading.Thread(target=serve_gateway, args=(self.gateway_server,), daemon=True)
                self.gateway_thread.start()
            self.startup_seconds = time.perf_counter() - started
            print(json.dumps({"event": "runtime_ready", "service": spec["service"],
                              "engine_ready": False, "startup_seconds": self.startup_seconds,
                              "cache_fingerprint": self.cache_fingerprint}), flush=True)
            return
        try:
            # Volume mutations do not invalidate Modal snapshots. Reject stale
            # captured weights rather than serving them under a new manifest.
            _, fingerprint = verify_cache(spec, phase="post_snapshot")
            if fingerprint != self.cache_fingerprint:
                raise RuntimeError(
                    "Model cache changed since engine initialization; "
                    "redeploy to rebuild snapshot"
                )
            self.snapshot_startup_evidence = snapshot_evidence(
                getattr(self, "snapshot_origin", {}), snapshot_environment(spec),
                getattr(self, "snapshot_capture_id", None))
            if self.snapshot_startup_evidence["gpu_matches"] is False:
                raise RuntimeError("GPU differs from captured snapshot; refusing engine admission")
            if spec["kind"] == "audio":
                import_model_module(spec["client_module"]).wait_ready(self.process, spec, timeout=startup - 60)
            else:
                wait_for_health(
                    self.process,
                    f"http://127.0.0.1:{spec.get('port', 8000)}/health",
                    timeout=startup - 60,
                )
                self.gateway = subprocess.Popen([
                    "python", "-m", "runtime.serving.inference_gateway",
                    "--config", "/opt/model.json",
                ])
                port = spec.get("proxy_port", spec.get("port", 8000) + 1)
                wait_for_health(self.gateway, f"http://127.0.0.1:{port}/health", timeout=120)
        except BaseException:
            if self.gateway is not None:
                stop_process(self.gateway)
            if self.process is not None:
                stop_process(self.process)
            raise

        self.monitor = monitor_processes(
            ((self.process,) if spec["kind"] == "audio" else (self.process, self.gateway)),
            self.volume, label=spec["service"], stopping=self.stopping,
            on_failure=lambda: os._exit(1),
        )
        self.startup_seconds = time.perf_counter() - started
        print(json.dumps({
            "event": "model_ready",
            "service": spec["service"],
            "container": os.environ.get("MODAL_TASK_ID"),
            "cache_fingerprint": self.cache_fingerprint,
            "startup_seconds": self.startup_seconds,
            "startup_measurement": "post_snapshot_hook",
            "engine_initialization_seconds": self.engine_initialization_seconds,
            "memory_snapshot": spec.get("memory_snapshot", "off"),
            "snapshot_capture_id": getattr(self, "snapshot_capture_id", None),
            "snapshot_evidence": getattr(self, "snapshot_startup_evidence", None),
            "resources": self.resources.snapshot(),
        }), flush=True)

    def _ensure_engine(self):
        """One shared engine for SDK and HTTP; recovery-only SDK calls bypass it."""
        from runtime.serving.process_lifecycle import monitor_processes, stop_process
        with self.engine_lock:
            if self.stopping.is_set():
                raise RuntimeError("Container is stopping")
            if self.monitor is not None:
                if self.process.poll() is not None:
                    raise RuntimeError("Engine exited")
                return
            with self.telemetry.span("startup", mode="lazy_engine_initialization") as fields:
                self._prepare_engine(self._cache_paths)
                fields["engine_initialization_seconds"] = self.engine_initialization_seconds
                try:
                    if self.stopping.is_set():
                        raise RuntimeError("Container is stopping")
                    self.monitor = monitor_processes(
                        (self.process,), self.volume, label=self.spec["service"],
                        stopping=self.stopping, on_failure=lambda: os._exit(1),
                    )
                except BaseException:
                    stop_process(self.process)
                    raise

    def _stop_lazy_gateway(self):
        if hasattr(self, "stopping"):
            self.stopping.set()
        server = getattr(self, "gateway_server", None)
        if server is not None:
            thread = getattr(self, "gateway_thread", None)
            if thread is not None and thread.is_alive():
                server.shutdown()
                thread.join(timeout=5)
            server.server_close()

    @modal.method()
    def deployment_info(self):
        """Explicit live check: starts the GPU container, but generates no media."""
        self._ensure_engine()
        spec = self.spec
        volume_name = os.environ.get("MODEL_VOLUME_NAME", "model-store")
        gpu_snapshot = spec.get("memory_snapshot", "off") == "gpu"
        observations = {}
        if spec.get("environment_benchmark"):
            from runtime.serving.environment_probe import has_files
            observations["environment_observation"] = {**self.bench_info,
                                                       "cache_has_files": has_files(self.bench_cache)}
        return {
            **observations,
            "service": spec["service"],
            "container_id": os.environ.get("MODAL_TASK_ID"),
            "spec_hash": intent_digest(spec),
            "deployment_version": os.environ.get("MODEL_DEPLOY_VERSION", "manual"),
            "volume": volume_name,
            "model_volume": volume_name,
            "cache_fingerprint": self.cache_fingerprint,
            "methods": ["generate_one", "deployment_info"] + (["preview_batch"] if spec.get("enable_image_edits") else []),
            "image": spec["image"],
            "max_inputs": spec.get("max_inputs", 1),
            "max_containers": spec.get("max_containers", 1),
            "target_inputs": spec.get("target_inputs"),
            "buffer_containers": spec.get("buffer_containers", 0),
            "sdk_inference_concurrency": 1,
            "cloud_artifacts": 1,
            "telemetry_schema_version": 1,
            "cpu": spec.get("cpu", 4),
            "memory": spec.get("memory", 32768),
            "startup_seconds": self.startup_seconds,
            "startup_measurement": "post_snapshot_hook" if gpu_snapshot else "lazy_runtime_setup",
            "engine_initialization_seconds": self.engine_initialization_seconds,
            "engine_gpu_name": getattr(self, "engine_gpu_name", None),
            "memory_snapshot": spec.get("memory_snapshot", "off"),
            "snapshot_capture_id": getattr(self, "snapshot_capture_id", None),
            "snapshot_evidence": getattr(self, "snapshot_startup_evidence", None),
            "resources": self.resources.snapshot(),
        }

    def _has_concurrent_outputs(self):
        with self.output_condition:
            return len(self.active_outputs) > 1

    @contextmanager
    def _claim_output(self, prefix, item_id):
        """Hold the local output identity until its durable publication finishes.

        The SDK SubmissionLedger owns cross-container admission. This guard
        also protects duplicate in-container calls while their writer is active.
        """
        for component in prefix.split("/"):
            validate_path_component(component)
        validate_path_component(item_id)
        key = (prefix, item_id)
        with self.output_condition:
            self.output_condition.wait_for(lambda: key not in self.active_outputs)
            self.active_outputs.add(key)
        try:
            yield
        finally:
            with self.output_condition:
                self.active_outputs.remove(key)
                self.output_condition.notify_all()

    @modal.method()
    def generate_one(self, item, prefix, expected_cache_fingerprint, expected_spec_hash,
                     expected_deployment_version=None):
        assert_deployment_version(expected_deployment_version)
        spec = self.spec
        requested = time.perf_counter()
        if expected_spec_hash != intent_digest(spec):
            raise RuntimeError(
                "Local configuration differs from deployed model.json; deploy it first"
            )
        if expected_cache_fingerprint != self.cache_fingerprint:
            raise RuntimeError("Prepared model changed; restart with the current cache")
        context = item.get("_telemetry", {})
        telemetry = self.telemetry.bind(**{
            key: context[key] for key in ("task_id", "job_key") if key in context
        })
        # Keep output ownership until the durable publication receipt arrives.
        with self._claim_output(prefix, item["id"]):
            return self._execute_one(item, prefix, telemetry, requested)

    def _ensure_video_admission(self):
        # Called only while holding batch_lock. A timed-out or ambiguously
        # accepted asynchronous job may still be running on this engine.
        if getattr(self, "video_uncertain", False):
            raise RuntimeError("Video engine acceptance uncertain; inspect the original job before restarting the container")
        self._ensure_engine()

    def _mark_video_uncertain(self):
        self.video_uncertain = True

    def _execute_one(self, item, prefix, telemetry, requested):
        spec = self.spec
        timings = {}
        metadata = Path("/data").joinpath(*prefix.split("/"), item["id"] + ".json")
        started = time.perf_counter()
        try:
            writer = getattr(self, "result_writer", None)
            if writer is not None:
                writer.check()
            print(json.dumps({
                "event": "generate_one",
                "id": item["id"],
                "prefix": prefix,
                "container": os.environ.get("MODAL_TASK_ID"),
                "input": modal.current_input_id(),
            }), flush=True)
            record = next(execute(
                spec, [item], prefix, self.volume, self.cache_fingerprint,
                recorder=telemetry, background_telemetry=True,
                ensure_engine=self._ensure_engine if spec["kind"] in {"image", "audio"} else self._ensure_video_admission,
                result_writer=writer,
                inference_lock=self.batch_lock,
                timings=timings,
                on_video_uncertain=None if spec["kind"] != "video" else self._mark_video_uncertain,
                **({"client_factory": import_model_module(spec["client_module"]).build_client}
                   if spec.get("client_module") else {}),
            ))
            # Never keep the engine slot while the bounded writer commits.
            # The output identity is still held by generate_one.
            if isinstance(record, Future):
                before = time.perf_counter()
                # Telemetry is sealed before the completed receipt. Keep the
                # full publication latency in the structured completion log.
                record = record.result()
                timings["publication_wait_seconds"] = time.perf_counter() - before
                if "batch_commit_seconds" in record:
                    timings["publication_commit_seconds"] = record["batch_commit_seconds"]
                publish_telemetry(telemetry, metadata, record, self.volume, background=True)
            print(json.dumps({
                "event": "generate_one_completed",
                "id": item["id"],
                "prefix": prefix,
                "service": spec["service"],
                "output_claim_wait_seconds": started - requested,
                "execution_seconds": time.perf_counter() - started,
                "engine_ready": self.monitor is not None,
                "resources": self.resources.snapshot(refresh=False),
                "container": os.environ.get("MODAL_TASK_ID"),
                "input": modal.current_input_id(),
                **timings,
            }), flush=True)
        except BaseException:
            try:
                if metadata.is_file():
                    publish_telemetry(
                        telemetry, metadata, read_json(metadata), self.volume,
                        background=True,
                    )
            except Exception:
                pass
            raise
        event = item.get("_delivery_v3")
        if isinstance(event, dict) and record.get("status") == "completed":
            try:
                if hasattr(self, "delivery_wake"):
                    self.delivery_wake.submit_ids([event])
                else:
                    from runtime.delivery.v3 import notify
                    notify(event["id"], event["app"])
            except Exception as exc:
                print("DELIVERY_EVENT_DEFERRED", type(exc).__name__, flush=True)
        if spec.get("environment_benchmark"):
            return {**record, "benchmark_container": os.environ.get("MODAL_TASK_ID")}
        return record

    def _preview_render(self, prompt, source, size, min_generation_area):
        from runtime.serving.inference_api import ImageGenerationClient
        client = ImageGenerationClient(f"http://127.0.0.1:{self.spec['proxy_port']}",
                                       output_directory=self.spec.get("image_output_directory"),
                                       edit_prompt_prefix=self.spec.get("edit_prompt_prefix", "<Picture 1> "))
        payload = dict(prompt=prompt, size=size, seed=42,
                       num_inference_steps=self.spec.get("defaults", {}).get("num_inference_steps", 6),
                       generator_device="cpu", response_format="b64_json")
        if min_generation_area is not None:
            payload["min_generation_area"] = min_generation_area
        return (client.generate(payload, timeout=720) if source is None
                else client.edit(payload, source, timeout=720))[0]

    @modal.method()
    def preview_batch(self, project, pairs, archive=False, expected_deployment_version=None):
        from runtime.serving.preview_batch import run_preview_batch
        from runtime.serving.preview_delivery import preview_intents, DeliveryWake, spawn_delivery
        assert_deployment_version(expected_deployment_version)
        if self.spec.get("enable_image_edits") is not True:
            raise ValueError("Image editing is disabled")
        intents = preview_intents(project, pairs) if archive else None
        wake = DeliveryWake(spawn_delivery) if archive else None
        try:
            with self.batch_lock:
                return run_preview_batch(self.volume, Path("/data"), project, pairs,
                                         self._preview_render,
                                         container_id=os.environ.get("MODAL_TASK_ID"),
                                         intents=intents, on_commit=wake.submit if wake else None)
        finally:
            if wake:
                wake.close()

    @modal.exit()
    def stop(self):
        from runtime.serving.process_lifecycle import stop_process

        self._stop_lazy_gateway()
        if hasattr(self, "result_writer"):
            try:
                self.result_writer.close()
            except Exception as exc:
                print("RESULT_WRITER_CLOSE_FAILED", type(exc).__name__, flush=True)
        if hasattr(self, "delivery_wake"):
            self.delivery_wake.close()
        if hasattr(self, "resources") and self.resources.thread.is_alive():
            self.resources.stop()
        if hasattr(self, "telemetry") and self.telemetry.writer is not None:
            self.telemetry.writer.close()
        if getattr(self, "monitor", None) is not None:
            self.monitor.join(timeout=60)
        else:
            for process in (getattr(self, "gateway", None), getattr(self, "process", None)):
                if process is not None:
                    stop_process(process)
        if getattr(self, "persistent_vllm_cache", False):
            from runtime.serving.llm_runtime import commit_engine_cache
            commit_engine_cache(self.volume, self.spec["service"])


class BenchModel(ModelRuntime):
    """SDK-only isolated environment benchmark. No public web endpoint."""

    @modal.method()
    def commit_compiler_cache(self):
        from runtime.serving.environment_probe import compiler_sample
        if not self.spec["environment_benchmark"]["persistent"]:
            raise ValueError("No persistent benchmark cache")
        sample = compiler_sample(self.bench_cache)
        self.volume.commit()
        return {"container_id": os.environ.get("MODAL_TASK_ID"), "sample": sample}


class WebModelRuntime(ModelRuntime):
    """HTTP-capable runtime; SDK-only classes do not inherit a web method."""

    serve = modal.web_server(
        port=int(os.environ.get("MODEL_RUNTIME_WEB_PORT", "8001")),
        startup_timeout=float(os.environ.get("MODEL_RUNTIME_WEB_TIMEOUT", "3600")),
        requires_proxy_auth=True,
    )(serve)


class SnapshotRuntime(ModelRuntime):
    """Snapshot-enabled variant; only this class declares a pre-snapshot hook."""

    @modal.enter(snap=True)
    def capture_engine(self):
        from uuid import uuid4
        self.spec = self._load_spec()
        capture_id = uuid4().hex
        self.snapshot_origin = snapshot_environment(self.spec)
        print(json.dumps({"event": "snapshot_capture_started",
                          "service": self.spec["service"],
                          "capture_id": capture_id,
                          "origin": self.snapshot_origin}), flush=True)
        self._prepare_engine()
        self.snapshot_capture_id = capture_id
        print(json.dumps({"event": "snapshot_capture_ready",
                          "service": self.spec["service"],
                          "capture_id": self.snapshot_capture_id,
                          "origin": self.snapshot_origin,
                          "cache_fingerprint": self.cache_fingerprint,
                          "engine_initialization_seconds": self.engine_initialization_seconds}), flush=True)


class SnapshotModelRuntime(SnapshotRuntime, WebModelRuntime):
    pass


# The non-snapshot and snapshot variants retain the same deployed class tags.
class Model(WebModelRuntime):
    pass


class Moss(WebModelRuntime):
    pass


class Pika(WebModelRuntime):
    pass


class H3(WebModelRuntime):
    pass


class Qwen38Pi(WebModelRuntime):
    pass


class Audio(ModelRuntime):
    pass


_RUNTIME_CLASSES = {cls.__name__: cls for cls in (Model, Moss, Pika, H3, Qwen38Pi, Audio)}


def create_app(config_path):
    """Register a module-level class; the remote Python imports source, not local bytecode."""
    from runtime.serving.modal_setup import model_mounts
    from runtime.config.storage import runtime_volume_name

    config_path = Path(config_path)
    spec = validate(read_json(config_path))
    volume_name = runtime_volume_name()
    app = modal.App(spec.get("app_name", "modal-model-" + spec["service"]))
    deployment_version = os.environ.get("MODEL_DEPLOY_VERSION", "manual")

    if not spec.get("environment_benchmark"):
        provision_image = (
            modal.Image.debian_slim(python_version="3.12")
            .env({
                "MODEL_DEPLOY_VERSION": deployment_version,
                "MODEL_VOLUME_NAME": volume_name,
            })
            .add_local_python_source("runtime")
        )
        register_probes(app, provision_image, deployment_version)

    startup = spec.get("startup_timeout", 3600)
    proxy_port = spec.get("proxy_port", spec.get("port", 8000) + 1)
    runtime_env = {"MODEL_VOLUME_NAME": volume_name,
                   "MODEL_DEPLOY_VERSION": deployment_version,
                   "MODEL_RUNTIME_WEB_PORT": str(proxy_port),
                   "MODEL_RUNTIME_WEB_TIMEOUT": str(startup)}
    image = build_image(spec, offline=True).add_local_file(
        str(config_path), "/opt/model.json", copy=False
    )
    for module in (spec.get("validator_module"), spec.get("client_module")):
        if module:
            relative = Path(*canonical_model_module(module).split(".")).with_suffix(".py")
            source = ROOT / relative
            if not source.is_file():
                raise FileNotFoundError(f"Missing model implementation: {source}")
            image = image.add_local_file(str(source), "/opt/" + relative.as_posix(), copy=False)

    gpu_snapshot = spec.get("memory_snapshot", "off") == "gpu"
    class_name = spec.get("modal_class", "Model")
    if gpu_snapshot:
        from runtime.serving.snapshot_classes import RUNTIME_CLASSES
    else:
        RUNTIME_CLASSES = _RUNTIME_CLASSES
    if class_name not in RUNTIME_CLASSES:
        raise ValueError(f"Unknown modal_class {class_name!r}; register a module-level runtime class")
    runtime_cls = RUNTIME_CLASSES[class_name]
    if spec.get("environment_benchmark"):
        if gpu_snapshot:
            raise ValueError("Benchmark snapshots require separate deployment and restore validation")
        runtime_cls = BenchModel
    web_enabled = issubclass(runtime_cls, WebModelRuntime)
    if web_enabled:
        runtime_cls.serve = modal.web_server(
            port=proxy_port,
            label=spec.get("endpoint_label", spec["service"] + "-serve"),
            startup_timeout=startup,
            requires_proxy_auth=True,
        )(serve)
    try:
        wrapped_cls = modal.concurrent(max_inputs=spec.get("max_inputs", 1),
                                       target_inputs=spec.get("target_inputs"))(runtime_cls)
        model_handle = app.cls(
            image=image,
            env=runtime_env,
            serialized=False,
            gpu=spec.get("gpu", "RTX-PRO-6000"),
            **({"region": spec["environment_benchmark"]["region"], "retries": 0}
               if spec.get("environment_benchmark") else {}),
            cpu=spec.get("cpu", 4),
            memory=spec.get("memory", 32768),
            volumes=model_mounts(spec),
            min_containers=0,
            max_containers=spec.get("max_containers", 1),
            buffer_containers=spec.get("buffer_containers", 0),
            scaledown_window=spec.get("scaledown_window", 30),
            enable_memory_snapshot=gpu_snapshot,
            experimental_options={"enable_gpu_snapshot": True} if gpu_snapshot else {},
            startup_timeout=startup,
            timeout=spec.get("timeout", 14400),
        )(wrapped_cls)
    finally:
        # The registration captures Modal's web-server metadata. Restore the
        # source class so multiple model apps can be created in one process.
        if web_enabled:
            del runtime_cls.serve

    return app, model_handle
