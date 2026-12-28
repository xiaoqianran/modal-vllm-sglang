import unittest
from pathlib import Path

from runtime.config.model_cache import command_argv
from runtime.config.model_spec import ROOT, validate
from runtime.utils.files import read_json


class PikaGpuPolicyTests(unittest.TestCase):
    def test_gpu_specific_offload_and_disabled_warmup(self):
        for path in (ROOT / "models/video-001-pika-h3-flex").glob("model*.json"):
            spec = validate(read_json(path))
            for name, expected in [
                ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "true"),
                ("NVIDIA B200", "false"), ("NVIDIA B200+", "false"),
                ("NVIDIA B300", "false"), ("NVIDIA H200", "true"),
                (None, "true"), ("NVIDIA B2000", "true"),
            ]:
                with self.subTest(config=path.name, gpu=name):
                    argv = command_argv(spec, {"model": Path("/data/model")}, gpu_name=name)
                    self.assertEqual(argv.count("--dit-cpu-offload"), 1)
                    self.assertEqual(argv[argv.index("--dit-cpu-offload") + 1], expected)
                    self.assertEqual(argv[argv.index("--warmup-mode") + 1], "off")
                    self.assertNotIn("--warmup-resolutions", argv)
                    self.assertEqual(spec["memory_snapshot"], "off")

    def test_invalid_override_is_rejected(self):
        spec = read_json(ROOT / "models/video-001-pika-h3-flex/model.json")
        spec["gpu_command_overrides"] = {"B200": {"--not-present": "false"}}
        with self.assertRaises(ValueError):
            validate(spec)


class PikaKernelCacheTests(unittest.TestCase):
    def setUp(self):
        self.spec = validate(read_json(ROOT / "models/video-001-pika-h3-flex/model.json"))
        self.identity = {
            "deployment_version": "a" * 64, "spec_hash": "b" * 64,
            "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "driver_version": "590.1", "cpu_model": "test CPU",
            "cpu_flags_hash": "c" * 64,
        }

    def test_reuses_namespace_and_separates_executable_caches(self):
        from runtime.serving.model_runtime import pika_kernel_cache_env

        env = pika_kernel_cache_env(self.spec, self.identity)
        root = env["SGLANG_CACHE_DIR"]
        self.assertTrue(root.startswith("/data/models/002-pika-h3-flex/sglang/kernel-cache/"))
        self.assertEqual(env["SGLANG_JIT_CACHE_DIR"], root + "/jit")
        self.assertEqual(env["CUDA_CACHE_PATH"], root + "/nv")
        self.assertNotEqual(env["TRITON_CACHE_DIR"], env["TORCHINDUCTOR_CACHE_DIR"])
        self.assertEqual(env, pika_kernel_cache_env(self.spec, {**self.identity, "container_id": "new"}))
        for key in self.identity:
            with self.subTest(key=key):
                self.assertNotEqual(env, pika_kernel_cache_env(self.spec, {**self.identity, key: "different"}))

    def test_unknown_hardware_or_unversioned_deployment_uses_existing_defaults(self):
        from runtime.serving.model_runtime import pika_kernel_cache_env

        for key in self.identity:
            self.assertEqual({}, pika_kernel_cache_env(self.spec, {**self.identity, key: None}))
        self.assertEqual({}, pika_kernel_cache_env(self.spec, {**self.identity, "deployment_version": "manual"}))
        self.assertEqual({}, pika_kernel_cache_env({**self.spec, "service": "moss"}, self.identity))


    def test_engine_subprocess_receives_cache_environment_or_falls_back(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from runtime.serving.model_runtime import ModelRuntime, pika_kernel_cache_env

        expected = pika_kernel_cache_env(self.spec, self.identity)
        for failure in (None, OSError("volume unavailable")):
            with self.subTest(failure=failure), \
                 patch("runtime.serving.model_runtime.snapshot_environment", return_value=self.identity), \
                 patch("runtime.serving.model_runtime.Path.mkdir", side_effect=failure) as mkdir, \
                 patch("runtime.serving.model_runtime.subprocess.Popen") as popen, \
                 patch("runtime.serving.process_lifecycle.wait_for_health") as health:
                runtime = SimpleNamespace(spec=self.spec)
                ModelRuntime._prepare_engine(runtime, {"model": Path("/data/model")})
                self.assertGreater(mkdir.call_count, 0)
                argv = popen.call_args.args[0]
                self.assertEqual(argv[argv.index("--dit-cpu-offload") + 1], "true")
                self.assertEqual(argv[argv.index("--warmup-mode") + 1], "off")
                if failure is None:
                    self.assertEqual({k: popen.call_args.kwargs["env"][k] for k in expected}, expected)
                else:
                    self.assertNotIn("env", popen.call_args.kwargs)
                health.assert_called_once()
