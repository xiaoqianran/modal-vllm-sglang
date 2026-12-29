"""Offline regression tests for pinned engines and uv-first Modal builds."""
import copy
import re
import unittest
from pathlib import Path
from unittest.mock import patch

from runtime.config.model_spec import validate
from runtime.serving.modal_setup import runtime_image, validate_cuda_lock, validate_omni_lock
from runtime.serving.model_runtime import build_image
from runtime.utils.files import read_json


ROOT = Path(__file__).resolve().parents[1]


def spec_for(directory):
    return validate(read_json(ROOT / directory / "model.json"))


class ImageBuildPolicyTests(unittest.TestCase):
    def test_cuda_lock_rejects_mixed_or_missing_torch_build(self):
        validate_cuda_lock({"torch==2.15.0+cu134", "sglang-kernel==0.4.12+cu134"}, "cu134")
        for requirements in (
            {"torch==2.14.1+cu130"},
            {"torch==2.15.0"},
            {"sglang-kernel==0.4.12+cu134"},
            {"torch==2.15.0+cu134", "sglang-kernel==0.4.11+cu130"},
            {"torch==2.15.0+cu134", "torchvision @ https://example.invalid/torchvision-0.29.1%2Bcu130-cp312-cp312-linux_x86_64.whl"},
        ):
            with self.subTest(requirements=requirements), self.assertRaisesRegex(ValueError, "CUDA lock mismatch|pin torch|pin exactly one"):
                validate_cuda_lock(requirements, "cu134")

    def test_cuda_backend_cannot_reuse_cu130_lock(self):
        spec = validate(read_json(ROOT / "models/image-001-moss-image/model.rtx-pro-6000-cu130.json"))
        with patch("runtime.serving.modal_setup.modal.Image.debian_slim") as native:
            with self.assertRaisesRegex(ValueError, "CUDA lock mismatch"):
                build_image({**spec, "uv_torch_backend": "cu134"}, offline=True)
            native.return_value.uv_pip_install.assert_not_called()

    def test_archived_registry_image_is_immutable_digest_reference(self):
        spec = spec_for("models/language-001-qwen38-pi")
        self.assertRegex(spec["image"], r"^[^\s@]+@sha256:[0-9a-f]{64}$")
        self.assertEqual(spec["download_policy"], "archived")

    def test_sglang_native_services_share_verified_binary_dependency_recipe(self):
        pika = spec_for("models/video-001-pika-h3-flex")
        minimax = spec_for("models/image-002-minimax-h3-image-sglang")
        for spec in (pika, minimax):
            with self.subTest(service=spec["service"]):
                self.assertEqual(spec["image"], "debian_slim")
                self.assertEqual(spec["python_version"], "3.12")
                self.assertEqual(spec["uv_torch_backend"], "cu130")
                self.assertEqual(spec["uv_extra_index_url"], "https://docs.sglang.ai/whl/cu130/")
                self.assertIs(spec["uv_only_binary"], True)
                self.assertEqual(len(spec["uv_packages"]), 1)
                self.assertIn("nightly-2026-11-24-1173264b58", spec["uv_packages"][0])
                self.assertRegex(spec["uv_packages"][0], r"\.whl#sha256=[0-9a-f]{64}$")
                self.assertEqual(spec["env"]["CUDA_HOME"], "/usr/local/lib/python3.12/site-packages/nvidia/cu13")
                self.assertIn('ln -s lib "$CUDA_ROOT/lib64"', spec["build_commands"][0])
                self.assertIn('ln -s libcudart.so.13 "$CUDA_ROOT/lib/libcudart.so"', spec["build_commands"][0])
                self.assertEqual(spec["command"][:4],
                                 ["python", "-m", "sglang.multimodal_gen.runtime.entrypoints.cli.main", "serve"])
        self.assertEqual(pika["uv_packages"], minimax["uv_packages"])
        self.assertEqual(pika["uv_requirements"], minimax["uv_requirements"])
        lock = ROOT / "runtime/serving/locks" / pika["uv_requirements"]
        self.assertTrue(lock.is_file())
        with patch("runtime.serving.modal_setup.modal.Image.debian_slim") as native:
            for spec in (pika, minimax):
                build_image(spec, offline=True)
            install = native.return_value.uv_pip_install
            pika_install = native.return_value.run_commands.return_value.uv_pip_install
            install.assert_called_once()
            pika_install.assert_called_once()
            self.assertEqual(install.call_args, pika_install.call_args)
            self.assertEqual(install.call_args.kwargs["requirements"], [str(lock)])
            self.assertNotIn("uv_version", install.call_args.kwargs)
            self.assertIn("--require-hashes", install.call_args.kwargs["extra_options"])
            self.assertIn("--only-binary=:all:", install.call_args.kwargs["extra_options"])
            self.assertEqual(install.call_args.kwargs["extra_index_url"], pika["uv_extra_index_url"])
        self.assertEqual(pika["build_commands"][0], minimax["build_commands"][0])
        self.assertEqual(len(minimax["build_commands"]), 1)
        self.assertEqual(len(pika["build_commands"]), 2)
        self.assertEqual(pika["apt_packages"], ["ffmpeg"])
        for path in (ROOT / "models/video-001-pika-h3-flex").glob("model*.json"):
            command = read_json(path)["build_commands"][1]
            self.assertTrue(command.startswith("python -m compileall -q -j 4 "))
            for package in ("sglang", "transformers", "diffusers"):
                self.assertIn("/site-packages/" + package, command)

    def test_pika_stable_engine_candidate_keeps_gpu_and_model_policy(self):
        root = ROOT / "models/video-001-pika-h3-flex"
        old = validate(read_json(root / "model.rtx-pro-6000-cu130.json"))
        stable = validate(read_json(root / "model.rtx-pro-6000-sglang-1.0.0-cu130.json"))
        self.assertEqual({k: v for k, v in old.items() if k not in ("uv_packages", "uv_requirements")},
                         {k: v for k, v in stable.items() if k not in ("uv_packages", "uv_requirements")})
        self.assertIn("sglang-1.0.0-cp312-cp312-manylinux_2_34_x86_64.whl#sha256=", stable["uv_packages"][0])
        self.assertEqual(stable["uv_requirements"], "sglang-1.0.0-cu130.txt")
        with patch("runtime.serving.modal_setup.modal.Image.debian_slim") as native:
            build_image(stable, offline=True)
            opts = native.return_value.run_commands.return_value.uv_pip_install.call_args.kwargs
            self.assertIn("--require-hashes", opts["extra_options"])
            self.assertIn("--only-binary=:all:", opts["extra_options"])
            self.assertEqual(opts["requirements"], [str(ROOT / "runtime/serving/locks" / stable["uv_requirements"])])

    def test_pika_december_nightly_candidate_keeps_gpu_and_model_policy(self):
        root = ROOT / "models/video-001-pika-h3-flex"
        baseline = validate(read_json(root / "model.rtx-pro-6000-cu130.json"))
        candidate = validate(read_json(root / "model.rtx-pro-6000-sglang-20261207-cu130.json"))
        fields = ("uv_packages", "uv_requirements")
        self.assertEqual({k: v for k, v in baseline.items() if k not in fields},
                         {k: v for k, v in candidate.items() if k not in fields})
        self.assertIn("nightly-2026-12-07-2d0875fb4a", candidate["uv_packages"][0])
        self.assertIn("sha256=6a9b9615ce20b64be9e843cd55336054c996bdb11eab82d5afd3210edd5469e2",
                      candidate["uv_packages"][0])
        self.assertEqual(candidate["uv_requirements"], "sglang-20261207-cu130.txt")
        with patch("runtime.serving.modal_setup.modal.Image.debian_slim") as native:
            build_image(candidate, offline=True)
            opts = native.return_value.run_commands.return_value.uv_pip_install.call_args.kwargs
            self.assertIn("--require-hashes", opts["extra_options"])
            self.assertIn("--only-binary=:all:", opts["extra_options"])

    def test_ming_uses_locked_cuda_toolchain_for_pro6000(self):
        spec = spec_for("models/image-003-ming-image-design")
        self.assertEqual(spec["gpu"], "RTX-PRO-6000")
        self.assertEqual(spec["uv_torch_backend"], "cu130")
        self.assertEqual(spec["memory_snapshot"], "off")
        self.assertEqual(spec["env"]["CUDA_HOME"], "/usr/local/lib/python3.12/site-packages/nvidia/cu13")
        lock = ROOT / "runtime/serving/locks" / spec["uv_requirements"]
        pins = lock.read_text(encoding="utf-8")
        for package in ("nvidia-cuda-nvcc", "nvidia-cuda-crt", "nvidia-nvvm"):
            self.assertRegex(pins, rf"(?m)^{package}==13\.0\.88 ")
        self.assertRegex(pins, r"(?m)^nvidia-cuda-cccl==13\.0\.85 ")
        self.assertEqual(spec["env"]["VLLM_USE_FLASHINFER_SAMPLER"], "0")
        commands = "\n".join(spec["build_commands"])
        self.assertIn('g++', spec['apt_packages'])
        for expected in ('bin/nvcc', 'lib/libcudart.so', 'sm_120a', 'cuda_toolkit.h', "['moe_backend']='triton'", "['attention_backend']='TRITON_ATTN'"):
            self.assertIn(expected, commands)

    def test_ming_layer_cu134_uses_explicit_index_with_hash_locked_wheels(self):
        spec = validate(read_json(ROOT / "models/image-003-ming-image-design-layer-sglang/model.candidate.json"))
        with patch("runtime.serving.modal_setup.modal.Image.debian_slim") as native:
            build_image(spec, offline=True)
            base = native.return_value
            if spec.get("apt_packages"):
                base = base.run_commands.return_value
            flags = base.uv_pip_install.call_args.kwargs["extra_options"]
            self.assertIn("--extra-index-url=https://download.pytorch.org/whl/cu134", flags)
            self.assertIn("--index-strategy=unsafe-best-match", flags)
            self.assertIn("--require-hashes", flags)
            self.assertIn("--only-binary=:all:", flags)
            self.assertNotIn("--torch-backend=cu134", flags)

    def test_moss_uses_native_modal_and_matching_omni_release(self):
        spec = spec_for("models/image-001-moss-image")
        self.assertEqual(spec["image"], "debian_slim")
        self.assertEqual(spec["python_version"], "3.12")
        self.assertEqual(spec["uv_packages"], ["vllm-omni==0.34.0", "vllm==0.34.0"])
        self.assertEqual(spec["uv_torch_backend"], "cu130")
        self.assertEqual(spec["gpu"], ["RTX-PRO-6000", "H100"])
        self.assertEqual(spec["memory_snapshot"], "gpu")
        self.assertEqual(spec["build_commands"][:2], ["flashinfer install-cubin-wheel", "flashinfer install-jit-cache-wheel --cuda-version 13.0 --mode minimal --sm sm120 --sm sm90a"])
        self.assertEqual(spec["apt_packages"], ["libxcb1", "libgl1", "libglib2.0-0"])
        self.assertIn("import cv2; from vllm_omni.entrypoints.cli.main import main", spec["build_commands"][2])
        self.assertIn('find_spec("vllm._C_stable_libtorch")', spec["build_commands"][2])

    def test_omni_services_share_locked_binary_recipe(self):
        moss = spec_for("models/image-001-moss-image")
        minimax = spec_for("models/image-002-minimax-h3-image-vllm")
        for field in ("image", "python_version", "uv_packages", "uv_torch_backend",
                      "uv_only_binary", "uv_requirements", "apt_packages"):
            self.assertEqual(moss[field], minimax[field], field)
        lock = ROOT / "runtime/serving/locks" / moss["uv_requirements"]
        self.assertTrue(lock.is_file())
        with patch("runtime.serving.modal_setup.modal.Image.debian_slim") as native:
            for spec in (moss, minimax):
                build_image(spec, offline=True)
            install = native.return_value.run_commands.return_value.uv_pip_install
            self.assertEqual(install.call_count, 2)
            self.assertEqual(install.call_args_list[0], install.call_args_list[1])
            self.assertEqual(install.call_args.args, ())
            self.assertEqual(install.call_args.kwargs["requirements"], [str(lock)])
            self.assertNotIn("uv_version", install.call_args.kwargs)
            self.assertEqual(install.call_args.kwargs["index_url"], "https://pypi.org/simple")
            self.assertIn("--require-hashes", install.call_args.kwargs["extra_options"])
            self.assertIn("--only-binary=flashinfer-python,torch,triton,vllm,vllm-omni",
                          install.call_args.kwargs["extra_options"])
            with self.assertRaisesRegex(ValueError, "refresh"):
                build_image({**moss, "uv_packages": ["vllm==9.9.9"]}, offline=True)
            with self.assertRaisesRegex(ValueError, "Missing engine requirements"):
                build_image({**moss, "uv_requirements": "missing.txt"}, offline=True)

    def test_apt_layer_precedes_python_and_engine_commands(self):
        with patch("runtime.serving.modal_setup.modal.Image.debian_slim") as native:
            base = native.return_value
            apt = base.run_commands.return_value
            installed = apt.uv_pip_install.return_value
            runtime_image("debian_slim", env={}, python_version="3.12",
                          apt_packages=("libgl1",), uv_packages=("torch==2.0",),
                          commands=("python -c 'import torch'",))
            base.run_commands.assert_called_once_with(
                "apt-get update && apt-get install -y --no-install-recommends libgl1 && rm -rf /var/lib/apt/lists/*")
            base.uv_pip_install.assert_not_called()
            apt.uv_pip_install.assert_called_once_with("torch==2.0")
            installed.run_commands.assert_called_once_with("python -c 'import torch'")

    def test_invalid_apt_packages_rejected(self):
        spec = spec_for("models/image-001-moss-image")
        for invalid in (None, "libgl1", ["--help"], ["libgl1; echo bad"], ["libgl1", "libgl1"], [1]):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "apt_packages"):
                validate({**spec, "apt_packages": invalid})

    def test_native_image_config_is_validated_before_any_cloud_build(self):
        spec = spec_for("models/image-001-moss-image")
        for override in (
            {"python_version": None}, {"python_version": "latest"},
            {"python_version": "3.12.1"}, {"uv_packages": []},
            {"uv_torch_backend": "auto"}, {"uv_torch_backend": "cu130 --pre"},
            {"uv_torch_backend": None}, {"image": "example/image:tag"},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                validate({**spec, **override})
        registry = spec_for("models/language-001-qwen38-pi")
        with self.assertRaises(ValueError):
            validate({**registry, "uv_torch_backend": "cu130"})
        missing_version = {k: v for k, v in spec.items() if k != "python_version"}
        with self.assertRaises(ValueError):
            validate(missing_version)

    def test_native_image_never_imports_registry(self):
        with (patch("runtime.serving.modal_setup.modal.Image.debian_slim") as native,
              patch("runtime.serving.modal_setup.modal.Image.from_registry") as registry):
            base = native.return_value
            installed = base.uv_pip_install.return_value
            cubin = installed.run_commands.return_value
            configured = cubin.run_commands.return_value
            result = runtime_image("debian_slim", env={"HF_HOME": "/data"},
                                   python_version="3.12", uv_torch_backend="cu130",
                                   uv_packages=("vllm==0.32.0", "vllm-omni==0.32.0"),
                                   commands=("flashinfer install-cubin-wheel", "flashinfer install-jit-cache-wheel --cuda-version 13.0 --mode minimal --sm sm120"))
            native.assert_called_once_with(python_version="3.12")
            registry.assert_not_called()
            base.uv_pip_install.assert_called_once_with(
                "vllm==0.32.0", "vllm-omni==0.32.0",
                extra_options="--torch-backend=cu130")
            installed.run_commands.assert_called_once_with("flashinfer install-cubin-wheel")
            cubin.run_commands.assert_called_once_with("flashinfer install-jit-cache-wheel --cuda-version 13.0 --mode minimal --sm sm120")
            configured.env.assert_called_once_with({"HF_HOME": "/data", "PYTHONPATH": "/opt"})
            self.assertIs(result, configured.env.return_value.add_local_dir.return_value)

    def test_uv_packages_are_validated_before_any_cloud_build(self):
        original = spec_for("models/image-002-minimax-h3-image-sglang")
        for invalid in (None, "sglang", [""], ["--upgrade"], [123], ["", "sglang"]):
            with self.subTest(value=invalid):
                candidate = copy.deepcopy(original)
                candidate["uv_packages"] = invalid
                with self.assertRaises(ValueError):
                    validate(candidate)

    def test_uv_install_only_applies_to_model_that_requests_it(self):
        with patch("runtime.serving.modal_setup.modal.Image.from_registry") as factory:
            image = factory.return_value.entrypoint.return_value
            result = runtime_image("example/image@sha256:" + "a" * 64, env={"HF_HOME": "/data"})
            image.uv_pip_install.assert_not_called()
            self.assertIs(result, image.env.return_value.add_local_dir.return_value)

        with patch("runtime.serving.modal_setup.modal.Image.from_registry") as factory:
            image = factory.return_value.entrypoint.return_value
            runtime_image("example/image@sha256:" + "b" * 64, env={},
                          uv_packages=("sglang[diffusion] @ git+https://github.com/sgl-project/sglang.git@abc#subdirectory=python",))
            image.env.assert_called_once_with({"SGLANG_BUILD_RUST_EXTS": "none"})
            build_env = image.env.return_value
            build_env.uv_pip_install.assert_called_once_with("sglang[diffusion] @ git+https://github.com/sgl-project/sglang.git@abc#subdirectory=python")
            build_env.uv_pip_install.return_value.env.assert_called_once()

    def test_native_wheel_only_install_uses_official_extra_index(self):
        wheel = "sglang[diffusion] @ https://example.com/sglang.whl"
        with (patch("runtime.serving.modal_setup.modal.Image.debian_slim") as native,
              patch("runtime.serving.modal_setup.modal.Image.from_registry") as registry):
            base = native.return_value
            runtime_image("debian_slim", env={}, python_version="3.12",
                          uv_packages=(wheel,), uv_torch_backend="cu130",
                          uv_extra_index_url="https://docs.sglang.ai/whl/cu130/",
                          uv_only_binary=True)
            base.env.assert_not_called()
            base.uv_pip_install.assert_called_once_with(
                wheel, extra_options="--torch-backend=cu130 --only-binary=:all:",
                extra_index_url="https://docs.sglang.ai/whl/cu130/")
            registry.assert_not_called()

    def test_wheel_policy_rejects_invalid_options(self):
        spec = spec_for("models/image-001-moss-image")
        for override in ({"uv_only_binary": "true"}, {"uv_only_binary": None},
                         {"uv_extra_index_url": "http://example.com"},
                         {"uv_extra_index_url": "https://user:secret@example.com"},
                         {"uv_extra_index_url": "https://example.com --pre"},
                         {"uv_extra_index_url": None}, {"uv_only_binary": []},
                         {"uv_only_binary": ["vllm", "vllm"]},
                         {"uv_only_binary": ["torch; echo bad"]},
                         {"uv_requirements": "../bad.txt"}, {"uv_requirements": "bad file.txt"}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                validate({**spec, **override})
        registry = spec_for("models/language-001-qwen38-pi")
        for override in ({"uv_only_binary": True}, {"uv_extra_index_url": "https://example.com/"}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                validate({**registry, **override})

    def test_model_runtime_forwards_image_options(self):
        with patch("runtime.serving.modal_setup.runtime_image") as factory:
            for directory in ("models/image-001-moss-image", "models/video-001-pika-h3-flex",
                              "models/image-002-minimax-h3-image-sglang", "models/image-002-minimax-h3-image-vllm"):
                with self.subTest(directory=directory):
                    spec = spec_for(directory)
                    build_image(spec, offline=True)
                    self.assertEqual(factory.call_args.args, ("debian_slim",))
                    kwargs = factory.call_args.kwargs
                    self.assertEqual(kwargs["python_version"], spec["python_version"])
                    self.assertEqual(kwargs["uv_torch_backend"], spec["uv_torch_backend"])
                    self.assertEqual(kwargs["uv_packages"], spec["uv_packages"])
                    self.assertEqual(kwargs["uv_only_binary"], spec.get("uv_only_binary", False))
                    self.assertEqual(kwargs["uv_extra_index_url"], spec.get("uv_extra_index_url"))
                    self.assertEqual(kwargs["commands"], spec["build_commands"])
                    self.assertEqual(kwargs["uv_requirements"], spec.get("uv_requirements"))
                    if "CUDA_HOME" in spec.get("env", {}):
                        self.assertEqual(kwargs["env"]["CUDA_HOME"], spec["env"]["CUDA_HOME"])


    def test_omni_defaults_use_compatible_shared_hash_lock(self):
        for directory in ("models/image-001-moss-image", "models/image-002-minimax-h3-image-vllm"):
            spec = validate(read_json(ROOT / directory / "model.json"))
            self.assertEqual(spec["uv_torch_backend"], "cu130")
            self.assertEqual(spec["uv_requirements"], "vllm-omni-0.34.0-cu130.txt")
            self.assertTrue(any("--cuda-version 13.0" in cmd for cmd in spec["build_commands"]))
            with patch("runtime.serving.modal_setup.modal.Image.debian_slim"):
                build_image(spec, offline=True)

    def test_omni_lock_rejects_incompatible_nightly_and_cuda(self):
        stable = {"vllm-omni==0.34.0", "vllm==0.34.0"}
        validate_omni_lock(stable, "cu130")
        validate_omni_lock({"sglang==0.5.24"}, "cu134")
        for requirements, backend in (
            (stable, "cu132"),
            ({"vllm-omni==0.34.0", "vllm==0.34.1rc1.dev341"}, "cu130"),
            ({"vllm-omni==0.34.0", "vllm @ https://example.invalid/vllm-nightly.whl"}, "cu132"),
            ({"vllm-omni==0.34.0"}, "cu130"),
            ({"vllm-omni==0.35.0", "vllm==0.35.0"}, "cu130"),
        ):
            with self.subTest(requirements=requirements, backend=backend):
                with self.assertRaisesRegex(ValueError, "Unsupported Omni compatibility"):
                    validate_omni_lock(requirements, backend)



if __name__ == "__main__":
    unittest.main()
