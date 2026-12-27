"""Offline checks for the explicit DiffSynth preparation contract."""
import copy
import json
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
from unittest.mock import patch, Mock
import unittest
import importlib.util
import importlib.metadata
import py_compile
import shlex

p = Path(__file__).with_name("diffsynth_prepare.py")
spec = importlib.util.spec_from_file_location("diffsynth_prepare", p)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class RepackageTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(p.with_name("diffsynth-repackage.json").read_text())

    def test_exact_official_manifest(self):
        files = prepare.validate_manifest(self.manifest)
        self.assertEqual(len(files), 11)
        self.assertEqual(sum(f["size"] for f in files), 84307175632)

    def test_duplicate_and_path_escape(self):
        for invalid in ("../model-00001.safetensors", "avatar-pro/bf16/model-00001.safetensors"):
            modified = copy.deepcopy(self.manifest)
            modified["files"][0]["path"] = invalid
            with self.assertRaises(ValueError):
                prepare.validate_manifest(modified)
        modified = copy.deepcopy(self.manifest)
        modified["files"][0]["path"] = modified["files"][1]["path"]
        with self.assertRaises(ValueError):
            prepare.validate_manifest(modified)

    def test_text_encoder_patch_removes_unchecked_bytecode_only(self):
        sys.path.insert(0, str(p.parent))
        try:
            from diffsynth_acceptance import text_encoder_patch_command, SOURCE
        finally:
            sys.path.pop(0)
        command = text_encoder_patch_command()
        self.assertNotIn("\n", command)
        self.assertNotIn("\r", command)
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "vidu_s3_text_encoder.py"
            source.write_text('config._attn_implementation = "sdpa"\n', encoding="utf-8")
            old_bytecode = Path(py_compile.compile(str(source),
                                invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH))
            unrelated = old_bytecode.with_name("unrelated.cpython.pyc")
            unrelated.write_bytes(b"other")
            distribution = SimpleNamespace(
                read_text=lambda name: json.dumps({"vcs_info": {"commit_id": SOURCE}}),
                locate_file=lambda name: source)
            with patch.object(importlib.metadata, "distribution", return_value=distribution):
                exec(shlex.split(command)[2], {})
            self.assertEqual(source.read_text(), 'config._attn_implementation = "eager"\n')
            self.assertFalse(old_bytecode.exists())
            self.assertTrue(unrelated.exists())

    def test_file_digest(self):
        with tempfile.TemporaryDirectory() as root:
            sample = Path(root)/"test"
            sample.write_bytes(b"abc")
            self.assertEqual(prepare.file_sha(sample),
                             "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

    def test_failed_sdk_preserves_parts_without_publication(self):
        item = {"path": "avatar-pro/quantized/model-00001-of-00011.safetensors",
                "size": 3, "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            volume = Mock()
            modal = SimpleNamespace(Volume=SimpleNamespace(from_name=Mock(return_value=volume)))
            def failure(*args, **kwargs):
                partial = Path(kwargs["local_dir"]) / (item["path"] + "_0_2")
                partial.parent.mkdir(parents=True, exist_ok=True)
                partial.write_bytes(b"ab")
                raise RuntimeError("simulated slow range")
            sdk = SimpleNamespace(HubApi=Mock(return_value=SimpleNamespace(download_file=failure)))
            with patch.dict(sys.modules, {"modal": modal, "modelscope_hub": sdk}), patch.object(prepare, "CACHE", str(root)):
                receipt = prepare.download_shard(item)
            self.assertEqual(receipt["status"], "failed")
            self.assertTrue(receipt["staging_committed"])
            self.assertTrue((root / ".sdk-staging" / (item["path"] + "_0_2")).is_file())
            self.assertFalse((root / item["path"]).exists())
            volume.commit.assert_called_once()

    def test_verified_sdk_output_publishes_once(self):
        item = {"path": "avatar-pro/quantized/model-00001-of-00011.safetensors",
                "size": 3, "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            volume = Mock()
            modal = SimpleNamespace(Volume=SimpleNamespace(from_name=Mock(return_value=volume)))
            def success(*args, **kwargs):
                file = Path(kwargs["local_dir"]) / item["path"]
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"abc")
                return file
            sdk = SimpleNamespace(HubApi=Mock(return_value=SimpleNamespace(download_file=success)))
            with patch.dict(sys.modules, {"modal": modal, "modelscope_hub": sdk}), patch.object(prepare, "CACHE", str(root)):
                receipt = prepare.download_shard(item)
                reused = prepare.download_shard(item)
            self.assertEqual(receipt["status"], "downloaded")
            self.assertEqual(reused["status"], "reused")
            self.assertEqual((root / item["path"]).read_bytes(), b"abc")
            sdk.HubApi.assert_called_once()
            volume.commit.assert_called_once()


if __name__ == "__main__":
    unittest.main()
