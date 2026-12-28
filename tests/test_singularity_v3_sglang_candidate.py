"""Weight-independent tests for the opt-in SGLang candidate, never remote inference."""
import hashlib
import json
import importlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from runtime.config.model_cache import command_argv
from runtime.config.model_spec import discover
from tools.download_models import plan

module = importlib.import_module("models.video-002-singularity-v3-sglang.benchmark")
# prepare_impl uses the flat /opt benchmark import inside Modal.
with patch.dict("sys.modules", {"benchmark": module}):
    prep = importlib.import_module("models.video-002-singularity-v3-sglang.prepare_impl")


class CandidateTests(unittest.TestCase):
    def test_candidate_is_not_discovered_and_pins_exact_weight(self):
        spec = module.spec()
        self.assertNotIn("singularity-v3-sglang.ref2va", discover())
        self.assertEqual(spec["components"]["singularity"]["revision"], module.REVISION)
        self.assertEqual(spec["revision"], module.BASE_REVISION)
        self.assertEqual(spec["timeout"], 1200)
        download = plan(spec)
        self.assertEqual(download["sources"][1]["repo_id"], "DataifyResearch/Minimax-h3_Singularity_V3")
        self.assertIn(module.CHECKPOINT, download["sources"][1]["include"])
        self.assertNotIn("pruned", download["sources"][1]["include"])
        self.assertNotIn("Ref2VA/transformer/*", download["sources"][0]["include"])

    def test_command_uses_hybrid_single_exact_local_checkpoint(self):
        spec = module.spec()
        argv = command_argv(spec, {"model": "/data/base", "singularity": "/data/v3"})
        self.assertEqual(argv[argv.index("--model-variant")+1], "hybrid")
        self.assertEqual(argv[argv.index("--component-weights-paths.transformer")+1], "/data/v3/"+module.CHECKPOINT)
        self.assertEqual(argv[argv.index("--backend")+1], "sglang")
        self.assertEqual(argv[argv.index("--model-id")+1], "MiniMaxAI/MiniMax-H3")
        self.assertEqual(argv[argv.index("--served-model-name")+1], "MiniMaxAI/MiniMax-H3")
        self.assertNotIn("--quantization", argv)
        self.assertNotIn("--lora-path", argv)
        self.assertEqual(argv[argv.index("--attention-backend")+1], "fa")

    def test_native_view_repairs_root_registry_without_copying_weights(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "base"
            partition = source / "Ref2VA"
            partition.mkdir(parents=True)
            modular = {"_class_name":"MiniMaxH3ModularPipeline",
                       "transformer":["diffusers","DiT",{"revision":None}]}
            (source/"model_index.json").write_text(json.dumps(modular))
            index = {"_class_name":"MiniMaxH3Pipeline","_diffusers_version":"0.32.2",
                     "_minimax_h3":{"partition":"ref2va"}, "scheduler":None}
            for name in ("text_encoder", "tokenizer", "video_vae", "audio_vae", "transformer", "processor"):
                index[name]=["diffusers","Model"]
                (partition/name).mkdir()
            native = partition/"model_index.json"
            native.write_text(json.dumps(index))
            (partition/"transformer/config.json").write_text("{}")
            weights=partition/"text_encoder/model.safetensors"
            weights.write_bytes(b"test weights")
            view=module.native_model_view(source, root/"local")
            self.assertEqual((view/"model_index.json").read_bytes(), native.read_bytes())
            self.assertEqual((view/"Ref2VA/model_index.json").read_bytes(), native.read_bytes())
            self.assertEqual((view/"text_encoder/model.safetensors").resolve(), weights.resolve())
            self.assertEqual((view/"Ref2VA/text_encoder/model.safetensors").resolve(), weights.resolve())
            self.assertTrue((view/"Ref2VA/transformer/config.json").is_file())
            self.assertNotEqual((view/"Ref2VA/transformer/config.json").resolve(),
                                (partition/"transformer/config.json").resolve())
            self.assertEqual(json.loads((source/"model_index.json").read_text()), modular)
            (view/"Ref2VA/transformer/config.json").write_text('{"local":true}')
            self.assertEqual((partition/"transformer/config.json").read_text(), "{}")

    def test_payload_uses_semantic_reference_not_keyframe(self):
        blob = b"\x89PNG\r\n\x1a\n" + b"fixture"
        with TemporaryDirectory() as directory, patch.object(module, "FIXTURE_SHA256", hashlib.sha256(blob).hexdigest()):
            path = Path(directory)/"reference.png"
            path.write_bytes(blob)
            p = module.reference_payload(module.spec(), "Use <Picture 1>.", path)
            self.assertEqual(p["conditions"], [{"type": "image", "uri": path.as_uri(), "role": "reference"}])
            self.assertEqual(p["num_inference_steps"], 50)
            self.assertEqual((p["flow_shift"], p["audio_flow_shift"]), (12.0, 3.0))
            self.assertEqual(p["target"], {"short_edge":480,"aspect_ratio":"16:9","duration_seconds":5.0})
            self.assertEqual(p["quality"], "lossless")
            path.write_bytes(blob + b"tampered")
            with self.assertRaisesRegex(ValueError, "fixture"):
                module.reference_payload(module.spec(), "Use <Picture 1>.", path)

    def test_region_rejects_broad_fallback(self):
        self.assertEqual(module.require_region("ap-southeast"), "ap-southeast")
        for region in ("ap", "us-east", "", None):
            with self.assertRaises(ValueError):
                module.require_region(region)

    def test_cpu_metadata_strict(self):
        cfg = module.spec()["components"]["singularity"]
        f = SimpleNamespace(rfilename=module.CHECKPOINT, size=module.WEIGHT_BYTES,
                          lfs=SimpleNamespace(sha256=module.WEIGHT_SHA256), blob_id="a")
        info = SimpleNamespace(sha=module.REVISION, gated=False, siblings=[f])
        self.assertEqual(prep.metadata(cfg, info)[module.CHECKPOINT]["lfs_sha256"], module.WEIGHT_SHA256)
        f.size -= 1
        with self.assertRaisesRegex(RuntimeError,"metadata mismatch"):
            prep.metadata(cfg, info)

    def test_cpu_check_file_digests_not_just_size(self):
        blob = b"test"
        with TemporaryDirectory() as directory:
            p=Path(directory)/"asset"; p.write_bytes(blob)
            item={"size":len(blob), "lfs_sha256":hashlib.sha256(blob).hexdigest(),"blob_id":None}
            self.assertTrue(prep.check_file(p,item))
            p.write_bytes(b"evil")
            self.assertFalse(prep.check_file(p,item))


if __name__ == "__main__":
    unittest.main()
