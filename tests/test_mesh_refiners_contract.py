import contextlib
import io
import json
import unittest
from unittest.mock import patch

from runtime.refiners3d import cli, common


class Contracts(unittest.TestCase):
    def test_locked_files(self):
        for model in common.MODELS:
            p = common.plan(model)
            self.assertRegex(p["source"], r"^[a-f0-9]{40}$")
            self.assertGreater(p["download_bytes"], 7_000_000_000)
            for repo in p["weights"].values():
                self.assertRegex(repo["revision"], r"^[a-f0-9]{40}$")
                for f in repo["files"].values():
                    self.assertRegex(f["sha256"], r"^[a-f0-9]{64}$")
                    self.assertGreater(f["bytes"], 0)

    def test_different_region_quality(self):
        self.assertIsNone(common.plan("hi3d")["compute_region"])
        self.assertEqual(common.plan("ultrashape")["compute_region"], "us")
        self.assertEqual(common.plan("hi3d")["quality"]["resolution"], 1536)
        self.assertEqual(common.plan("ultrashape")["quality"]["steps"], 50)

    def test_plan_never_calls_modal(self):
        out = io.StringIO()
        with patch.object(cli, "execute", side_effect=AssertionError), contextlib.redirect_stdout(out):
            cli.main(["ultrashape"])
        self.assertIs(json.loads(out.getvalue())["paid"], False)

    def test_dino_is_not_downloaded_twice(self):
        self.assertEqual(set(common.LOCK["facebook/dinov2-large"]["files"]), {"config.json"})
        self.assertEqual(common.plan("ultrashape")["download_bytes"], 7_366_231_803)

    def test_paid_gates(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            cli.main(["hi3d", "--phase", "gpu"])
        expected = {"model": "hi3d", "fingerprint": "abc", "mesh_sha256": "mesh", "workspace": "target"}
        gate = {**expected, "phase": "cpu", "passed": True}
        common.checked_gate(gate, expected)
        for key in (*expected, "passed", "phase"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                common.checked_gate({**gate, key: None}, expected)

    def test_geometry_inputs_and_inverse_transform(self):
        try:
            import numpy as np
            import trimesh
            import scipy
        except ImportError:
            self.skipTest("Optional local geometry dependencies; see runtime/refiners3d/README.md")
        from PIL import Image
        mesh = trimesh.creation.box((2, 4, 1))
        mesh.apply_translation((12, -4, 5))
        for ext in ("glb", "ply"):
            b = io.BytesIO()
            im = Image.new("RGBA", (8, 8), (255, 0, 0, 255))
            im.putpixel((0, 0), (0, 0, 0, 0))
            im.save(b, format="PNG")
            _, coarse = common.read_input(b.getvalue(), mesh.export(file_type=ext), ext)
            center, unit = common.inverse_frame(coarse)
            normalized = (coarse.vertices - center) / unit
            np.testing.assert_allclose(normalized*unit + center, coarse.vertices)
            self.assertAlmostEqual(abs(normalized).max(), .99)
            np.testing.assert_allclose(coarse.bounds, mesh.bounds)
            self.assertAlmostEqual(common.frame_evidence(coarse, mesh)["center_drift_relative"], 0.0)
            with self.assertRaisesRegex(ValueError, "left the input frame"):
                common.frame_evidence(coarse, mesh.copy().apply_translation([100, 0, 0]))
        im = Image.new("RGBA", (2, 2), (255, 255, 255, 255))
        b = io.BytesIO()
        im.save(b, format="PNG")
        with self.assertRaisesRegex(ValueError, "Transparent"):
            common.read_input(b.getvalue(), mesh.export(file_type="glb"), "glb")

    def test_hi3d_native_attention_context_covers_full_refinement(self):
        import sys
        from types import SimpleNamespace
        from runtime.refiners3d.worker import hi3d_refine
        state = {}
        @contextlib.contextmanager
        def attention_shared_state(default_attention=None):
            self.assertEqual(default_attention, "sdpa")
            state["_attention"] = default_attention
            try:
                yield
            finally:
                state.pop("_attention")
        def refine_mesh(mesh, image, **kwargs):
            self.assertEqual(state["_attention"], "sdpa")
            self.assertEqual(kwargs, dict(level=1536, max_faces=0, steps=25, seed=42))
            return "geometry"
        modules = {"shared.attention": SimpleNamespace(attention_shared_state=attention_shared_state)}
        with patch.dict(sys.modules, modules):
            out = hi3d_refine(SimpleNamespace(refine_mesh=refine_mesh), "mesh", "image", 42)
            self.assertEqual(out, "geometry")
            self.assertEqual(state, {})
            with self.assertRaises(RuntimeError):
                def fail(*args, **kwargs):
                    self.assertEqual(state["_attention"], "sdpa")
                    raise RuntimeError("refiner failure")
                hi3d_refine(SimpleNamespace(refine_mesh=fail), "mesh", "image", 42)
            self.assertEqual(state, {})

    def test_cached_cpu_keeps_sha_validation_and_never_downloads(self):
        import hashlib
        import tempfile
        import sys
        from pathlib import Path
        from types import SimpleNamespace
        from runtime.refiners3d import worker
        data = b"cached model"
        with tempfile.TemporaryDirectory() as temp:
            local = Path(temp) / "fixture.safetensors"
            local.write_bytes(data)
            spec = {"DeepBeepMeep/3D": {"revision": "a"*40, "files": {"fixture.safetensors": {
                "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}}}}
            def cached_download(repo, name, **kw):
                self.assertEqual(repo, "DeepBeepMeep/3D")
                self.assertIs(kw["local_files_only"], True)
                self.assertEqual(kw["revision"], "a"*40)
                return str(local)
            with patch.object(worker, "LOCK", spec), patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(hf_hub_download=cached_download)}):
                self.assertEqual(len(worker.paths("hi3d", True, cache_only=True)), 1)
                local.write_bytes(b"X" * len(data))
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    worker.paths("hi3d", True, cache_only=True)

    def test_cleanup_scoped_stop(self):
        from types import SimpleNamespace
        with patch("subprocess.run", side_effect=[SimpleNamespace(stdout='[{}]'), SimpleNamespace(stdout='[{"app_id":"ap-dummy","state":"ephemeral"}]'), None, SimpleNamespace(stdout='[]'), SimpleNamespace(stdout='[{"app_id":"ap-dummy","state":"stopped"}]')]) as sub:
            self.assertTrue(cli.released("ap-dummy", "dummy", "main"))
        self.assertIn("--app-id", sub.call_args_list[0].args[0])
        self.assertIn("--yes", sub.call_args_list[2].args[0])

    def test_refiner_import_ignores_unrelated_acceptance_module(self):
        import sys
        from types import SimpleNamespace
        from runtime.refiners3d.images import image_for
        # A neighboring model or test may import another acceptance.py first.
        with patch.dict(sys.modules, {"acceptance": SimpleNamespace()}), \
                patch("runtime.serving.modal_setup.runtime_image") as build:
            image_for("hi3d")
        commands=build.call_args.kwargs["commands"]
        self.assertTrue(any("WanGP.git" in cmd for cmd in commands))
        self.assertTrue(any("trimesh==4.4.7" in cmd for cmd in commands))


    def test_local_download_client_preflight(self):
        import sys
        with patch.dict(sys.modules, {"modal_benchmark.transfer": None}):
            with self.assertRaisesRegex(RuntimeError, "Local artifact transfer"):
                cli.require_transfer_client()

    def test_remote_receipt_survives_local_download_failure(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as td:
            output=Path(td)/"one.json"
            receipt={"run_id":"ultrashape-abc","app_id":"ap-test","release_verified":True,
                     "artifacts":{"mesh.glb":{"sha256":"a"*64},"mesh.ply":{"sha256":"b"*64}}}
            with patch("runtime.utils.files.download_volume_file",side_effect=RuntimeError("readback failed")):
                with self.assertRaisesRegex(RuntimeError,"readback failed"):
                    cli.collect_artifacts(None,output,receipt)
            sidecar=json.loads(cli.remote_receipt_path(output).read_text(encoding="utf8"))
            self.assertTrue(sidecar["release_verified"])
            self.assertEqual(sidecar["delivery_status"],"pending")
            self.assertEqual(sidecar["artifacts"],receipt["artifacts"])
            self.assertFalse(output.exists())
            with self.assertRaises(FileExistsError):
                cli.collect_artifacts(None,output,receipt)


if __name__ == "__main__":
    unittest.main()
