"""Local-only contract tests; no Modal service, credentials or weights required."""
import asyncio
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import modal

from runtime.config.model_spec import validate
from runtime.serving.environment_probe import compiler_sample, validate_benchmark
from runtime.utils.files import read_json
from tools.compare_environments import CASES, PILOT, execute, main, plan, prime_info


class EnvironmentComparisonTests(unittest.TestCase):
    def test_arms_reuse_the_original_workload(self):
        rows = [plan(a, "qa", "us-east", "B" if a == "D" else None) for a in "ABCD"]
        self.assertEqual(1, len({p["workload_id"] for _, p in rows}))
        self.assertEqual(4, len({p["recipe_id"] for _, p in rows}))
        self.assertTrue(rows[0][0]["image"].endswith("29d77930a3664fd626c3def37ed2f296be71a1d2b8676ac5421e2f78a3f4805a"))
        self.assertNotIn("uv_packages", rows[0][0])
        self.assertNotIn("env", rows[0][0])
        self.assertEqual(rows[1][0], rows[2][0])
        self.assertEqual(rows[1][0], validate(read_json(PILOT)))
        self.assertEqual(4, len(CASES))
        self.assertEqual({42}, {c["seed"] for c in CASES})
        self.assertNotEqual(rows[0][1]["workload_id"], plan("A", "qa", "eu-west")[1]["workload_id"])

    def test_snapshot_never_auto_executes(self):
        with patch("tools.compare_environments.execute") as run, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                main(["033", "--arm", "D", "--snapshot-base", "B", "--experiment", "qa", "--execute"])
        run.assert_not_called()

    def test_profile_guard_precedes_cloud_io(self):
        with patch.dict("os.environ", {}, clear=True), patch("tools.compare_environments.execute") as run:
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                main(["033", "--arm", "A", "--experiment", "qa", "--execute", "--profile", "no",
                      "--environment", "main", "--output", "should-not-exist"])
        run.assert_not_called()

    def test_no_forged_primer(self):
        _, p = plan("C", "qa", "us-east")
        for candidate in ({}, {"status": "failed"}, {**p, "status": "passed"}):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                prime_info(candidate, p)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "null.json"
            path.write_text("null")
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                main(["033", "--arm", "C", "--experiment", "qa", "--prime-from", str(path)])

    def test_no_production_manifest_can_enable_side_effects(self):
        spec, _ = plan("B", "qa", "us-east")
        with self.assertRaises(ValueError):
            validate_benchmark({**spec, "environment_benchmark": {"persistent": True}})

    def test_empty_marker_is_not_compiler_artifact(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "README").write_text("not evidence")
            (root / "empty.cubin").touch()
            with self.assertRaises(RuntimeError):
                compiler_sample(root)
            (root / "good.cubin").write_bytes(b"fixture")
            self.assertEqual(compiler_sample(root)["path"], "good.cubin")

    def test_repeat_deploy_failure_saves_partial_evidence_and_stops_owned_app(self):
        spec, p = plan("B", "qa", "us-east")
        p["target"] = ["test", "main", "model-store"]
        app = SimpleNamespace(app_id="ap-fake", deploy=SimpleNamespace(aio=AsyncMock(
            side_effect=[None, RuntimeError("injected")])), stop=SimpleNamespace(aio=AsyncMock()))
        lookup = SimpleNamespace(aio=AsyncMock(side_effect=modal.exception.NotFoundError("new unique app")))
        with TemporaryDirectory() as folder, patch("runtime.serving.model_runtime.create_app", return_value=(app, None)), \
                patch("modal.App.lookup", lookup), patch("modal.Volume.from_name"), \
                patch("runtime.tasks.job_client.remote_cache_fingerprint", return_value="fixture"):
            out = Path(folder) / "new"
            with self.assertRaisesRegex(RuntimeError, "injected"):
                asyncio.run(execute(spec, p, out, None, "us-east", "main"))
            result = read_json(out / "report.json")
        self.assertEqual("failed", result["status"])
        self.assertEqual("stop_acknowledged", result["cleanup"])
        self.assertEqual(2, app.deploy.aio.await_count)
        app.stop.aio.assert_awaited_once()
        self.assertGreaterEqual(result["metrics"]["first_deploy_s"], 0)
        self.assertIsNone(result["metrics"]["repeat_deploy_s"])
        self.assertIsNone(result["metrics"]["billed_gpu_s"])
        self.assertEqual([], result["results"])


if __name__ == "__main__":
    unittest.main()
