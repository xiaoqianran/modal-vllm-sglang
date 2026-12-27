import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.environment_evidence import main, summarize


def receipt(**changes):
    return dict({"experiment": "env", "workload_id": "fixed", "cache_fingerprint": "weights",
                 "recipe_id": "recipe1", "arm": "A", "app_id": "ap-a", "container_id": "ta-a",
                 "status": "passed", "metrics": {"warm_infer_s": [0, 4], "weights_s": None}},
                **changes)


class EvidenceTests(unittest.TestCase):
    def test_balances_independent_containers_and_preserves_unknown(self):
        second = receipt(container_id="ta-b", metrics={"warm_infer_s": [8] * 5, "weights_s": 0})
        group = summarize([receipt(), second])["groups"][0]
        self.assertEqual(group["metrics"]["warm_infer_s"], {"median_s": 5, "n": 2})
        self.assertEqual(group["metrics"]["weights_s"], {"median_s": 0, "n": 1})
        self.assertEqual(group["metrics"]["billed_gpu_s"], {"median_s": None, "n": 0})

    def test_rejects_mismatched_or_duplicate_observations(self):
        for change in ({}, {"experiment": "other"}, {"workload_id": "other"}, {"cache_fingerprint": "new"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize([receipt(), receipt(**change)])

    def test_missing_evidence_excluded_not_zero(self):
        for variant in ({"arm": "D", "snapshot_state": "created"}, {"arm": "C"}, {"status": "failed"}):
            out = summarize([receipt(**variant)])
            self.assertFalse(out["groups"])
            self.assertTrue(out["excluded"])

    def test_separate_cache_states_recipes_and_scope(self):
        rows = [receipt(arm="C", container_id=str(i), compile_cache_state=state,
                        recipe_id=recipe, measurement_scope=scope)
                for i, (state, recipe, scope) in enumerate([
                    ("empty", "r", "sdk"), ("primed", "r", "sdk"), ("primed", "s", "sdk"), ("primed", "r", "http")])]
        self.assertEqual(len(summarize(rows)["groups"]), 4)
        self.assertEqual(summarize([receipt(arm="D", snapshot_state="restored")])["groups"][0]["state"], "restored")

    def test_billing_requires_explicit_provider_evidence(self):
        fields = {"metrics": {"billed_gpu_s": 51}}
        for extra in ({}, {"metric_sources": {"billed_gpu_s": "task_timestamps"}, "billing_evidence": "source"},
                      {"metric_sources": {"billed_gpu_s": "modal_usage_dashboard"}}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                summarize([receipt(**fields, **extra)])
        row = receipt(**fields, metric_sources={"billed_gpu_s": "modal_billing_export"}, billing_evidence="report/app/interval")
        self.assertEqual(summarize([row])["groups"][0]["metrics"]["billed_gpu_s"]["median_s"], 51)

    def test_bad_timings_rejected(self):
        for k, v in (("first_deploy_s", float("nan")), ("jit_s", True), ("first_infer_s", -1),
                     ("warm_infer_s", 1), ("warm_infer_s", ["bad"])):
            with self.subTest(key=k), self.assertRaises(ValueError):
                summarize([receipt(metrics={k: v})])

    def test_cli_reads_local_receipt(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            path.write_text(json.dumps(receipt()), encoding="utf-8")
            output = io.StringIO()
            with redirect_stdout(output):
                main([str(path)])
            self.assertEqual(json.loads(output.getvalue())["experiment"], "env")
