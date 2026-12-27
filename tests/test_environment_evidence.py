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


CACHE = dict(source="runtime_cache_manifest", reference="manifest/receipt",
             verified=True, prior_container_id="ta-origin")
SNAPSHOT = dict(source="modal_container_startup", reference="log/restore",
                verified=True, origin_container_id="ta-origin")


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
        for variant in ({"arm": "D", "snapshot_state": "created"},
                        {"arm": "D", "snapshot_state": "restored"},
                        {"arm": "D", "snapshot_state": "restored",
                         "snapshot_evidence": dict(SNAPSHOT, origin_container_id="ta-a")},
                        {"arm": "C", "compile_cache_state": "primed"},
                        {"arm": "C", "compile_cache_state": "empty", "compile_cache_evidence": dict(CACHE, verified=False)},
                        {"status": "failed"}):
            out = summarize([receipt(**variant)])
            self.assertFalse(out["groups"])
            self.assertTrue(out["excluded"])

    def test_separate_cache_states_recipes_and_scope(self):
        rows = [receipt(arm="C", container_id=str(i), compile_cache_state=state,
                        recipe_id=recipe, measurement_scope=scope, compile_cache_evidence=CACHE)
                for i, (state, recipe, scope) in enumerate([
                    ("empty", "r", "sdk"), ("primed", "r", "sdk"), ("primed", "s", "sdk"), ("primed", "r", "http")])]
        self.assertEqual(len(summarize(rows)["groups"]), 4)
        self.assertEqual(summarize([receipt(arm="D", snapshot_state="restored", snapshot_evidence=SNAPSHOT)])["groups"][0]["state"], "restored")

    def test_billing_requires_explicit_provider_evidence(self):
        fields = {"metrics": {"billed_gpu_s": 51}, "billing_scope": "app"}
        for extra in ({}, {"metric_sources": {"billed_gpu_s": "task_timestamps"}, "billing_evidence": "source"},
                      {"metric_sources": {"billed_gpu_s": "modal_usage_dashboard"}}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                summarize([receipt(**fields, **extra)])
        row = receipt(**fields, metric_sources={"billed_gpu_s": "modal_billing_export"}, billing_evidence="report/app/interval")
        self.assertEqual(summarize([row])["groups"][0]["metrics"]["billed_gpu_s"]["median_s"], 51)

    def test_bad_timings_rejected(self):
        for k, v in (("first_deploy_s", float("nan")), ("jit_s", True), ("first_infer_s", -1),
                     ("first_deploy_s", 10**450), ("warm_infer_s", 1), ("warm_infer_s", ["bad"])):
            with self.subTest(key=k), self.assertRaises(ValueError):
                summarize([receipt(metrics={k: v})])

    def test_rejects_unattributable_billing(self):
        row = receipt(metrics={"billed_gpu_s": 51}, billing_scope="app",
                      metric_sources={"billed_gpu_s": "modal_billing_export"}, billing_evidence="unique-row")
        for other in (
            receipt(container_id="other"),
            receipt(container_id="other", status="failed"),
            dict(row, container_id="other"),
            dict(row, app_id="other"),
        ):
            with self.subTest(other=other), self.assertRaises(ValueError):
                summarize([row, other])
        with self.assertRaises(ValueError):
            summarize([dict(row, billing_scope="container")])

    def test_metric_sources_must_match_within_group(self):
        rows = [receipt(container_id=str(i), metrics={"first_deploy_s": 20},
                        metric_sources={"first_deploy_s": src})
                for i, src in enumerate(("source_a", "source_b"))]
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_cli_reads_local_receipt(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            path.write_text(json.dumps(receipt()), encoding="utf-8")
            output = io.StringIO()
            with redirect_stdout(output):
                main([str(path)])
            self.assertEqual(json.loads(output.getvalue())["experiment"], "env")
