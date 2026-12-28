"""Offline CLI, deployment identity and legacy import contracts."""
import contextlib
import importlib
import io
import json
import sys
import unittest
from unittest.mock import patch

import run
from runtime.config.catalog import catalog


class ManagementTests(unittest.TestCase):
    def cli(self, *argv):
        with patch.object(sys, "argv", ["run.py", *argv]), contextlib.redirect_stdout(io.StringIO()) as out:
            run.main()
        return out.getvalue()

    def test_profiles_keep_target_identity(self):
        self.assertEqual(catalog("005", profile="vllm"), catalog("006"))
        self.assertEqual(catalog("006", profile="sglang"), catalog("005"))
        self.assertEqual(catalog("023", profile="basalt"), catalog("023"))
        with self.assertRaises(ValueError):
            catalog("023", profile="sglang")

    def test_dry_runs_are_local(self):
        with patch("subprocess.run") as execute:
            argv = json.loads(self.cli("deploy", "005", "--profile", "vllm", "--dry-run"))
            self.assertIn("image-002-minimax-h3-image-vllm", argv[4])
            self.assertEqual(argv[-2:], ["--strategy", "rolling"])
            for action in ("info", "stop", "logs"):
                cmd = json.loads(self.cli(action, "020", "--dry-run"))
                self.assertEqual(cmd[-2:], [action, catalog("020")["app_name"]])
            execute.assert_not_called()

    def test_archived_rejected(self):
        with patch("subprocess.run") as execute, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                self.cli("deploy", "007")
            self.assertEqual(error.exception.code, 2)
            execute.assert_not_called()

    def test_download_without_execute(self):
        with patch("tools.download_models.run") as cloud:
            self.assertIn("qwen4-35b-basalt", self.cli("download", "023"))
            cloud.assert_not_called()

    def test_legacy_module_identity(self):
        for old, new in [("s01_build_plan", "planner"), ("s02_submit_shots", "scheduler"),
                         ("s03_run_shot", "execution"), ("s04_collect_outputs", "collection")]:
            self.assertIs(importlib.import_module("pipeline." + old),
                          importlib.import_module("orchestration." + new))
