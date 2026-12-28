"""Offline contracts for model discovery and serving boundaries."""
import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from runtime.config.catalog import catalog
from runtime.serving.engine_auth import auth_command, requires_proxy_auth_for_spec

ROOT = Path(__file__).resolve().parents[1]


class RuntimeBoundaries(unittest.TestCase):
    def test_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, file in [("audio-111-one", "decision.json"), ("audio-111-two", "model.json")]:
                directory = Path(tmp, "models", name)
                directory.mkdir(parents=True)
                (directory / file).write_text(json.dumps({
                    "service": name[10:], "env": {"SECRET": "hidden"},
                    "download_policy": "archived"}))
            self.assertEqual(len(catalog(root=tmp)), 2)
            with self.assertRaises(ValueError):
                catalog("audio-111", root=tmp)
            with self.assertRaises(ValueError):
                catalog("999", root=tmp)
            row = catalog("one", root=tmp)
            self.assertTrue(row["archived"])
            self.assertNotIn("env", row)
            self.assertEqual(row, catalog("audio-111-one", root=tmp))

    def test_cli_without_workflow(self):
        code = """
import runpy, sys
sys.argv = ['run.py', 'inspect', '023']
runpy.run_path('run.py', run_name='__main__')
assert not {'pipeline', 'orchestration', 'modal'} & sys.modules.keys()
"""
        result = subprocess.check_output([sys.executable, "-c", code], cwd=ROOT)
        row = json.loads(result)
        self.assertEqual(row["service"], "qwen4-35b-basalt")
        self.assertNotIn("api_key_secret", row)

    def test_dependencies(self):
        for file, forbidden in [("orchestration/sdk.py", "pipeline"),
                                ("runtime/serving/llm_runtime.py", "runtime.serving.model_runtime")]:
            tree = ast.parse((ROOT / file).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertFalse((node.module or "").startswith(forbidden))
                if isinstance(node, ast.Import):
                    self.assertFalse(any(x.name.startswith(forbidden) for x in node.names))

    def test_auth(self):
        owner = SimpleNamespace()
        self.assertTrue(requires_proxy_auth_for_spec({}))
        self.assertFalse(requires_proxy_auth_for_spec({"api_key_secret": "configured"}))
        self.assertIn("--middleware", auth_command(["vllm"], "example", owner))
        with self.assertRaises(ValueError):
            auth_command(["basalt"], "two\nlines", owner)
        args = auth_command(["basalt"], "example", owner)
        key = Path(owner._api_key_file)
        try:
            self.assertEqual(key.read_text().strip(), "example")
            self.assertNotIn("example", args)
            self.assertIn("--image-remote-only", args)
        finally:
            key.unlink(missing_ok=True)
