"""Enforce executor boundaries, including imports inside function bodies."""
import ast
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from run import main as run_cli
from pipeline import s01_build_plan as runner
from orchestration import sdk

ROOT = Path(__file__).resolve().parents[1]


class DependencyTests(unittest.TestCase):
    def test_lower_layers_do_not_import_upper_layers(self):
        allowed = {
            "protocol": set(),
            "job_state": {"model_capabilities", "state", "protocol"},
            "collection": {"delivery", "job_state"},
            "sdk": {"job_state", "model_capabilities", "state", "protocol", "submissions", "sdk_session", "input_store"},
            "sdk_session": set(),
            "input_store": {"state"},
            "input_audit": set(),
            "execution": {"collection", "sdk", "state", "protocol", "model_capabilities", "workflow_recovery", "input_store"},
            # deployment_state is a lower-level version helper used only for
            # legacy recovery; active item predicates belong to state.
            "scheduler": {"collection", "execution", "sdk", "state", "protocol", "provisioning", "monitor", "workflow_recovery", "input_store", "deployment_state", "scaling"},
            "state": set(),
            "workflow_recovery": {"model_capabilities", "protocol", "input_store"},
            "storage_gc": {"workflow_recovery", "input_store"},
            "provisioning": {"protocol", "state", "deployment_state", "leases"},
        }
        for module, dependencies in allowed.items():
            tree = ast.parse((ROOT / "orchestration" / (module + ".py")).read_text(encoding="utf-8"))
            imports = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    name = node.module or ""
                    if node.level or name == "orchestration":
                        imports.update(alias.name.split(".")[0] for alias in node.names)
                    elif name.startswith("orchestration."):
                        imports.add(name.split(".")[1])
                elif isinstance(node, ast.Import):
                    imports.update(alias.name.split(".")[1] for alias in node.names
                                   if alias.name.startswith("orchestration."))
            with self.subTest(module=module):
                self.assertLessEqual(imports, dependencies)

    def test_imports_in_fresh_processes(self):
        modules = ("orchestration.sdk", "pipeline.s02_submit_shots", "pipeline.s03_run_shot", "pipeline.deploy_shot", "run")
        for order in (modules, reversed(modules)):
            code = "import importlib; " + "; ".join(
                f"importlib.import_module('{name}')" for name in order)
            result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_worker_cli_routes_to_cloud_client(self):
        with patch("sys.argv", ["orchestration", "worker", "--poll", "3"]), \
                patch("pipeline.s02_submit_shots.worker") as worker:
            run_cli()
        worker.assert_called_once_with(ROOT / "outputs", poll=3)

    def test_worker_cli_can_limit_a_single_task(self):
        with patch("sys.argv", ["orchestration", "worker", "--poll", "3",
                                "--task", "021-minimax-cinematic-atlas-12"]), \
                patch("pipeline.s02_submit_shots.worker") as worker:
            run_cli()
        worker.assert_called_once_with(
            ROOT / "outputs", poll=3, task_name="021-minimax-cinematic-atlas-12")

    def test_backend_reuses_model_handle_for_same_spec(self):
        from unittest.mock import Mock

        class Registry(dict):
            """Fake Modal Dict with atomic claim and normal key assignment."""
            def put(self, key, value, skip_if_exists=False):
                if skip_if_exists and key in self:
                    return False
                self[key] = value
                return True

        from unittest.mock import patch
        with patch("runtime.serving.modal_setup.model_volume", return_value=Mock()):
            backend = sdk.Backend()
        backend.modal = Mock()
        backend.modal.Dict.from_name.return_value = Registry()
        backend.models = {}
        from tests.test_model_service import SPEC
        spec = {**SPEC, "app_name": "example-app", "modal_class": "Model"}
        first = {"id": "one", "prompt": "lake", "seed": 1}
        first_call = backend.submit(spec, first, "prefix", "cache")
        self.assertEqual(backend.submit(spec, first, "prefix", "cache"), first_call)
        backend.submit(spec, {"id": "two", "prompt": "shore", "seed": 2}, "prefix", "cache")
        backend.modal.Cls.from_name.assert_called_once_with("example-app", "Model")
        self.assertEqual(backend.modal.Cls.from_name.return_value.return_value.generate_one.spawn.call_count, 2)
