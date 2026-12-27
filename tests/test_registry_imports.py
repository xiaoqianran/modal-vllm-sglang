import asyncio
import io
import json
from contextlib import asynccontextmanager, redirect_stdout
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.compare_registry_imports import SOURCE, configure_console, inspect_log, main, repack_command, run
from tools.representative_image_recipes import audit_command, image_for_recipe, load_recipe


class RegistryImportTests(unittest.TestCase):
    def test_cpu_plan_no_cloud(self):
        output = io.StringIO()
        with redirect_stdout(output):
            main([])
        row = json.loads(output.getvalue())
        self.assertEqual(row["status"], "plan")
        self.assertEqual(row["gpu_containers"], 0)
        self.assertEqual(row["first_cache_state"], "unknown")
        self.assertIsNone(row["estargz_import_observed"])
        self.assertIsNone(row["first_observed_import_s"])

    def test_simulated_run_has_two_builds_separate_cpu_smoke_and_no_gpu(self):
        handle = lambda target: SimpleNamespace(aio=target)

        class App:
            def __init__(self, name):
                self.app_id = name

            @asynccontextmanager
            async def running(self, **kwargs):
                yield self

            @property
            def run(self):
                return handle(self.running)

            def function(self, **kwargs):
                seen.append(kwargs)
                result = {"packages": {"vllm": "0.34.0", "vllm-omni": "0.34.0"}}
                call = SimpleNamespace(object_id="fake-call", get=handle(AsyncMock(return_value=result)))
                check = SimpleNamespace(spawn=handle(AsyncMock(return_value=call)))
                return lambda fn: check

        def new_image(*args, **kwargs):
            item = SimpleNamespace(object_id="im-fake")
            item.build = handle(AsyncMock(return_value=item))
            item.entrypoint = Mock(return_value=item)
            item.env = Mock(return_value=item)
            item.add_local_python_source = Mock(return_value=item)
            return item

        seen = []
        images = Mock(side_effect=new_image)
        fake = SimpleNamespace(App=App, Image=SimpleNamespace(from_registry=images, from_id=new_image))
        receipt = {}
        args = SimpleNamespace(timeout=60, environment="main", image=SOURCE, registry_secret=None,
                               existing_id=None, named=None, import_only=False, check_id_reuse=False)
        asyncio.run(run(args, fake, receipt, lambda: None))
        self.assertEqual(images.call_count, 2)
        self.assertEqual(receipt["image_id"], "im-fake")
        self.assertTrue(receipt["build_context_closed"])
        self.assertTrue(receipt["smoke_context_closed"])
        self.assertNotEqual(receipt["build_app_id"], receipt["smoke_app_id"])
        self.assertEqual(len(seen), 1)
        self.assertIsNone(seen[0]["gpu"])
        self.assertEqual(seen[0]["max_containers"], 1)
        self.assertTrue(seen[0]["block_network"])
        self.assertFalse(seen[0]["serialized"])
        seen[0]["image"].add_local_python_source.assert_called_once_with("tools.registry_import_smoke", copy=False)

    def test_general_image_import_only_never_runs_function(self):
        @asynccontextmanager
        async def running(**kwargs):
            yield

        def existing(*args, **kwargs):
            obj = SimpleNamespace(object_id="im-imported")
            obj.build = SimpleNamespace(aio=AsyncMock(return_value=obj))
            return obj

        app = SimpleNamespace(app_id="ap-import", run=SimpleNamespace(aio=running),
                              function=Mock(side_effect=AssertionError("must not run function")))
        apps = Mock(return_value=app)
        registry = Mock(side_effect=existing)
        direct = Mock(side_effect=existing)
        fake = SimpleNamespace(App=apps, Image=SimpleNamespace(from_registry=registry, from_id=direct))
        image = "docker.io/trusted/example@sha256:" + "a" * 64
        args = SimpleNamespace(timeout=60, environment="main", image=image, registry_secret=None,
                               existing_id=None, named=None, import_only=True, check_id_reuse=True)
        receipt = {}
        snapshots = []
        asyncio.run(run(args, fake, receipt, lambda: snapshots.append(dict(receipt))))
        self.assertEqual(apps.call_count, 1)
        self.assertEqual(registry.call_count, 2)
        direct.assert_called_once_with("im-imported")
        self.assertNotIn("build_app_id", snapshots[0])
        self.assertIn("build_app_name", snapshots[0])
        app.function.assert_not_called()
        self.assertTrue(receipt["build_context_closed"])
        self.assertEqual(receipt["image_id"], "im-imported")
        self.assertIn("existing_id_lookup_s", receipt)
        self.assertNotIn("smoke_call_id", receipt)

    def test_general_import_plan(self):
        output = io.StringIO()
        with redirect_stdout(output):
            main(["--image", "docker.io/trusted/example@sha256:" + "a" * 64,
                  "--import-only", "--check-id-reuse"])
        row = json.loads(output.getvalue())
        self.assertTrue(row["import_only"])
        self.assertTrue(row["check_id_reuse"])
        self.assertIsNone(row["timeouts"]["cpu_function_s"])
        self.assertIsNone(row["cpu_ready_rpc_s"])
        self.assertEqual(row["gpu_containers"], 0)
        with self.assertRaises(SystemExit):
            main(["--check-id-reuse"])

    def test_tracked_representative_pairs_have_same_expected_capability(self):
        for family in ("vllm034", "sglang101", "torch271"):
            oci = load_recipe(family + "-oci")
            wheel = load_recipe(family + "-wheel")
            self.assertEqual(oci["audit"], wheel["audit"])
            self.assertIn("@sha256:", oci["image"])
            self.assertEqual(wheel["image"], "debian_slim")
            output = io.StringIO()
            with redirect_stdout(output):
                main(["--build-recipe", family + "-wheel", "--import-only", "--check-id-reuse"])
            self.assertEqual(json.loads(output.getvalue())["recipe"], wheel)
        with self.assertRaises(SystemExit):
            main(["--build-recipe", "unknown", "--import-only"])
        with self.assertRaises(SystemExit):
            main(["--build-recipe", "vllm034-oci"])
        with patch("runtime.serving.modal_setup.runtime_image") as builder:
            image_for_recipe(load_recipe("sglang101-wheel"))
            self.assertFalse(builder.call_args.kwargs["attach_runtime_source"])
            self.assertEqual(builder.call_args.kwargs["uv_requirements"], "sglang-1.0.1-cu134.txt")

    def test_recipe_reuses_builder_and_runs_audit_layer_without_function(self):
        @asynccontextmanager
        async def running(**kwargs):
            yield

        app = SimpleNamespace(app_id="ap-build", run=SimpleNamespace(aio=running),
                              function=Mock(side_effect=AssertionError("must not run function")))
        def image(id):
            obj = SimpleNamespace(object_id=id)
            obj.build = SimpleNamespace(aio=AsyncMock(return_value=obj))
            return obj

        base = image("im-base")
        base.run_commands = Mock(return_value=image("im-audit"))
        factory = Mock(return_value=base)
        fake = SimpleNamespace(App=Mock(return_value=app),
                               Image=SimpleNamespace(from_registry=Mock(side_effect=AssertionError("use common builder")),
                                                     from_id=Mock(return_value=base)))
        recipe = load_recipe("torch271-wheel")
        args = SimpleNamespace(timeout=60, environment="main", existing_id=None, check_id_reuse=True,
                               import_only=True, recipe=recipe)
        receipt = {}
        with patch("tools.compare_registry_imports.image_for_recipe", factory):
            asyncio.run(run(args, fake, receipt, lambda: None))
        self.assertEqual(factory.call_count, 2)
        self.assertEqual(fake.App.call_count, 1)
        app.function.assert_not_called()
        self.assertEqual(receipt["image_id"], "im-base")
        self.assertEqual(receipt["package_audit_image_id"], "im-audit")
        self.assertEqual(receipt["package_audit_status"], "completed_or_cached")
        self.assertIn("first_observed_build_s", receipt)
        self.assertIn("repeat_build_s", receipt)
        self.assertNotIn("first_observed_import_s", receipt)
        command = audit_command(recipe)
        self.assertNotIn("\n", command)
        self.assertNotIn("\r", command)
        base.run_commands.assert_called_once_with(command)

    def test_corrective_existing_audit_never_reimports_base(self):
        @asynccontextmanager
        async def running(**kwargs):
            yield

        app = SimpleNamespace(app_id="ap-audit", run=SimpleNamespace(aio=running))
        audit_image = SimpleNamespace(object_id="im-audited")
        audit_image.build = SimpleNamespace(aio=AsyncMock(return_value=audit_image))
        existing = SimpleNamespace(object_id="im-base", run_commands=Mock(return_value=audit_image))
        existing.build = SimpleNamespace(aio=AsyncMock(return_value=existing))
        factory = Mock(return_value=existing)
        registry = Mock(side_effect=AssertionError("no registry import"))
        fake = SimpleNamespace(App=Mock(return_value=app),
                               Image=SimpleNamespace(from_id=factory, from_registry=registry))
        args = SimpleNamespace(timeout=120, environment="main", audit_existing_id="im-base",
                               recipe=load_recipe("torch271-wheel"))
        receipt = {}
        asyncio.run(run(args, fake, receipt, lambda: None))
        registry.assert_not_called()
        self.assertEqual(factory.call_count, 2)
        self.assertEqual(fake.App.call_count, 1)
        self.assertEqual(receipt["image_id"], "im-base")
        self.assertEqual(receipt["package_audit_image_id"], "im-audited")
        self.assertNotIn("first_observed_build_s", receipt)
        self.assertTrue(receipt["build_context_closed"])
        output = io.StringIO()
        with redirect_stdout(output):
            main(["--build-recipe", "torch271-wheel", "--audit-existing-id", "im-base", "--import-only"])
        self.assertEqual(json.loads(output.getvalue())["first_cache_state"], "not_applicable")

    def test_package_audit_marker_report_deduplicates(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "import.log"
            row = {"packages": {"torch": "2.7.1+cu128"}, "errors": []}
            line = "BENCH_ENVIRONMENT_AUDIT " + json.dumps(row)
            path.write_text(line + "\n" + line + "\n", encoding="utf8")
            self.assertEqual(inspect_log(path)["package_audits"], [row])

    def test_named_resolution_never_imports_registry_and_refuses_different_id(self):
        @asynccontextmanager
        async def running(**kwargs):
            yield

        app = SimpleNamespace(app_id="ap-resolve", run=SimpleNamespace(aio=running))
        def existing(id):
            obj = SimpleNamespace(object_id=id)
            obj.build = SimpleNamespace(aio=AsyncMock(return_value=obj))
            return obj

        direct, wrong = existing("im-expected"), existing("im-wrong")
        registry = Mock(side_effect=AssertionError("must not call registry"))
        fake = SimpleNamespace(App=lambda *a: app,
                               Image=SimpleNamespace(from_registry=registry,
                                    from_id=Mock(return_value=direct),
                                    from_name=Mock(return_value=wrong)))
        args = SimpleNamespace(timeout=60, environment="main", existing_id="im-expected", named="existing:v1")
        with self.assertRaisesRegex(RuntimeError, "expected immutable ID"):
            asyncio.run(run(args, fake, {}, lambda: None))
        registry.assert_not_called()
        direct.build.aio.assert_awaited_once_with(app)
        wrong.build.aio.assert_awaited_once_with(app)

    def test_console_accepts_unicode_modal_progress(self):
        data = io.BytesIO()
        stream = io.TextIOWrapper(data, encoding="gbk", newline="\n")
        with patch("sys.stdout", stream), patch("sys.stderr", stream):
            configure_console()
            print("\u2713")
            stream.flush()
        self.assertEqual(data.getvalue(), "\u2713\n".encode("utf-8"))

    def test_repack_direct_push_plan_preserves_digest(self):
        row = repack_command("docker.io/test/omni:esgz-v1")
        self.assertEqual(row["dockerfile"], f"FROM {SOURCE}\n")
        self.assertIn("type=registry,compression=estargz,force-compression=true,oci-mediatypes=true", row["argv"])
        for target in ("ghcr.io/test/omni:esgz", "test/omni:tag", "docker.io/test/omni", "docker.io/test/omni:bad;cmd"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                repack_command(target)

    def test_log_absence_is_unknown_not_false(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "import.log"
            path.write_text("cached image reused", encoding="utf8")
            self.assertIsNone(inspect_log(path)["estargz_import_observed"])
            path.write_text("Using estargz to speed up image pull (index loaded in 1.86s)...", encoding="utf8")
            self.assertTrue(inspect_log(path)["estargz_import_observed"])

    def test_reject_unpinned_or_unapproved_execute_options(self):
        for argv in (["--image", "vllm/vllm-omni:latest"], ["--execute"],
                     ["--execute", "--repack-target", "docker.io/test/omni:test"],
                     ["--timeout", "1201"], ["--existing-id", "im-abc"], ["--named", "name:v1"]):
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                main(argv)
