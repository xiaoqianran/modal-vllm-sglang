"""Offline contracts for the supported modal-benchmark PyPI release."""
from __future__ import annotations
from contextlib import nullcontext
from importlib import import_module
from importlib.metadata import version
from runpy import run_path
from pathlib import Path
from runtime.config.model_directories import canonical_selector
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from copy import deepcopy

from tools.download_models import cache_implementation, main, plan, run
from runtime.config.model_spec import validate
from runtime.utils.files import read_json

ROOT = Path(__file__).resolve().parents[1]


class App:
    def __init__(self):
        self.registered = []
        self.runs = 0

    def function(self, **kwargs):
        def register(fn):
            self.registered.append(kwargs)
            return SimpleNamespace(remote=Mock(side_effect=fn))
        return register

    def run(self):
        self.runs += 1
        return nullcontext()


class DownloadCliTests(TestCase):
    @patch.dict("os.environ", MODEL_VOLUME_NAME="isolated-models")
    def test_download_plan_targets_mounted_volume(self):
        spec = self.spec("models/image-001-moss-image")
        for storage, expected in (("legacy", "isolated-models"), ("shared", "isolated-models")):
            with self.subTest(storage=storage):
                self.assertEqual(plan({**spec, "model_storage": storage})["volume"], expected)

    def test_shared_lock_identity_is_delegated_to_released_downloader(self):
        # Use 1.5.3's actual Coordinator path selection with synthetic resolved
        # HF metadata. Stop at the storage boundary; no paid resources or network.
        from fnmatch import fnmatchcase
        from modal_benchmark.hf.coordinator import coordinate
        from modal_benchmark.hf.config import DownloadConfig

        scope = self.spec("models/audio-003-hunyuanvideo-foley")
        renamed = deepcopy(scope)
        renamed.update(service="different", gpu="T4", cache_directory="/data/models/other")
        renamed["components"] = dict(reversed(renamed["components"].items()))
        renamed["cache"]["allow_patterns"].reverse()

        def resolve(repo_id, revision, include, exclude):
            files = {name: {"size": 1, "sha256": None}
                     for name in ["weights.bin", "added.file", *[
                         item.replace("*", "sample") for item in include.split(",") if item != "added.file"]]
                     if any(fnmatchcase(name, pattern) for pattern in include.split(","))}
            return {"version": 1, "models": [
                {"repo_id": repo_id, "revision": revision, "files": files}]}

        def snapshot(spec):
            d = Mock()
            d.download.side_effect = lambda sources, **kw: coordinate(
                sources, base=kw.get("base"), cache_root=kw.get("cache_root"),
                smoke=False, workers=kw["workers"], max_batches=2, active_manifest=None,
                aliases=None, config=DownloadConfig(volume_version=2, mount_path="/data",
                                                     secret_name=None),
                volume=Mock(), writer=Mock())
            with (patch("tools.download_models.run_cache_maintenance", return_value={"ready": False}),
                  patch("modal_benchmark.hf.create_downloader", return_value=d),
                  patch("modal_benchmark.hf.coordinator.discover_manifest", side_effect=resolve),
                  patch("modal_benchmark.hf.coordinator._coordinate_snapshot",
                        return_value={"status": "FAILED"}) as download):
                with self.assertRaisesRegex(RuntimeError, "not verified"):
                    run(spec, workers=2)
                args = d.download.call_args
                self.assertEqual(args.kwargs, {"cache_root": "/data/shared-hf", "workers": 2})
                self.assertEqual([src["repo_id"] for src in args.args[0]],
                                 sorted(src["repo_id"] for src in args.args[0]))
                return download.call_args.args[1]

        before = plan(scope)
        self.assertEqual(before["cache_root"], "/data/shared-hf")
        self.assertNotIn("base", before)
        self.assertEqual(before["sources"][0]["repo_id"], scope["model"])
        location = snapshot(scope)
        self.assertTrue(location.startswith("/data/shared-hf/full/"))
        self.assertEqual(location, snapshot(renamed))
        for model in ("image-005-qwen-image-21", "image-006-flux-3-image-klein", "audio-004-neutts-mini-1"):
            self.assertNotEqual(location, snapshot(self.spec(f"models/{model}")))
        for key in ("revision", "include"):
            changed = deepcopy(scope)
            if key == "revision":
                changed["revision"] = "0" * 40
            else:
                changed["cache"]["allow_patterns"].append("added.file")
            self.assertNotEqual(location, snapshot(changed))

    def test_old_ready_is_verified_and_reused_without_transfer(self):
        for folder in ("image-005-qwen-image-21", "image-006-flux-3-image-klein",
                       "audio-003-hunyuanvideo-foley", "audio-004-neutts-mini-1"):
            spec = self.spec("models/" + canonical_selector(folder))
            for old in ("/data/shared-hf/Qwen/old/model",
                        "/data/shared-hf/snapshots/previous/model"):
                checked = {"ready": True, "paths": {"model": old}}
                with (self.subTest(folder=folder, path=old),
                      patch("tools.download_models.run_cache_maintenance", return_value=checked) as check,
                      patch("modal_benchmark.hf.create_downloader") as downloader):
                    result = run(spec)
                    self.assertEqual(result, {"download": {"status": "REUSED"}, "cache": checked})
                    check.assert_called_once_with(spec, reuse_matching=True)
                    downloader.assert_not_called()

    def spec(self, name):
        return validate(read_json(ROOT / name / "model.json"))

    def setup_downloader(self, spec):
        app = App()
        manifest = {"version": 1, "models": [
            {"repo_id": source["repo_id"], "revision": "a" * 40,
             "files": {"weights.bin": {"size": 2}}}
            for source in plan(spec, 2)["sources"]
        ]}
        downloader = SimpleNamespace(
            app=app, volume=SimpleNamespace(reload=Mock(), with_mount_options=Mock(return_value=Mock())),
            image=SimpleNamespace(add_local_python_source=Mock(return_value=object())),
            download=Mock(return_value={
                "status": "VERIFIED", "manifest": manifest,
                "base": plan(spec, 2)["base"], "files": 2, "bytes": 4,
                "end_to_end_seconds": 1.2,
            }),
        )
        return downloader, app

    def test_volume_v2_uses_persistent_writer_defaults(self):
        from modal_benchmark.hf import create_downloader
        from packaging.specifiers import SpecifierSet
        import tomllib
        with (ROOT / "pyproject.toml").open("rb") as stream:
            requirements = tomllib.load(stream)["project"]["dependencies"]
        lower_and_upper = next(item.removeprefix("modal-benchmark") for item in requirements
                               if item.startswith("modal-benchmark"))
        self.assertIn(version("modal-benchmark"), SpecifierSet(lower_and_upper))
        from runtime.config.storage import VOLUME_MOUNT, VOLUME_VERSION, VOLUME_SUB_PATH
        for name in ("models/image-001-moss-image", "models/video-001-pika-h3-flex",
                     "models/image-002-minimax-h3-image-sglang"):
            with self.subTest(name=name):
                task = plan(self.spec(name))
                downloader = create_downloader(
                    volume_name=task["volume"], mount_path=VOLUME_MOUNT,
                    sub_path=VOLUME_SUB_PATH, volume_version=VOLUME_VERSION,
                    max_workers=8 if task["workers"] == "auto" else task["workers"], verification_mode="xet",
                )
                config = downloader.config
                self.assertEqual(config.scheduling, "persistent")
                self.assertEqual(config.task_grouping, "hybrid")
                self.assertFalse(config.range_work_stealing)
                self.assertEqual(config.task_batch_bytes, 10 * 1024**3)
                self.assertEqual(config.commit_batch_files, 16)
                self.assertEqual(config.commit_batch_bytes, 16 * 1024**3)
                self.assertEqual(config.small_file_workers, 4)
                self.assertTrue(config.coalesce_commits)
                self.assertEqual(config.xet_concurrency, 8)
                self.assertEqual(config.replacement_budget, 0)
                self.assertEqual(config.volume_version, 2)
                self.assertEqual(config.sub_path, "/inference")
                self.assertEqual(config.max_workers, 8)

    def assert_real_download_registration(self, spec, expected_secret):
        # Exercise the pinned dependency itself, not a mocked create_downloader.
        # Never enter app.run or allocate a Modal resource.
        app = App()
        volume = SimpleNamespace(with_mount_options=Mock(return_value=object()))
        secret = object()
        with (
            patch("tools.download_models.run_cache_maintenance", return_value={"ready":False}),
            patch("modal.App", return_value=app),
            patch("modal.Volume.from_name", return_value=volume),
            patch("modal.Secret.from_name", return_value=secret) as lookup,
            patch("modal_benchmark.hf.modal._download_image", return_value=object()),
            patch("modal_benchmark.hf.modal.Downloader.download",
                  return_value={"status": "FAILED"}) as download,
        ):
            with self.assertRaisesRegex(RuntimeError, "not verified"):
                run(validate(spec), workers=2)
        download.assert_called_once()
        self.assertEqual(app.runs, 0)
        self.assertEqual(len(app.registered), 2)
        if expected_secret is None:
            lookup.assert_not_called()
            for function in app.registered:
                self.assertEqual(function["secrets"], [])
                self.assertEqual(function["env"]["HF_HUB_DISABLE_IMPLICIT_TOKEN"], "1")
                self.assertEqual(function["env"]["HF_TOKEN"], "")
        else:
            lookup.assert_called_once_with(expected_secret, required_keys=["HF_TOKEN"])
            for function in app.registered:
                self.assertEqual(function["secrets"], [secret])
                self.assertNotIn("HF_HUB_DISABLE_IMPLICIT_TOKEN", function["env"])
                self.assertNotIn("HF_TOKEN", function["env"])

    def test_missing_hf_secret_is_anonymous_in_real_downloader(self):
        spec = validate(read_json(ROOT / "models/audio-002-qwen-audio-jev/decision.json"))
        self.assertNotIn("hf_secret_name", spec)
        self.assert_real_download_registration(spec, None)

    def test_null_hf_secret_is_anonymous_in_real_downloader(self):
        spec = self.spec("models/image-001-moss-image")
        self.assert_real_download_registration({**spec, "hf_secret_name": None}, None)

    def test_explicit_hf_secret_is_the_only_authentication_in_real_downloader(self):
        spec = self.spec("models/image-001-moss-image")
        self.assert_real_download_registration({**spec, "hf_secret_name": "gated-hf-test"},
                                               "gated-hf-test")

    def test_free_plan_has_no_legacy_directory(self):
        for name, kind in (("models/image-001-moss-image", "hf"),
                           ("models/image-002-minimax-h3-image-sglang", "hf"),
                           ("models/video-001-pika-h3-flex", "sglang_overlay")):
            with self.subTest(name=name):
                result = plan(self.spec(name), 2)
                self.assertEqual(result["strategy"], kind)
                self.assertTrue(result["base"].endswith("/downloads"))
                self.assertNotIn("/azure/", result["base"])
        self.assertEqual(len(plan(self.spec("models/video-001-pika-h3-flex"), 2)["sources"]), 3)

    def test_cache_plugin_is_declared_by_model_not_python_search_path(self):
        spec = self.spec("models/video-001-pika-h3-flex")
        self.assertEqual(spec["cache_implementation"], "models.002-pika-h3-flex.model_impl")
        self.assertEqual(cache_implementation(spec).__name__, "models.video-001-pika-h3-flex.model_impl")
        self.assertNotIn("models/video-001-pika-h3-flex", __import__("sys").path)
        for value in ("model_impl", "../models.video-001-pika-h3-flex.model_impl", "models.image-001-moss-image.model_impl"):
            bad = {**spec, "cache_implementation": value}
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaisesRegex(ValueError, "cache_implementation"):
            plan({**spec, "cache_implementation": None})

    def test_pika_download_model_is_a_free_cli_facade(self):
        entrypoint = ROOT / "models/video-001-pika-h3-flex" / "download_model.py"
        with patch("tools.download_models.main") as delegate:
            module = run_path(str(entrypoint))
            module["main"]([])
            self.assertEqual(delegate.call_count, 1)
            self.assertEqual(delegate.call_args.args[0], [str(entrypoint.with_name("model.json"))])

    def test_all_model_download_entrypoints_use_one_cli(self):
        for folder in ("models/image-001-moss-image", "models/video-001-pika-h3-flex",
                       "models/image-002-minimax-h3-image-sglang", "models/language-001-qwen38-pi"):
            with self.subTest(folder=folder), patch("tools.download_models.main") as delegate:
                entrypoint = ROOT / folder / "download_model.py"
                module = run_path(str(entrypoint))
                module["main"](["--check-only"])
                delegate.assert_called_once_with([
                    str(entrypoint.with_name("model.json")), "--check-only",
                ])

    def test_cache_modes_do_not_download_or_build_gpu_images(self):
        model = str(ROOT / "models/video-001-pika-h3-flex" / "model.json")
        for flag in ("--check-only", "--migrate-only"):
            with (
                self.subTest(flag=flag),
                patch("tools.download_models.run_cache_maintenance",
                      return_value={"ready": True}) as maintenance,
                patch("tools.download_models.run") as downloader,
            ):
                main([model, flag])
                maintenance.assert_not_called()
                main([model, flag, "--execute"])
                maintenance.assert_called_once_with(self.spec("models/video-001-pika-h3-flex"),
                                                    migrate_only=flag == "--migrate-only")
                downloader.assert_not_called()

    def test_legacy_qwen_requires_extra_download_opt_in(self):
        model = str(ROOT / "models/language-001-qwen38-pi" / "model.json")
        with patch("tools.download_models.run") as download:
            main([model])
            with self.assertRaises(SystemExit):
                main([model, "--execute"])
            download.assert_not_called()
            download.return_value = {"download": {"status": "VERIFIED"}}
            main([model, "--execute", "--allow-archived-download"])
            main([model, "--execute", "--allow-legacy-qwen"])
            self.assertEqual(download.call_count, 2)

    def test_invalid_download_policy_rejected(self):
        spec = self.spec("models/language-001-qwen38-pi")
        with self.assertRaisesRegex(ValueError, "download_policy"):
            validate({**spec, "download_policy": "random"})

    def test_check_and_migrate_are_mutually_exclusive(self):
        model = str(ROOT / "models/image-001-moss-image" / "model.json")
        with patch("tools.download_models.run_cache_maintenance") as maintenance:
            with self.assertRaises(SystemExit):
                main([model, "--check-only", "--migrate-only", "--execute"])
            maintenance.assert_not_called()

    def test_per_model_worker_defaults_and_cli_override(self):
        expected = {"models/image-001-moss-image": "auto",
                    "models/image-002-minimax-h3-image-sglang": "auto",
                    "models/video-001-pika-h3-flex": "auto",
                    "models/image-002-minimax-h3-image-vllm": "auto",
                    "models/language-001-qwen38-pi": 2}
        for folder, workers in expected.items():
            with self.subTest(folder=folder):
                spec = self.spec(folder)
                self.assertEqual(plan(spec)["workers"], workers)
                self.assertEqual(plan(spec, 1)["workers"], 1)
        for invalid in (True, 0, 9, 2.5, "3"):
            with self.subTest(invalid=invalid):
                spec = self.spec("models/image-001-moss-image")
                spec["download_workers"] = invalid
                with self.assertRaisesRegex(ValueError, "download_workers"):
                    validate(spec)

    def test_worker_override_precedence(self):
        spec = self.spec("models/image-001-moss-image")
        with patch.dict("os.environ", MODEL_HF_DOWNLOAD_WORKERS="8"):
            self.assertEqual(plan(spec)["workers"], 8)
            self.assertEqual(plan(spec, 2)["workers"], 2)
        with patch.dict("os.environ", MODEL_HF_DOWNLOAD_WORKERS=""):
            self.assertEqual(plan({k: v for k, v in spec.items() if k != "download_workers"})["workers"], "auto")
            self.assertEqual(plan(validate({**spec, "download_workers": 8}))["workers"], 8)
        with patch.dict("os.environ", MODEL_HF_DOWNLOAD_WORKERS="auto"):
            self.assertEqual(plan(spec)["workers"], "auto")
            self.assertEqual(plan(spec, 2)["workers"], 2)
        for value in ("0", "9", "bad"):
            with patch.dict("os.environ", MODEL_HF_DOWNLOAD_WORKERS=value):
                with self.assertRaises(ValueError):
                    plan(spec)

    def test_model_names_preserve_remote_identity(self):
        # Source folders may change without renaming deployed Apps or caches.
        # Both MiniMax engines deliberately share the existing weight directory.
        identities = (
            ("001-moss-image", "001-moss-image", "001-moss-image"),
            ("002-pika-h3-flex", "002-pika-h3-flex", "002-pika-h3-flex"),
            ("005-minimax-h3-image-sglang", "005-minimax-h3-image", "005-minimax-h3-image"),
            ("005-minimax-h3-image-vllm", "006-minimax-h3-image-vllm", "005-minimax-h3-image"),
        )
        for folder, app, cache in identities:
            with self.subTest(folder=folder):
                spec = self.spec("models/" + canonical_selector(folder))
                self.assertEqual(spec["service_directory"], app if folder == "005-minimax-h3-image-vllm" else folder)
                from tools.download_models import preparation_app_name
                self.assertEqual(preparation_app_name(spec, "download"), "download-" + app)
                self.assertEqual(preparation_app_name(spec, "prepare"), "prepare-" + app)
                self.assertEqual(spec["app_name"], app)
                self.assertEqual(spec["endpoint_label"], app + "-serve")
                self.assertEqual(spec["cache_directory"], "/data/models/" + cache)

    def test_preparation_names_fall_back_for_legacy_specs(self):
        from tools.download_models import preparation_app_name
        spec = {"service": "example"}
        self.assertEqual(preparation_app_name(spec, "download"), "download-example")
        self.assertEqual(preparation_app_name({**spec, "service_directory": "001-example"}, "prepare"),
                         "prepare-001-example")

    def test_hf_publishes_and_verifies_in_one_rpc(self):
        spec = self.spec("models/image-002-minimax-h3-image-sglang")
        d, app = self.setup_downloader(spec)
        with (
            patch("modal_benchmark.hf.create_downloader", return_value=d) as create,
            patch("modal.Volume.from_name", return_value=d.volume),
            patch("runtime.config.cache_publication.publish_cache",
                  return_value={"ready": True, "fingerprint": "cache"}) as publish,
            patch("runtime.config.model_cache.verify_cache",
                  return_value=({"model": Path("/data/model")}, "cache")) as verify,
        ):
            result = run(spec, workers=2)
        self.assertIsNone(create.call_args.kwargs["secret_name"])
        self.assertEqual(create.call_args.kwargs["volume_version"], 2)
        self.assertEqual(create.call_args.kwargs["mount_path"], "/data")
        self.assertEqual(create.call_args.kwargs["sub_path"], "/inference")
        self.assertEqual(create.call_args.kwargs["app"].name, "download-005-minimax-h3-image")
        self.assertEqual(result["download"]["status"], "VERIFIED")
        self.assertEqual(app.runs, 1)
        self.assertEqual(len(app.registered), 1)
        self.assertFalse(app.registered[0]["serialized"])
        publish.assert_called_once()
        verify.assert_called_once()
        self.assertEqual(verify.call_args.kwargs["phase"], "download_persisted")
        d.download.assert_called_once()
        self.assertEqual(d.download.call_args.kwargs["base"], plan(spec, 2)["base"])
        create.assert_called_once()

    def test_shared_publication_uses_actual_resolved_base(self):
        spec = self.spec("models/image-005-qwen-image-21")
        d, app = self.setup_downloader({**spec, "model_storage": "legacy"})
        resolved = "/data/shared-hf/full/" + "1" * 24
        d.download.return_value["base"] = resolved
        with (patch("tools.download_models.run_cache_maintenance", return_value={"ready": False}),
              patch("modal_benchmark.hf.create_downloader", return_value=d),
              patch("modal.Volume.from_name", return_value=d.volume),
              patch("runtime.config.cache_publication.publish_cache",
                    return_value={"ready": True}) as publish,
              patch("runtime.config.model_cache.verify_cache",
                    return_value=({"model": Path(resolved)}, "cache"))):
            result = run(spec)
        self.assertEqual(d.download.call_args.kwargs, {"cache_root": "/data/shared-hf", "workers": "auto"})
        self.assertEqual(str(publish.call_args.args[2]), resolved)
        self.assertEqual(result["cache"]["fingerprint"], "cache")

    def test_pika_keeps_overlay_materialization(self):
        spec = self.spec("models/video-001-pika-h3-flex")
        d, app = self.setup_downloader(spec)
        sequence = []
        d.download.side_effect = lambda *a, **kw: (
            sequence.append("download"), {
                "status": "VERIFIED", "manifest": {"models": []},
                "base": plan(spec)["base"], "files": 2, "bytes": 4,
                "end_to_end_seconds": 1.2,
            })[1]
        def build(*args, **kwargs):
            sequence.append("sglang_image")
            return object()
        with (
            patch("modal_benchmark.hf.create_downloader", return_value=d),
            patch("modal.Volume.from_name", return_value=d.volume),
            patch.object(import_module("models.video-001-pika-h3-flex.model_impl.materializer_image"),
                         "build_pika_materializer_image", side_effect=build) as image,
            patch.object(import_module("models.video-001-pika-h3-flex.model_impl.overlay"), "publish_pika_cache",
                  return_value={"ready": True, "fingerprint": "pika"}) as materialize,
            patch("runtime.config.model_cache.verify_cache",
                  return_value=({"model": Path("/data/pika")}, "pika")),
        ):
            out = run(spec, workers=2)
        self.assertEqual(out["cache"]["fingerprint"], "pika")
        image.assert_called_once_with(spec, modal_version=version("modal"))
        materialize.assert_called_once()
        self.assertEqual(sequence, ["download", "sglang_image"])
        self.assertEqual(app.runs, 1)
        self.assertEqual(len(app.registered), 1)
        self.assertFalse(app.registered[0]["serialized"])

    def test_failed_pika_download_never_builds_sglang_image(self):
        spec = self.spec("models/video-001-pika-h3-flex")
        d, app = self.setup_downloader(spec)
        d.download.return_value = {"status": "FAILED"}
        with (
            patch("modal_benchmark.hf.create_downloader", return_value=d),
            patch.object(import_module("models.video-001-pika-h3-flex.model_impl.materializer_image"),
                         "build_pika_materializer_image") as build,
        ):
            with self.assertRaisesRegex(RuntimeError, "not verified"):
                run(spec)
        build.assert_not_called()
        self.assertEqual(app.runs, 0)

    def test_failed_download_never_publishes(self):
        spec = self.spec("models/image-001-moss-image")
        d, app = self.setup_downloader(spec)
        d.download.return_value = {"status": "FAILED"}
        with patch("modal_benchmark.hf.create_downloader", return_value=d) as create:
            with self.assertRaisesRegex(RuntimeError, "not verified"):
                run(spec)
        self.assertEqual(create.call_args.kwargs["max_workers"], 8)
        self.assertEqual(d.download.call_args.kwargs["workers"], "auto")
        self.assertEqual(app.runs, 0)
