"""Pure CPU validation of the research-only WorldCrafter entrypoints."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from runtime.config.model_spec import validate
from tools.download_models import plan

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "models/world-001-worldcrafter"
sys.path.insert(0, str(HERE))
import worldcrafter_runner as runner
import acceptance


def request(**changes):
    return dict(variant="fast", mode="t2v", gpu="RTX-PRO-6000", prompt="A garden",
                negative_prompt="blur", actions="forward1x2", chunks=2, seed=42, **changes)


class WorldCrafterCandidate(unittest.TestCase):
    def test_exact_disjoint_cache_specs(self):
        specs = {part: validate(json.loads((HERE / f"model.{part}.candidate.json").read_text()))
                 for part in ("base","fast","shared")}
        inventories = {}
        for part, config in specs.items():
            self.assertTrue(config["research_only"])
            self.assertEqual(config["gpu"], "RTX-PRO-6000")
            inv = config["cache"]["required_files"]
            self.assertEqual(inv, config["cache"]["allow_patterns"])
            self.assertFalse(any("*" in item for item in inv))
            self.assertEqual(len(inv), len(set(inv)))
            self.assertEqual(len(plan(config, None)["sources"]), 1)
            inventories[part] = set(inv)
        self.assertEqual(specs["fast"]["revision"], specs["shared"]["revision"])
        self.assertFalse(inventories["fast"] & inventories["shared"])
        self.assertFalse(inventories["base"] & inventories["shared"])
        self.assertEqual({p.split("/")[0] for p in inventories["shared"]}, set(runner.SHARED_COMPONENTS))
        self.assertEqual([len(inventories[p]) for p in ("base","fast","shared")], [16,30,17])
        self.assertFalse((HERE/"model.json").exists())
        self.assertFalse((HERE/"app.py").exists())

    def test_request_and_native_flags(self):
        good = request()
        self.assertEqual(len(runner.validate_request(good, None)), 64)
        args = runner.native_args(good, Path("model"), Path("video"))
        self.assertIn("--no-gravity-align", args)
        self.assertIn("--prompt=A garden", args)
        self.assertNotIn("--enable-compile", args)
        self.assertEqual(args[args.index("--attention-backend")+1], "native")
        for bad in ({"actions":"forward1x9", "chunks":8},
                    {"actions":"forward1x2", "chunks":1},
                    {"actions":"forward1; echo", "chunks":2},
                    {"prompt":"auto-first-person"}, {"prompt":"test.txt"},
                    {"gpu":"B200+"}, {"seed":-1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                runner.validate_request({**good, **bad}, None)

    def test_preflight_identity_binding(self):
        r = {**request(), "mode":"i2v"}
        a = runner.validate_request(r, b"fake-one")
        self.assertNotEqual(a, runner.validate_request(r, b"fake-two"))
        self.assertNotEqual(a, runner.validate_request({**r,"gpu":"B200"}, b"fake-one"))
        with self.assertRaises(ValueError):
            runner.validate_request(r, None)
        with self.assertRaises(ValueError):
            runner.validate_request(request(), b"fake-one")

    def test_view_preserves_base_sibling_and_fast_components(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            shared=root/"shared"; shared.mkdir()
            for name in runner.SHARED_COMPONENTS:
                (shared/name).mkdir()
                (shared/name/"fixture.json").write_text("fixture")
            base=root/"base"; base.mkdir()
            (base/"inference_config.json").write_text('{"shared_components":"../WorldCrafter-Fast"}')
            fast=root/"fast"; fast.mkdir()
            (fast/"manifest.json").write_text("{}")
            try:
                (root/"symlink-check").symlink_to(shared, target_is_directory=True)
            except OSError:
                self.skipTest("Windows symlink permission unavailable")
            for variant, own in (("base",base), ("fast",fast)):
                view=root/variant/"view"; view.mkdir()
                path=runner.create_view(view, shared, own, variant)
                self.assertEqual(path.name, "WorldCrafter-"+variant.title())
                self.assertEqual((view/"WorldCrafter-Fast/vae/fixture.json").read_text(), "fixture")
                self.assertTrue((view/"WorldCrafter-Fast/vae").is_symlink())
            self.assertEqual((shared/"vae/fixture.json").read_text(), "fixture")

    def test_native_layout_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            fast=root/"WorldCrafter-Fast"; fast.mkdir()
            (fast/"inference_config.json").write_text('{"shared_components":"."}')
            (fast/"vae").mkdir()
            config=fast/"vae/config.json"
            config.write_text('{"temperal_downsample":[false,true,true]}')
            row={"path":"vae/config.json","bytes":config.stat().st_size,
                 "sha256":runner.file_digest(config)}
            (fast/"manifest.json").write_text(json.dumps({"files":[row]}))
            runner.check_native_layout(fast,"fast")
            base=root/"WorldCrafter-Base"; base.mkdir()
            (base/"inference_config.json").write_text('{"shared_components":"../WorldCrafter-Fast"}')
            runner.check_native_layout(base,"base")
            (fast/"manifest.json").write_text(json.dumps({"files":[{**row,"sha256":"0"*64}]}))
            with self.assertRaises(RuntimeError):
                runner.check_native_layout(fast,"fast")

    def test_module_entrypoints_plan_and_gate(self):
        command=[sys.executable,str(HERE/"download_model.py"),"--variant","base"]
        output=subprocess.check_output(command,text=True)
        self.assertEqual(output.count("PLAN "),2)
        self.assertNotIn("RESULT ",output)
        for flag in ("--execute", "--exec"):
            rejected=subprocess.run(command+[flag],capture_output=True,text=True)
            self.assertNotEqual(rejected.returncode,0)
            self.assertIn("--academic-research",rejected.stderr)
        args=["--prompt","A garden","--run-id","fixture","--output","fixture.json",
              "--profile","offline","--workspace","offline"]
        with patch.dict("sys.modules", {"modal":None}):
            acceptance.main(args)
            with self.assertRaises(SystemExit):
                acceptance.main(args+["--execute"])

    def test_gpu_sample_rejects_wrong_device(self):
        with patch.object(runner.subprocess, "check_output", return_value="NVIDIA RTX PRO 6000, 150, 97887, 620.1\n"):
            self.assertEqual(runner.gpu_sample("RTX-PRO-6000")["total_mib"],97887)
            with self.assertRaises(RuntimeError):
                runner.gpu_sample("B200")
        with patch.object(runner.subprocess, "check_output", return_value="NVIDIA B200, 1, 183000, x\n" * 2):
            with self.assertRaises(RuntimeError):
                runner.gpu_sample("B200")

    def test_pinned_native_frame_contract(self):
        self.assertEqual([runner.expected_video_frames("fast", n) for n in (1,2,3,10)], [33,66,99,330])
        self.assertEqual([runner.expected_video_frames("base", n) for n in (1,2,3,10)], [33,65,97,329])

    def test_exact_offline_adapter_patch(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "inference.py"
            path.write_text(
                'state = WorldCrafterPipeline.lora_state_dict(str(adapter_path))\n'
                'pipe.load_lora_weights(str(adapter_path), adapter_name=name)\n',
                encoding="utf-8")
            script = acceptance.offline_adapter_patch().replace(
                '"/opt/worldcrafter/worldcrafter/inference.py"', repr(str(path)))
            exec(script, {})
            result = path.read_text(encoding="utf-8")
            self.assertEqual(result.count('weight_name="pytorch_lora_weights.safetensors"'), 2)
            self.assertEqual(result.count('local_files_only=True'), 2)
            with self.assertRaises(AssertionError):
                exec(script, {})
        self.assertNotIn("\n", acceptance.image_commands()[-1])

    def test_pinned_runtime_build(self):
        commands=acceptance.image_commands()
        self.assertIn(runner.SOURCE, commands[0])
        self.assertIn("git sparse-checkout", commands[0])
        self.assertIn("--frozen --no-dev", commands[1])


if __name__ == "__main__":
    unittest.main()
