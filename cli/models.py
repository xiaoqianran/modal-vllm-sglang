"""Local management of independently deployed, manifest-backed services."""
import json
import subprocess
import sys

from runtime.config.catalog import catalog
from runtime.config.model_spec import ROOT, require_active_deployment, validate
from runtime.utils.files import read_json


def register(sub):
    sub.add_parser("list", help="List local model manifests offline")
    actions = ("inspect", "download", "deploy", "info", "logs", "stop")
    for name in actions:
        parser = sub.add_parser(name, help=f"{name} a model by number, directory or service")
        parser.add_argument("model")
        parser.add_argument("--profile", help="Select an engine for the same model")
        if name == "download":
            parser.add_argument("--execute", action="store_true")
            parser.add_argument("--check-only", action="store_true")
            parser.add_argument("--workers")
        elif name != "inspect":
            parser.add_argument("--dry-run", action="store_true")
            if name == "deploy":
                parser.add_argument("--image-receipt", help="Use a verified immutable dependency image")
    return {"list", *actions}


def dispatch(args):
    action = args.command
    row = catalog(getattr(args, "model", None), profile=getattr(args, "profile", None))
    if action in {"list", "inspect"}:
        print(json.dumps(row, ensure_ascii=False, indent=2))
        return
    directory = ROOT / "models" / row["directory"]
    manifest = directory / row["manifest"]
    spec = validate(read_json(manifest))
    require_active_deployment(spec)
    if action == "download":
        from tools.download_models import main
        flags = ["--execute"] if args.execute else []
        if args.check_only:
            flags.append("--check-only")
        if args.workers is not None:
            flags.extend(["--workers", args.workers])
        main([str(manifest), *flags])
        return
    command = [sys.executable, "-m", "modal"]
    if action == "deploy":
        entry = directory / "app.py"
        if not entry.is_file():
            raise ValueError(f"Missing deployment entry: {entry}")
        strategy = "recreate" if spec.get("stateful_session") else "rolling"
        command.extend(["deploy", str(entry.relative_to(ROOT)), "--strategy", strategy])
    else:
        command.extend(["app", action, spec["app_name"]])
    receipt_path = getattr(args, "image_receipt", None)
    if receipt_path:
        import os
        from pathlib import Path
        from tools.prepare_image import require_shared_entry
        from runtime.serving.versioned_image import RECEIPT_ENV, receipt_local, read_receipt
        require_shared_entry(entry)
        path = Path(receipt_path).resolve()
        request = receipt_local(spec, read_receipt(path))
        if args.dry_run:
            print(json.dumps({"command": command, "image_source": request["image_source"]}))
            return
        env = {**os.environ, RECEIPT_ENV: str(path)}
        raise SystemExit(subprocess.run(command, cwd=ROOT, env=env).returncode)
    if args.dry_run:
        print(json.dumps(command))
        return
    raise SystemExit(subprocess.run(command, cwd=ROOT).returncode)
