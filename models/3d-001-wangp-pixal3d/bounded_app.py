"""Stop/verify this ephemeral test App only; no imports of the Modal SDK on plan."""
from contextlib import contextmanager
import json
import re
import subprocess
import sys
import time

from runtime.utils.files import atomic_json


def _modal(*args):
    proc = subprocess.run(
        [sys.executable, "-m", "modal", *args], capture_output=True, text=True,
        encoding="utf8", errors="replace", timeout=15, check=True,
    )
    return proc.stdout


def verify_release(app_id, *, failed=False, cli=_modal, wait=time.sleep):
    if not isinstance(app_id, str) or not re.fullmatch(r"ap-[A-Za-z0-9]+", app_id):
        raise ValueError("Expected this run's Modal app ID")
    result = {"app_id": app_id, "release_verified": False, "errors": []}
    for i in range(6):
        if (failed and i == 0) or (not failed and i == 1):
            try:
                cli("app", "stop", "-y", app_id)
            except (subprocess.SubprocessError, OSError) as e:
                result["errors"].append(str(e))
        try:
            info = json.loads(cli("app", "info", app_id, "--json"))
            containers = json.loads(cli("container", "list", "--app-id", app_id, "--json"))
            state = info["lifecycle"]["state"]
            result.update(state=state, owned_count=len(containers) if isinstance(containers, list) else None)
            if state == "stopped" and containers == []:
                result["release_verified"] = True
                break
        except (KeyError, TypeError, ValueError, subprocess.SubprocessError, OSError) as e:
            result["errors"].append(str(e))
        if i < 5:
            wait(3)
    return result


@contextmanager
def bounded_run(app, output, *, environment_name):
    """Outside app.run: even a failed call or a dropped connection gets a sidecar."""
    failure = None
    app_id = None
    try:
        with app.run(environment_name=environment_name):
            app_id = app.app_id
            if not app_id:
                raise RuntimeError("Modal did not supply an App ID")
            yield
    except BaseException as exc:
        failure = exc
        raise
    finally:
        app_id = app_id or getattr(app, "app_id", None)
        if app_id:
            report = verify_release(app_id, failed=failure is not None)
            atomic_json(output.with_suffix(output.suffix + ".release.json"), report)
            if not report["release_verified"]:
                msg = f"GPU release not verified for {app_id}; check that App before retrying."
                if failure is None:
                    raise RuntimeError(msg)
                failure.add_note(msg)

