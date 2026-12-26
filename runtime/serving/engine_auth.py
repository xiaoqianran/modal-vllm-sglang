"""Engine authentication arguments, independent of Modal registration."""
import tempfile
from pathlib import Path


def auth_command(argv, key, owner):
    """Use native key file for Basalt, middleware for other LLM engines."""
    argv = list(argv)
    if Path(argv[0]).name == "basalt":
        if "\n" in key or "\r" in key:
            raise ValueError("Basalt API key must be a single line")
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False) as f:
            owner._api_key_file = f.name
            f.write(key + "\n")
        argv.extend(["--api-key-file", owner._api_key_file, "--image-remote-only"])
    else:
        argv.extend(["--middleware", "runtime.serving.llm_auth.BearerAuth"])
    return argv


def requires_proxy_auth_for_spec(spec):
    """Public Modal routing is permitted only when application auth is configured."""
    return not spec.get("api_key_secret")
