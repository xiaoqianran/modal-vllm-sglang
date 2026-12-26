"""Engine authentication arguments, independent of Modal registration."""
from pathlib import Path

from runtime.engines import basalt, vllm


def auth_command(argv, key, owner):
    """Use native key file for Basalt, middleware for other LLM engines."""
    argv = list(argv)
    if Path(argv[0]).name == "basalt":
        basalt.configure_auth(argv, key, owner)
    else:
        vllm.configure_auth(argv)
    return argv


def requires_proxy_auth_for_spec(spec):
    """Public Modal routing is permitted only when application auth is configured."""
    return not spec.get("api_key_secret")
