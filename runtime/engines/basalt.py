"""Native Basalt auth. The service owns and removes the key file."""
import tempfile


def configure_auth(argv, key, owner):
    if "\n" in key or "\r" in key:
        raise ValueError("Basalt API key must be a single line")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False) as f:
        owner._api_key_file = f.name
        f.write(key + "\n")
    argv.extend(["--api-key-file", owner._api_key_file, "--image-remote-only"])
