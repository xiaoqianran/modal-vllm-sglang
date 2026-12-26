"""ASGI middleware for compatible LLM servers."""


def configure_auth(argv):
    argv.extend(["--middleware", "runtime.serving.llm_auth.BearerAuth"])
