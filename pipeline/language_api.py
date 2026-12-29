"""OpenAI routes shared by the private tasks API and the bearer-only LLM endpoint."""
import asyncio
import os
import secrets
from urllib.parse import urlsplit
from orchestration.sdk import model_specs

import modal


def catalog():
    rows = {}
    for spec in model_specs().values():
        if spec.get("kind") != "llm":
            continue
        cmd = spec.get("command", [])
        name = next((cmd[cmd.index(flag)+1] for flag in ("--alias", "--served-model-name")
                     if flag in cmd), spec["model"])
        if name in rows:
            raise ValueError(f"Duplicate model: {name}")
        rows[name] = (spec["app_name"], spec["modal_class"], spec.get("api_key_secret"))
    return rows


async def endpoint(row):
    app, cls, secret = row
    try:
        return await modal.Cls.from_name(app, cls)().serve.get_web_url.aio()
    except modal.exception.NotFoundError:
        return None


def attach(api):
    import httpx
    from fastapi import Header, HTTPException, Depends
    from fastapi.responses import StreamingResponse, Response
    rows = catalog()
    key = os.environ["LLM_API_KEY"]
    if not key:
        raise RuntimeError("Missing LLM_API_KEY")

    def auth(authorization: str = Header("")):
        if not secrets.compare_digest(authorization.encode(), ("Bearer " + key).encode()):
            raise HTTPException(401, "Invalid API key")

    @api.get("/v1/models", dependencies=[Depends(auth)])
    async def models():
        urls = await asyncio.gather(*(endpoint(row) for row in rows.values()), return_exceptions=True)
        return {"object": "list", "data": [
            {"id": name, "object": "model", "owned_by": "modal", "created": 0,
             "status": "unknown" if isinstance(url, Exception) else "undeployed" if not url
             else "available" if rows[name][2] == "qwen4-shared-api-key" else "requires_proxy_auth"}
            for name, url in zip(rows, urls)]}

    @api.post("/v1/chat/completions", dependencies=[Depends(auth)])
    async def chat(body: dict, modal_key: str = Header(""), modal_secret: str = Header("")):
        name = body.get("model")
        if not isinstance(name, str) or name not in rows:
            raise HTTPException(404, "Unknown model")
        row = rows[name]
        try:
            url = await endpoint(row)
        except Exception:
            raise HTTPException(503, "Model lookup failed") from None
        if not url:
            raise HTTPException(503, "Model not deployed")
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or not (parsed.hostname or "").endswith(".modal.run")
                or parsed.netloc != parsed.hostname or parsed.query or parsed.fragment):
            raise HTTPException(503, "Untrusted model endpoint")
        if row[2] == "qwen4-shared-api-key":
            headers = {"Authorization": "Bearer " + key}
        elif row[2] is None and modal_key and modal_secret:
            headers = {"Modal-Key": modal_key, "Modal-Secret": modal_secret}
        else:
            raise HTTPException(503, "Upstream requires separate authentication")
        client = httpx.AsyncClient(timeout=570, trust_env=False)
        try:
            req = client.build_request("POST", url.rstrip("/") + "/v1/chat/completions",
                                       json=body, headers=headers)
            upstream = await client.send(req, stream=True)
        except BaseException as exc:
            await client.aclose()
            if isinstance(exc, httpx.HTTPError):
                raise HTTPException(502, "Upstream unavailable") from None
            raise

        async def close():
            await upstream.aclose()
            await client.aclose()

        if upstream.is_success and body.get("stream") is True:
            class Stream(StreamingResponse):
                async def __call__(self, *args, **kwargs):
                    try:
                        await super().__call__(*args, **kwargs)
                    finally:
                        await close()
            return Stream(upstream.aiter_bytes(), media_type="text/event-stream",
                          headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        try:
            return Response(await upstream.aread(), status_code=upstream.status_code,
                            media_type=upstream.headers.get("content-type", "application/json"))
        finally:
            await close()
    return api
