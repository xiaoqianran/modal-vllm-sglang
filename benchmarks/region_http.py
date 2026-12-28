"""Run with python -m benchmarks.region_http. Temporary CPU-only endpoints."""
import concurrent.futures
import json
import os
import secrets
import statistics
import time

import httpx
import modal

REGIONS = ("us-east", "us-west", "eu-west", "ap-south")


def handler():
    async def serve(scope, receive, send):
        if scope["type"] != "http":
            return
        auth = dict(scope["headers"]).get(b"authorization", b"")
        ok = secrets.compare_digest(auth, os.environ["PROBE_AUTH"].encode())
        payload = json.dumps([os.getenv("MODAL_REGION"), os.getenv("MODAL_CLOUD_PROVIDER")]).encode() if ok else b""
        await send({"type": "http.response.start", "status": 200 if ok else 401, "headers": []})
        await send({"type": "http.response.body", "body": payload})
    return serve


def main():
    compute = os.environ.get("PROBE_COMPUTE_REGION")
    app = modal.App("pc2-regional-http-probe")
    auth = "Bearer " + secrets.token_hex(32)
    secret = modal.Secret.from_dict({"PROBE_AUTH": auth})
    probes = {}
    for region in REGIONS:
        probes[region] = app.function(name="probe_" + region.replace("-", "_"),
            routing_region=region, region=compute, cpu=0.25, max_containers=1, scaledown_window=60,
            secrets=[secret], serialized=True)(modal.asgi_app()(handler))

    def measure(item):
        region, fn = item
        url = fn.get_web_url()
        times = []
        with httpx.Client(timeout=50, trust_env=False) as client:
            for _ in range(11):
                start = time.perf_counter()
                resp = client.get(url, headers={"Authorization": auth})
                resp.raise_for_status()
                times.append(round((time.perf_counter()-start)*1000))
            assert client.get(url).status_code == 401
        print(region, resp.json(), "cold", times[0], "warm", times[1:],
              "median", statistics.median(times[1:]), flush=True)

    with modal.enable_output(), app.run():
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            list(pool.map(measure, probes.items()))


if __name__ == "__main__":
    main()
