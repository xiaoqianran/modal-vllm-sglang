"""CPU-only Modal routing/placement benchmark via SDK .remote().

Run explicitly, e.g. python -m benchmarks.modal_routing_rpc --mode routes --output results.json.
HTTP timing is a separate experiment; this does not deploy a web endpoint.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import secrets
import statistics
import time

import modal

app = modal.App("routing-rpc-lab-" + secrets.token_hex(4))
image = modal.Image.debian_slim(python_version="3.12")
options = dict(image=image, cpu=.25, memory=256, timeout=20, startup_timeout=60,
               min_containers=0, max_containers=1, buffer_containers=0,
               scaledown_window=60, retries=0)


def probe(route, payload):
    return {"route": route, "payload": payload, "region": os.environ.get("MODAL_REGION"),
            "cloud": os.environ.get("MODAL_CLOUD_PROVIDER"), "container": os.environ.get("MODAL_TASK_ID")}


@app.function(routing_region="us-east", **options)
def east(payload):
    return probe("us-east", payload)


@app.function(routing_region="us-west", **options)
def west(payload):
    return probe("us-west", payload)


@app.function(routing_region="eu-west", **options)
def europe(payload):
    return probe("eu-west", payload)


@app.function(routing_region="ap-south", **options)
def asia(payload):
    return probe("ap-south", payload)


@app.function(routing_region="ap-south", region="ap", **options)
def asia_local(payload):
    return probe("ap-south-ap", payload)


def summary(samples):
    good = [x for x in samples if "error" not in x]
    if not good:
        return {"n": 0}
    values = sorted(x["ms"] for x in good)
    return {"n": len(values), "p50_ms": statistics.median(values),
            "p95_ms": values[math.ceil(len(values) * .95) - 1],
            "min_ms": values[0], "max_ms": values[-1],
            "regions": sorted(set(str(x["region"]) for x in good)),
            "clouds": sorted(set(str(x["cloud"]) for x in good)),
            "containers": sorted(set(str(x["container"]) for x in good))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("routes", "placement"), default="routes")
    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 100:
        parser.error("--repeats must be 1..100")
    if args.output.exists():
        parser.error("--output must not already exist")
    funcs = ({"us-east": east, "us-west": west, "eu-west": europe, "ap-south": asia}
             if args.mode == "routes" else {"ap-south": asia, "ap-south-ap": asia_local})
    result = {"mode": args.mode, "app_name": app.name, "sdk": modal.__version__,
              "method": "CPU Function.remote; concurrent first request and interleaved warm requests",
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "compute_region": {name: "ap" if name == "ap-south-ap" else "unrestricted"
                                 for name in funcs}, "samples": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        temp = args.output.with_suffix(args.output.suffix + ".part")
        temp.write_text(json.dumps(result, indent=2), encoding="utf-8")
        temp.replace(args.output)

    def measure(route):
        begin = time.perf_counter()
        try:
            response = funcs[route].remote("routing probe")
            assert response["route"] == route
            return {"ms": (time.perf_counter() - begin) * 1000, **response}
        except Exception as exc:
            return {"ms": (time.perf_counter() - begin) * 1000, "error": type(exc).__name__}

    with app.run():
        result["app_id"] = app.app_id
        save()
        with ThreadPoolExecutor(max_workers=len(funcs)) as pool:
            result["cold"] = dict(zip(funcs, pool.map(measure, funcs)))
        save()
        print("COLD", json.dumps(result["cold"]), flush=True)
        active = [route for route in funcs if "error" not in result["cold"][route]]
        result["samples"] = {route: [] for route in active}
        for _ in range(2):
            for route in active:
                measure(route)
        rng = random.Random(1229)
        for i in range(args.repeats):
            order = active[:]
            rng.shuffle(order)
            for route in order:
                value = measure(route)
                result["samples"][route].append(value)
                if "error" in value:
                    active.remove(route)
            if (i + 1) % 6 == 0 or not active:
                save()
            if not active:
                break
        result["warm"] = {route: summary(values) for route, values in result["samples"].items()}
        result["status"] = ("passed" if all(result["warm"].get(r, {}).get("n") == args.repeats
                                            for r in funcs) else "partial")
        save()
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
