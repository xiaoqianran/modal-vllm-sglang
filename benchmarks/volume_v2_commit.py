"""Measure actual Volume V2 operations in a temporary CPU container.

Run explicitly: python -m benchmarks.volume_v2_commit
The default uses an ephemeral Volume only. --existing-volume explicitly
enables a unique, self-cleaning test prefix in a named Volume.
"""
import hashlib
import argparse
import io
import json
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import modal


def probe(volume, repeats=3, media_mib=8):
    root = Path("/lab")
    results = []
    blob = os.urandom(media_mib * 1024 * 1024)
    digest = hashlib.sha256(blob).hexdigest()

    def mounted(relative, data):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_bytes(data)
        os.replace(temp, path)

    def direct(relative, data):
        with volume.batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(data), "/" + relative)

    def measure(row, label, operation):
        started = perf_counter()
        operation()
        row[label] = perf_counter() - started

    def verify(relative, expected):
        actual = b"".join(volume.read_file("/" + relative))
        assert actual == expected, relative

    for i in range(repeats):
        for mode in (("mounted", "direct") if i % 2 == 0 else ("direct", "mounted")):
            prefix = f"{mode}/{i}"
            meta, media = prefix + "/job.json", prefix + "/sample.bin"
            row = {"mode": mode, "repeat": i, "media_mib": media_mib}
            def state(status):
                return json.dumps({"status": status, "sha256": digest}).encode()
            for status in ("submitting", "running", "collecting"):
                data = state(status)
                if mode == "mounted":
                    def publish():
                        mounted(meta, data)
                        if status == "collecting":
                            mounted(media, blob)
                        volume.commit()
                else:
                    def publish():
                        direct(meta, data)
                measure(row, status, publish)
                verify(meta, data)
            if mode == "direct":
                def publish_media():
                    mounted(media, blob)
                    volume.commit()
                measure(row, "media_commit", publish_media)
                # Commit of disjoint mounted writes must not revert direct metadata.
                verify(meta, state("collecting"))
            verify(media, blob)
            data = state("completed")
            if mode == "mounted":
                def complete():
                    mounted(meta, data)
                    volume.commit()
            else:
                def complete():
                    direct(meta, data)
            measure(row, "completed", complete)
            verify(meta, data)
            if mode == "direct":
                # Verify another unrelated mounted commit doesn't revert the result.
                mounted(prefix + "/unrelated.txt", b"ok")
                volume.commit()
                verify(meta, data)
            row["total"] = sum(row[key] for key in
                               ("submitting", "running", "collecting", "completed"))
            row["total"] += row.get("media_commit", 0)
            results.append(row)
            print(json.dumps(row), flush=True)
    return results


def mount_probe(volume, local_prefix, remote_prefix, repeats=3, media_mib=8):
    """Same durable file-write pattern as production, with disjoint lab paths."""
    root = Path("/lab") / local_prefix
    root.mkdir(parents=True, exist_ok=True)
    blob = os.urandom(media_mib * 1024 * 1024)
    rows = []
    for n in range(repeats):
        meta = root / f"{n}.json"
        media = root / f"{n}.bin"
        row = {"repeat": n, "region": os.environ.get("MODAL_REGION"),
               "cloud": os.environ.get("MODAL_CLOUD_PROVIDER")}
        for status in ("submitting", "running", "collecting", "completed"):
            data = json.dumps({"status": status, "bytes": len(blob),
                               "sha256": hashlib.sha256(blob).hexdigest()}).encode()
            started = perf_counter()
            with meta.with_suffix(".tmp").open("wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(meta.with_suffix(".tmp"), meta)
            if status == "collecting":
                with media.with_suffix(".tmp").open("wb") as stream:
                    stream.write(blob)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(media.with_suffix(".tmp"), media)
            commit_started = perf_counter()
            volume.commit()
            row[status + "_write"] = commit_started - started
            row[status] = perf_counter() - commit_started
            assert b"".join(volume.read_file(remote_prefix + "/" + meta.name)) == data
        assert b"".join(volume.read_file(remote_prefix + "/" + media.name)) == blob
        row["total"] = sum(row[s] for s in ("submitting", "running", "collecting", "completed"))
        rows.append(row)
    return rows


def same_volume_probe(name, *, region=None, cloud=None):
    """Explicitly opt in to a unique, self-cleaning test prefix on an existing V2."""
    volume = modal.Volume.from_name(name, create_if_missing=False, version=2)
    relative = "_benchmarks/volume-v2-" + uuid4().hex
    prefix = "/inference/" + relative
    app = modal.App("volume-v2-mount-scope-lab")
    image = modal.Image.debian_slim().pip_install("modal==1.6.4")
    print("Isolated test prefix:", prefix, flush=True)
    try:
        with volume.batch_upload(force=False) as batch:
            batch.put_file(io.BytesIO(b"isolated benchmark"), prefix + "/narrow/seed")
        common = dict(image=image, cpu=1, memory=1024, timeout=240,
                      region=region, cloud=cloud)
        full = app.function(name="full_mount", volumes={"/lab": volume.with_mount_options(
            sub_path="/inference")}, **common)(mount_probe)
        narrow = app.function(name="narrow_mount", volumes={"/lab": volume.with_mount_options(
            sub_path=prefix + "/narrow")}, **common)(mount_probe)
        with app.run():
            first = full.remote(volume, relative + "/full", prefix + "/full")
            print(json.dumps({"full": first}, indent=2), flush=True)
            second = narrow.remote(volume, "", prefix + "/narrow")
            print(json.dumps({"narrow": second}, indent=2), flush=True)
    finally:
        try:
            volume.remove_file(prefix, recursive=True)
        except FileNotFoundError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-volume", help="Explicitly test an isolated prefix in an existing V2")
    parser.add_argument("--region", help="Pin both comparison containers to the same region")
    parser.add_argument("--cloud", help="Pin both comparison containers to the same cloud")
    args = parser.parse_args()
    if args.existing_volume:
        return same_volume_probe(args.existing_volume, region=args.region, cloud=args.cloud)
    with modal.Volume.ephemeral(version=2) as volume:
        app = modal.App("volume-v2-commit-lab")
        fn = app.function(image=modal.Image.debian_slim().pip_install("modal==1.6.4"),
                          volumes={"/lab": volume}, cpu=1, memory=1024,
                          timeout=240, region=args.region, cloud=args.cloud)(probe)
        with app.run():
            rows = fn.remote(volume)
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
