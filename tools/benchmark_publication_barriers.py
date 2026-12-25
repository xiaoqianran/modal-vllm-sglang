"""Isolate publication barriers on an ephemeral V2 volume. No GPU or production data."""
import json
import os
from pathlib import Path
from time import perf_counter

import modal


def compare(volume):
    rows = []
    for i in range(12):
        for merged in ((False, True) if i % 2 == 0 else (True, False)):
            # Fresh data avoids rewarding the second writer for duplicate content.
            blob = os.urandom(4 * 1024**2)
            root = Path("/lab") / f"{i}-{merged}"
            root.mkdir()
            meta = root / "result.json"
            telemetry = root / "manifest.json"
            start = perf_counter()
            meta.write_text('{"status":"collecting"}')
            (root / "image.bin").write_bytes(blob)
            volume.commit()
            if merged:
                telemetry.write_text('{"final":true}')
            meta.write_text('{"status":"completed"}')
            volume.commit()
            receipt = perf_counter() - start
            if not merged:
                telemetry.write_text('{"final":true}')
                volume.commit()
            rows.append(dict(pair=i, merged=merged, receipt_s=receipt, total_s=perf_counter()-start))
    return rows


if __name__ == "__main__":
    with modal.Volume.ephemeral(version=2) as volume:
        app = modal.App("publication-barrier-lab")
        fn = app.function(volumes={"/lab": volume}, cpu=1, memory=1024, timeout=240)(compare)
        with app.run():
            print(json.dumps(fn.remote(volume)))
