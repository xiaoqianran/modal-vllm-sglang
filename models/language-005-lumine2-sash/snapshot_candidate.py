"""Independent opt-in deployment; never registered in model catalog."""
import os
from pathlib import Path
import sys
import modal

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

if modal.is_local():
    if os.environ.get("LUMINE_GPU_SNAPSHOT_EXPERIMENT")!="1":
        raise RuntimeError("Read SESSIONED.md and explicitly opt in to GPU snapshot experiment")
    from runtime.serving.lumine_snapshot_candidate import create_snapshot_candidate
    app, SnapshotSash=create_snapshot_candidate(ROOT/"models/language-005-lumine2-sash-wheels/model.json")
