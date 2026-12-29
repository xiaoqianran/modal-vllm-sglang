"""Experimental opt-in only; not registered in run.py or the model catalog."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

if os.environ.get("LUMINE_SESSIONED_EXPERIMENT") != "1":
    raise RuntimeError("Experimental Sessioned Server; read SESSIONED.md before opting in")

from runtime.serving.lumine_session_candidate import create_candidate

app, SessionedSash = create_candidate(
    ROOT / "models/language-005-lumine2-sash-wheels/model.json"
)
