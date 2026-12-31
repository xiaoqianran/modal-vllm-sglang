"""Explicit CPU download using the shared modal-benchmark Volume V2 path."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.download_models import main as download_main

if __name__ == "__main__":
    download_main([str(Path(__file__).with_name("model.candidate.json")), *sys.argv[1:]])
