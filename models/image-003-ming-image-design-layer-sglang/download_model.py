"""Use the shared modal-benchmark CPU downloader; explicit --execute required."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.download_models import main

if __name__ == "__main__":
    main([str(Path(__file__).with_name("model.candidate.json")), *sys.argv[1:]])
