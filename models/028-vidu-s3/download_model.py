"""Model-local facade over the benchmark downloader and cache maintenance CLI.

No cloud access without an explicit --execute flag.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.download_models import main as download_main


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--variant", choices=["editing-pro", "avatar-pro"], default="editing-pro")
    args, forwarded = parser.parse_known_args(argv or [])
    name = "model.avatar.candidate.json" if args.variant == "avatar-pro" else "model.candidate.json"
    download_main([str(Path(__file__).with_name(name)), *forwarded])


if __name__ == "__main__":
    main(sys.argv[1:])
