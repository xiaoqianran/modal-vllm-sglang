"""Academic-only WorldCrafter cache preparation; plans by default."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.download_models import main as download_main


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("base", "fast"), default="fast")
    parser.add_argument("--academic-research", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args, forwarded = parser.parse_known_args(argv)
    if args.execute and not args.academic_research:
        parser.error("Upstream licenses require --academic-research")
    if args.execute:
        forwarded.append("--execute")
    for part in ("shared", args.variant):
        download_main([str(Path(__file__).with_name(f"model.{part}.candidate.json")), *forwarded])


if __name__ == "__main__":
    main()
