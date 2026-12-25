"""Send local WAV files to the deployed private Modal Jev SDK endpoint."""
import argparse
import base64
import json
from pathlib import Path, PureWindowsPath
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from runtime.serving.audio_decision import decode_item, MAX_AUDIO_BYTES, MAX_BATCH
from runtime.utils.files import read_json

CONFIG = Path(__file__).with_name("decision.json")


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def load_items(path):
    path = Path(path)
    if path.stat().st_size > 65536:
        raise ValueError("Request JSON exceeds 64 KiB")
    value = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_pairs)
    requests = value if isinstance(value, list) else [value]
    if not 1 <= len(requests) <= MAX_BATCH:
        raise ValueError("Expected one or two decision requests")
    items = []
    for request in requests:
        if not isinstance(request, dict) or not isinstance(request.get("audio"), list):
            raise ValueError("Expected local audio paths")
        request = dict(request)
        names = request.pop("audio")
        if not 1 <= len(names) <= 2:
            raise ValueError("Expected one or two audio paths")
        audio = []
        for name in names:
            if (not isinstance(name, str) or not name or ":" in name or PureWindowsPath(name).anchor
                    or ".." in PureWindowsPath(name).parts):
                raise ValueError("Only local WAV files are supported")
            file = (path.parent / name).resolve()
            if not file.is_relative_to(path.parent.resolve()) or not file.is_file():
                raise ValueError("Audio must be a file under the request directory")
            with file.open("rb") as stream:
                data = stream.read(MAX_AUDIO_BYTES + 1)
            if len(data) > MAX_AUDIO_BYTES:
                raise ValueError("Audio exceeds byte limit")
            audio.append(base64.b64encode(data).decode("ascii"))
        item = {"request": request, "audio": audio}
        decode_item(item)
        items.append(item)
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--execute", action="store_true", help="Explicitly submit billed GPU inference")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    items = load_items(args.request)
    if not args.execute:
        print(json.dumps({"mode": "plan", "requests": len(items),
                          "tasks": [i["request"]["task"] for i in items]}))
        return
    if args.output and args.output.exists():
        parser.error("Output already exists")
    import modal
    spec = read_json(CONFIG)
    result = modal.Cls.from_name(spec["app_name"], spec["modal_class"])().decide.remote(items)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
