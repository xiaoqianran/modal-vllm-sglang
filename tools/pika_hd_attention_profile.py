"""Create a DiT-only cuDNN candidate from the deployed eight-step HD specification."""
import argparse
import copy
import json
from pathlib import Path


def cudnn_profile(base):
    command = base["command"]
    if (base["app_name"] != "002-pika-h3-hd-fl2va"
            or base["defaults"]["num_inference_steps"] != 8
            or "pika_h3_flex_turbo_8step_hd_fl2va.safetensors"
            not in " ".join(command)
            or any(flag.split("=")[0] in {"--component-attention-backends", "--attention-backend"}
                   for flag in command)):
        raise ValueError("Expected the deployed HD FL2VA eight-step baseline")
    candidate = copy.deepcopy(base)
    candidate.update(app_name="pika-hd-8step-cudnn-ab",
                     endpoint_label="pika-hd-8step-cudnn-ab", scaledown_window=120)
    candidate["command"].extend(["--component-attention-backends", "transformer=torch_cudnn_sdpa"])
    return candidate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path, help="New candidate specification path")
    args = parser.parse_args()
    profile = cudnn_profile(json.loads(args.baseline.read_text(encoding="utf-8")))
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(profile, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
