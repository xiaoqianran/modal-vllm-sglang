import hashlib
import json
import struct

import pytest

from tools.singularity_v3_benchmark import CHECKPOINT, PARAMETERS, prepare, reference_png


def test_singularity_benchmark_fixture(tmp_path):
    folder = tmp_path / "comparison"
    manifest = prepare(folder)
    image = (folder / "reference.png").read_bytes()
    assert image == reference_png()
    assert image[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", image[16:24]) == (864, 480)
    assert manifest["reference"]["sha256"] == hashlib.sha256(image).hexdigest()
    assert manifest["checkpoint"] == CHECKPOINT
    assert manifest["parameters"] == PARAMETERS
    assert set(manifest["engines"]) == {"sglang", "tela", "vllm-omni"}
    assert all(row["status"] == "not_run" for row in manifest["engines"].values())
    assert json.loads((folder / "manifest.json").read_text()) == manifest
    assert (folder / "prompt.txt").read_text() == manifest["prompt"]
    with pytest.raises(FileExistsError):
        prepare(folder)
