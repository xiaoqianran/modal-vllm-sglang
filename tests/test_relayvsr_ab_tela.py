"""Offline tests for the bounded Tela RelayVSR batch adapter."""
import importlib.util
from pathlib import Path
import pytest

path = Path(__file__).resolve().parents[1] / "experiments" / "relayvsr_ab_tela.py"
spec = importlib.util.spec_from_file_location("relayvsr_ab_tela", path)
relay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relay)


@pytest.mark.parametrize("original,expected", [
    ("blocks.0.attn1.to_q.weight", "blocks.0.self_attn.q.weight"),
    ("blocks.29.attn2.to_out.0.bias", "blocks.29.cross_attn.o.bias"),
    ("blocks.2.ffn.net.0.proj.weight", "blocks.2.ffn.0.weight"),
    ("blocks.3.norm2.weight", "blocks.3.norm3.weight"),
    ("prompt_embeds", "positive_conditioning"),
    ("lq_proj.out_proj.weight", "lq_proj_in.linear.weight"),
    ("condition_embedder.time_proj.weight", "time_projection.1.weight"),
    ("scale_shift_table", "head.modulation"),
])
def test_bf16_checkpoint_key_map(original, expected):
    assert relay.map_key(original) == expected


def test_native_batch_contract():
    command = relay.native_batch_command(Path("guides.txt"), Path("native"))
    assert command[2:4] == ["--guides", "guides.txt"]
    assert ":x4:quant=bf16:" in command[command.index("--upscaler")+1]
    assert command[command.index("--crf")+1] == "0"
    assert command[command.index("--pix-fmt")+1] == "yuv420p"
    assert command[command.index("--seed")+1] == "42"
    assert "%guide%.mp4" in command[command.index("-o")+1]
    assert relay.FILTER == "crop=5376:3024:0:24,scale=3840:2160:flags=lanczos"


def test_native_clip_log_parse():
    line = ("[tela:clip] i=1/10 guide=/volume/source/01-is-iceland.mp4 "
            "out=/tmp/native/01-is-iceland.mp4 hit=0 encode_ms=10.20 "
            "sample_ms=4000.00 decode_ms=20222.55 s=30.11")
    match = relay.CLIP_PATTERN.search(line)
    assert match and match.groups() == (
        "1","10","/volume/source/01-is-iceland.mp4","/tmp/native/01-is-iceland.mp4",
        "0","10.20","4000.00","20222.55","30.11")


def test_media_contract_no_frame_truncation():
    good = {"width":3840,"height":2160,"frames":124,"fps":"24"}
    entry = {"fps":24,"frames":124}
    relay.validate_media(good,(3840,2160),entry)
    for altered in ({"frames":123},{"width":4096},{"fps":"25"}):
        with pytest.raises(RuntimeError):
            relay.validate_media({**good,**altered},(3840,2160),entry)
