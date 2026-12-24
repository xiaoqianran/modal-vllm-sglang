"""File-level checks shared by native x2 video adapters."""
import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path

from runtime.utils.media import media_suffix


def probe(path):
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams",
         "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, timeout=60,
    ).stdout)
    stream = next((entry for entry in info["streams"] if entry.get("codec_type") == "video"), None)
    if stream is None:
        raise ValueError("No video stream found")
    audio_count = sum(entry.get("codec_type") == "audio" for entry in info["streams"])
    return (int(stream["width"]), int(stream["height"]),
            Fraction(stream["avg_frame_rate"]), float(info["format"]["duration"]), audio_count)


MAX_CFR_FRAMES = 100_000


def frame_cadence(path, fps):
    """Demux the bounded MP4 packet timeline; sorting permits B-frame decode order."""
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-read_intervals", f"%+#{MAX_CFR_FRAMES + 1}", "-show_packets", "-show_streams",
         "-show_entries", "stream=nb_frames,time_base:packet=pts",
         "-of", "json", str(path)], capture_output=True, text=True, check=True, timeout=60,
    ).stdout)
    try:
        stream = info["streams"][0]
        count = int(stream["nb_frames"])
        time_base = Fraction(stream["time_base"])
        pts = sorted(int(packet["pts"]) for packet in info["packets"])
    except (KeyError, ValueError, TypeError, IndexError, ZeroDivisionError) as exc:
        raise ValueError("Native x2 requires MP4 with a known frame count and PTS") from exc
    if not 0 < count <= MAX_CFR_FRAMES or count != len(pts) or time_base <= 0:
        raise ValueError("Native x2 requires a complete, bounded MP4 frame timeline")
    step = 1 / (fps * time_base)
    if (any(b <= a for a, b in zip(pts, pts[1:]))
            or any(abs(actual - pts[0] - index * step) > 1 for index, actual in enumerate(pts))):
        raise ValueError("Native x2 currently requires constant frame rate (CFR)")
    return count


def validate_input(payload, *, exact_size=None):
    width, height, fps, seconds, audio_count = probe(Path(payload["video_path"]))
    if not (0 < width <= 1920 and 0 < height <= 1080 and fps > 0
            and math.isfinite(seconds) and seconds > 0):
        raise ValueError("Native x2 transform requires a valid MP4 video up to 1920x1080")
    if exact_size is not None and (width, height) != exact_size:
        raise ValueError(f"Native x2 transform requires {exact_size[0]}x{exact_size[1]} input")
    return width, height, fps, seconds, audio_count, frame_cadence(payload["video_path"], fps)


def validate_output(target, source):
    width, height, fps, seconds, audio_count, frame_count = source
    with target.open("rb") as stream:
        media_suffix(stream.read(32), "video")
    out_w, out_h, out_fps, out_seconds, out_audio_count = probe(target)
    if out_audio_count != audio_count:
        raise ValueError("Native transform changed the number of audio tracks")
    if ((out_w, out_h) != (width * 2, height * 2)
            or out_fps <= 0 or abs(float(out_fps - fps)) > 0.01
            or not math.isfinite(out_seconds) or abs(out_seconds - seconds) > max(0.1, 2 / float(fps))):
        raise ValueError("Native x2 output dimensions, FPS or duration differ from contract")
    if frame_cadence(target, out_fps) != frame_count:
        raise ValueError("Native x2 output frame count changed")
    return target, "video/mp4"


def mux_video(source, raw, target, *, crop_4k=False, timeout=300):
    if not raw.is_file() or not raw.stat().st_size:
        raise RuntimeError("Native transform produced no video")
    video_options = (["-vf", "crop=3840:2160:0:8", "-c:v", "libx264",
                      "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p"]
                     if crop_4k else ["-c:v", "copy"])
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(raw), "-i", str(source), "-map", "0:v:0",
                    "-map", "1:a?", *video_options, "-c:a", "copy",
                    "-shortest", str(target)], check=True, timeout=timeout)
