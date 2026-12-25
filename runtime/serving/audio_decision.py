"""Private SDK-only audio decisions; never enters the media task scheduler."""
import base64
import io
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import wave

import modal

from runtime.config.model_spec import validate, decision_load_options
from runtime.config.model_cache import verify_cache, cache_directory
from runtime.serving.modal_setup import model_mounts, model_volume
from runtime.serving.model_runtime import build_image
from runtime.utils.files import read_json

MAX_SECONDS = 60
MAX_BATCH = 2
MAX_AUDIO_BYTES = MAX_SECONDS * 16000 * 2 + 65536
EXPECTED_MODEL = "qwen-audio-3.1-jev"
FIELDS = {"task", "question_id", "question", "criteria", "audio_roles", "score_values"}


def validate_wav(data):
    if not isinstance(data, bytes) or len(data) > MAX_AUDIO_BYTES:
        raise ValueError("Audio exceeds the WAV byte limit")
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (1, 2, 16000, "NONE"):
                raise ValueError("Expected mono 16 kHz PCM16 WAV")
            frames = wav.getnframes()
            if not 0 < frames <= MAX_SECONDS * 16000 or len(wav.readframes(frames)) != frames * 2:
                raise ValueError("Empty, oversized or truncated WAV")
            return frames
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError("Invalid WAV") from exc


def validate_question(request):
    if not isinstance(request, dict) or request.keys() - FIELDS:
        raise ValueError("Unknown decision fields (streaming is not supported)")
    task = request.get("task")
    if task not in ("choice", "noul", "score"):
        raise ValueError("task must be choice, noul or score")
    for key, value, limit in (
        ("question", request.get("question"), 4096),
        ("question_id", request.get("question_id", "q1"), 128),
    ):
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            raise ValueError(f"Invalid {key}")
    # The upstream SDK is the authority for task-specific criteria semantics.
    # Bound the trusted transport before loading the GPU or writing files.
    encoded = json.dumps(request, allow_nan=False, ensure_ascii=False).encode("utf-8")
    if len(encoded) > 32768:
        raise ValueError("Decision metadata exceeds 32 KiB")
    roles = request.get("audio_roles")
    if "audio_roles" in request and (not isinstance(roles, list) or any(
            role not in ("input", "reference", "comparison") for role in roles)):
        raise ValueError("Invalid audio roles")
    def text(x):
        return isinstance(x, str) and bool(x.strip())

    criteria = request.get("criteria")
    if task == "choice":
        if isinstance(criteria, dict):
            pairs = list(criteria.items())
        elif isinstance(criteria, list) and all(text(x) for x in criteria):
            pairs = [(x, None) for x in criteria]
        elif isinstance(criteria, list) and all(isinstance(x, dict) and
                set(x) == {"name", "description"} for x in criteria):
            pairs = [(x["name"], x["description"]) for x in criteria]
        else:
            raise ValueError("Invalid choice criteria")
        if (not 2 <= len(pairs) <= 64 or any(not text(k) or (v is not None and not text(v))
                for k, v in pairs) or len({k for k, _ in pairs}) != len(pairs)):
            raise ValueError("Provide 2–64 distinct, named choices")
    elif task == "noul" and "criteria" in request:
        if not ((criteria == [0, 1] and all(type(x) in (int, float) for x in criteria)) or
                (isinstance(criteria, dict) and set(criteria) == {"true", "false"}
                 and all(text(x) for x in criteria.values()))):
            raise ValueError("Invalid noul criteria")
    elif task == "score":
        if (not isinstance(criteria, list) or not 2 <= len(criteria) <= 10
                or not all(text(x) for x in criteria) or len(set(criteria)) != len(criteria)):
            raise ValueError("Provide 2–10 distinct ordered score levels")
    if "score_values" in request:
        values = request["score_values"]
        if (task != "score" or not isinstance(values, list) or len(values) != len(criteria)
                or any(type(x) not in (int, float) or not -sys.float_info.max <= x <= sys.float_info.max
                       for x in values) or any(a >= b for a, b in zip(values, values[1:]))):
            raise ValueError("score_values must match score levels and increase strictly")
    return dict(request, question_id=request.get("question_id", "q1"))


def decode_item(item):
    if not isinstance(item, dict) or set(item) != {"request", "audio"}:
        raise ValueError("Expected request and audio attachments")
    request = validate_question(item["request"])
    audio = item["audio"]
    if not isinstance(audio, list) or not 1 <= len(audio) <= 2:
        raise ValueError("One or two audio attachments are required")
    if "audio_roles" in request and len(request["audio_roles"]) != len(audio):
        raise ValueError("Audio roles must match attachments")
    decoded, frames = [], 0
    for value in audio:
        if not isinstance(value, str) or len(value) > 4 * ((MAX_AUDIO_BYTES + 2) // 3):
            raise ValueError("Invalid or oversized audio attachment")
        try:
            data = base64.b64decode(value, validate=True)
        except ValueError as exc:
            raise ValueError("Invalid base64 audio") from exc
        frames += validate_wav(data)
        decoded.append(data)
    if frames > MAX_SECONDS * 16000:
        raise ValueError("Total audio duration exceeds 60 seconds")
    return request, decoded


def run_decisions(engine, items, *, normalize, bundle, validate_response, timings=None):
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_BATCH:
        raise ValueError("Expected one or two decision requests")
    started = time.monotonic()
    decoded = [decode_item(item) for item in items]
    validated = time.monotonic()
    with TemporaryDirectory(prefix="jev-") as directory:
        root = Path(directory)
        requests = []
        for index, (request, audio) in enumerate(decoded):
            paths = []
            for number, content in enumerate(audio):
                path = root / f"{index}-{number}.wav"
                path.write_bytes(content)
                paths.append(str(path))
            requests.append(normalize(dict(request, audio=paths)))
        prepared = time.monotonic()
        responses = engine.infer_batch(requests)
        inferred = time.monotonic()
        if not isinstance(responses, list) or len(responses) != len(requests):
            raise RuntimeError("Decision response cardinality mismatch")
        results = []
        for request, response in zip(requests, responses):
            envelope = bundle(request)
            envelope["checkpoint"] = {"variant": EXPECTED_MODEL}
            checked = validate_response(envelope, response)
            # Enforce JSON transport; never leak tensors or request paths.
            results.append({"model": checked["model"], "answers": checked["answers"]})
        if timings is not None:
            timings.update(validate_input_seconds=round(validated-started, 6),
                           prepare_input_seconds=round(prepared-validated, 6),
                           engine_call_seconds=round(inferred-prepared, 6),
                           validate_output_seconds=round(time.monotonic()-inferred, 6))
        return results


def create_engine(spec, checkpoint, cache):
    from qwen_audio_jev import JevVLLMModel

    return JevVLLMModel(
        checkpoint=str(checkpoint), variant=EXPECTED_MODEL, seq_length=2048,
        gpu_memory_utilization=0.88, max_num_seqs=2,
        jev_precision="reference", backbone_cache_dir=str(cache),
        **decision_load_options(spec),
    )


class Decision:
    @modal.enter()
    def start(self):
        start = time.monotonic()
        spec = validate(read_json(Path("/opt/decision.json")))
        if spec["kind"] != "decision":
            raise ValueError("Expected decision configuration")
        paths, self.cache_fingerprint = verify_cache(spec, phase="engine_start")
        checked = time.monotonic()
        cache = Path(cache_directory(spec)) / "engine-cache" / spec["revision"]
        cache.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(spec, paths["model"], cache)
        self.volume = model_volume()
        self.cache_committed = False
        self.profile = spec.get("decision_profile", False)
        self.calls = 0
        if self.profile:
            print(json.dumps({"event": "jev_prepare", "engine_lazy": True,
                              "cache_and_spec_seconds": round(checked-start, 6),
                              "sdk_setup_seconds": round(time.monotonic()-checked, 6),
                              "load_options": decision_load_options(spec)}), flush=True)

    @modal.method()
    def decide(self, items: list) -> dict:
        from qwen_audio_jev.protocol import normalize_request, bundle_for, validate_response

        start = time.monotonic()
        self.calls += 1
        timings = {} if self.profile else None
        results = run_decisions(self.engine, items, normalize=normalize_request,
                                bundle=bundle_for, validate_response=validate_response,
                                timings=timings)
        before_commit = time.monotonic()
        if not self.cache_committed:
            self.volume.commit()
            self.cache_committed = True
        if timings is not None:
            print(json.dumps({"event": "jev_decide_timing", "call": self.calls, "count": len(results),
                              **timings, "commit_seconds": round(time.monotonic()-before_commit, 6),
                              "seconds": round(time.monotonic()-start, 6)}), flush=True)
        return {"results": results, "model": EXPECTED_MODEL,
                "cache_fingerprint": self.cache_fingerprint,
                "seconds": round(time.monotonic() - start, 3)}


def create_decision_app(config_path):
    config_path = Path(config_path)
    spec = validate(read_json(config_path))
    if spec["kind"] != "decision":
        raise ValueError("Expected decision configuration")
    app = modal.App(spec["app_name"])
    image = build_image(spec, offline=True).add_local_file(
        str(config_path), "/opt/decision.json", copy=False)
    handle = app.cls(
        image=image, serialized=False, gpu=spec["gpu"], cpu=spec["cpu"],
        memory=spec["memory"], volumes=model_mounts(spec),
        min_containers=0, max_containers=1, buffer_containers=0,
        scaledown_window=spec["scaledown_window"],
        startup_timeout=spec["startup_timeout"], timeout=spec["timeout"],
    )(Decision)
    return app, handle
