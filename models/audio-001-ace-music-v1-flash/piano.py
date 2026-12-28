"""One bounded ACE session. Keep original score alongside audio for offline export."""

import json
import subprocess
from pathlib import Path

import modal

from runtime.config.model_spec import validate
from runtime.serving.image_builder import build_image
from runtime.serving.modal_setup import model_mounts

HERE = Path(__file__).resolve().parent
app = modal.App("ace-009-piano")
if modal.is_local():
    config = validate(json.loads((HERE / "model.json").read_text()))
    image = build_image(config, offline=True).add_local_file(
        HERE / "model_impl/client.py", "/opt/piano_client.py"
    )
    options = {"image": image, "gpu": config["gpu"], "cpu": 4, "memory": 32768}
else:
    options = {}


@app.function(
    **options,
    volumes=model_mounts({}),
    timeout=900,
    retries=0,
    max_containers=1,
    scaledown_window=5,
)
def compose(spec, payload):
    import piano_client as client

    from runtime.config.model_cache import command_argv, verify_cache

    paths, _ = verify_cache(spec)
    argv = command_argv(spec, client.prepare_model_paths(paths))
    process = subprocess.Popen(argv)
    try:
        client.wait_ready(process, spec, timeout=600)
        api = client.build_client(spec)
        audio, job = api.generate_session(payload, timeout=240)
        job.update(api.score_details(job["id"]))
        return audio, job
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@app.local_entrypoint()
def main(
    grand: str = "",
    title: str = "QuietOrbit",
    seed: int = 71293,
    duration: int = 32,
    prompt: str = "Original intimate acoustic grand piano solo, instrumental only, one pianist, spacious nocturne in 4/4, 75 bpm, tender high melody over soft left hand broken chords, a lonely observatory at midnight, gentle resolved ending, no vocals, no percussion",
):
    import re

    if not re.fullmatch(r"[\w-]{1,64}", title) or not 10 <= duration <= 120:
        raise ValueError("Use a new simple title and 10-120 seconds")
    folder = Path("outputs/ace-piano") / title
    folder.mkdir(parents=True, exist_ok=False)
    payload = {
        "prompt": prompt,
        "duration": duration,
        "lyrics": "",
        "abc": True,
        "seed": seed,
    }
    audio, job = compose.remote(config, payload)
    (folder / (title + ".flac")).write_bytes(audio)
    (folder / "session.json").write_text(
        json.dumps({"payload": payload, "job": job}), encoding="utf8"
    )
    command = ["uv", "run", "--script", str(HERE / "export_score.py"), str(folder)]
    if grand:
        command.extend(["--grand", grand])
    subprocess.run(command, check=True)
