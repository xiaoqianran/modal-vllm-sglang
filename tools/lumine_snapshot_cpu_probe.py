"""Real remote CPU preflight; no GPU allocation or snapshot."""
import json
from pathlib import Path
import sys
import modal

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runtime.config.model_spec import validate
from runtime.config.storage import VOLUME_MOUNT,VOLUME_SUB_PATH,runtime_volume_name
from runtime.serving.image_builder import build_image
from runtime.serving.lumine_snapshot_cpu import prep_snapshot

if modal.is_local():
    app=modal.App("lumine-snapshot-cpu-preflight-1229")
    cfg=ROOT/"models/language-005-lumine2-sash-wheels/model.json"
    spec=validate(json.loads(cfg.read_text(encoding="utf-8")))
    image=build_image(spec,offline=True).add_local_file(str(cfg),"/opt/model.json",copy=False)
    volume=modal.Volume.from_name(runtime_volume_name(),create_if_missing=False)
    prepare=app.function(image=image,cpu=2,memory=4096,min_containers=0,max_containers=1,
                         scaledown_window=5,timeout=60,startup_timeout=120,retries=0,
                         volumes={VOLUME_MOUNT:volume.with_mount_options(read_only=True,sub_path=VOLUME_SUB_PATH)})(prep_snapshot)
    @app.local_entrypoint()
    def main(output:str):
        result={"app_id":app.app_id,"prep":json.loads(prepare.remote()),"ok":True}
        Path(output).write_text(json.dumps(result,indent=2),encoding="utf-8")
        print(json.dumps(result),flush=True)
