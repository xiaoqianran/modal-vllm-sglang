from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'models'/'3d-001-wangp-pixal3d'
MOD=ROOT/'models'/'3d-002-wangp-trellis2'
sys.path[:0]=[str(ROOT),str(BASE),str(MOD)]
from trellis2_runner import native_config_path, SETTINGS

def test_wangp_native_config_path(tmp_path):
    config=native_config_path(tmp_path/'runtime')
    assert config.name=='wgp_config.json'
    assert config.parent.is_dir()
    assert config.parent == tmp_path/'runtime'

def test_native_pbr_has_no_refiner():
    assert SETTINGS['model_type']=='trellis2_shape'
    assert SETTINGS['model_mode']==3
    assert SETTINGS['spatial_upsampling']==''
    assert SETTINGS['temporal_upsampling']=='trellis2_texture'
    assert SETTINGS['temporal_postprocessing_parameters']['texture_size']==4096
