"""SeedVR2 7B release pin is consistent with the validated native Tela archive."""
import importlib


def test_seedvr2_7b_archive_pin_and_registration():
    adapter = importlib.import_module("models.video-enhance-001-seedvr2-7b-bf16-l40s.app")
    assert adapter.app.name == "011-seedvr2-7b-bf16-l40s"
    assert adapter.TELA_VERSION == "v0.5.26"
    assert adapter.TELA_URL == (
        "https://github.com/sfumato-ai/tela/releases/download/v0.5.26/"
        "tela-linux-x86_64-cu134.tar.gz"
    )
    assert adapter.TELA_SHA256 == "72379e49013b21d967f68a9345c20fce5f6837e4ef264fb8cfe7caaa52f07195"
