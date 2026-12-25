"""Dedicated deployment for Qwen-Audio-Jev (private Modal SDK)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from runtime.serving.audio_decision import create_decision_app

app, Decision = create_decision_app(Path(__file__).with_name("decision.json"))
