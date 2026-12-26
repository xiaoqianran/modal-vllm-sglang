"""CPU-only, built-in voices. Neither speaker cloning nor user files are accepted."""
import warnings

SAMPLE_RATE = 24000
VOICES = {"en": "amelia", "zh": "mei", "ja": "haruka", "de": "jonas", "es": "lucia",
          "fr": "camille", "it": "giulia", "ko": "minji", "pt": "rafael"}


def load(paths):
    from neutts import NeuTTSMini

    return NeuTTSMini(str(paths["model"]), n_threads=4, neural_engine="off",
                      seed=0, telemetry=False)


def infer(engine, *, text, language="en"):
    if not isinstance(text, str) or not text.strip() or len(text) > 512:
        raise ValueError("text must have 1..512 characters")
    if not isinstance(language, str) or language not in VOICES:
        raise ValueError("Unsupported language; choose: " + ", ".join(VOICES))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*(?:truncat|stopped at the 30 s limit).*", category=Warning)
        audio = engine.infer(text.strip(), language=language, speaker=VOICES[language])
    return audio, SAMPLE_RATE
