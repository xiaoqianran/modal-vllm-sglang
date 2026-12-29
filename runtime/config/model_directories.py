"""Source category/family numbers, independent of immutable deployment identity."""
from importlib import import_module
from pathlib import Path
import re

# The old global numbers are a fixed compatibility namespace. Future families
# get the next category-local number; they never claim an old bare number.
LEGACY_GROUPS = {
    "001": "image-001", "005": "image-002", "008": "image-003",
    "016": "image-004", "024": "image-005", "025": "image-006",
    "002": "video-001", "010": "video-002", "019": "video-003",
    "028": "video-004",
    "011": "video-enhance-001", "012": "video-enhance-002",
    "013": "video-enhance-003", "017": "video-enhance-004",
    "009": "music-001", "020": "audio-001", "026": "audio-002",
    "027": "audio-003",
    "007": "language-001", "022": "language-002", "023": "language-003",
    "030": "language-004", "029": "world-001",
}
# Retain the six aliases established before category-local numbering.
MOVED_DIRECTORIES = {
    "006-minimax-h3-image-vllm": "image-002-minimax-h3-image-vllm",
    "018-seedvr2-3b-int8-tela": "video-enhance-001-seedvr2-3b-int8-tela",
    "021-singularity-v3-sglang": "video-002-singularity-v3-sglang",
    "032-qwen-image-21-vllm": "image-005-qwen-image-21-vllm",
    "033-flux-3-image-klein-vllm": "image-006-flux-3-image-klein-vllm",
    "034-flux-3-image-klein-resident": "image-006-flux-3-image-klein-resident",
}
RETIRED_NUMBERS = {name.partition("-")[0]: target for name, target in MOVED_DIRECTORIES.items()}

# Preserve the previous category's exact directory aliases, not its short IDs.
CATEGORY_MOVES = {
    "audio-001-ace-music-v1-flash": "music-001-ace-music-v1-flash",
    "audio-002-qwen-audio-jev": "audio-001-qwen-audio-jev",
    "audio-003-hunyuanvideo-foley": "audio-002-hunyuanvideo-foley",
    "audio-004-neutts-mini-1": "audio-003-neutts-mini-1",
}

FAMILY_DEFAULTS = {
    "image-002": "image-002-minimax-h3-image-sglang",
    "image-003": "image-003-ming-image-design",
    "image-005": "image-005-qwen-image-21",
    "image-006": "image-006-flux-3-image-klein",
    "language-005": "language-005-lumine2-sash",
}

CATEGORY_PATTERN = r"(?:image|video-enhance|video|audio|music|language|world|3d)"
DIRECTORY_PATTERN = re.compile(rf"({CATEGORY_PATTERN}-[0-9]{{3}})-[a-z0-9]+(?:[.-][a-z0-9]+)*")


def family_number(directory):
    match = DIRECTORY_PATTERN.fullmatch(directory)
    if not match or match.group(1).endswith("-000"):
        raise ValueError(f"Invalid model directory: {directory}; use category-NNN-model")
    return match.group(1)


def canonical_selector(selector):
    if selector in CATEGORY_MOVES:
        return CATEGORY_MOVES[selector]
    if selector in MOVED_DIRECTORIES:
        return MOVED_DIRECTORIES[selector]
    if selector in RETIRED_NUMBERS:
        return RETIRED_NUMBERS[selector]
    number, separator, suffix = selector.partition("-")
    if number in LEGACY_GROUPS:
        return LEGACY_GROUPS[number] + separator + suffix
    return selector


def require_current_directory(directory):
    if directory in CATEGORY_MOVES:
        raise ValueError(f"Retired model directory: {directory}; use {CATEGORY_MOVES[directory]}")
    if directory.partition("-")[0] in RETIRED_NUMBERS:
        raise ValueError(f"Retired model directory number: {directory}; use category-NNN-model")
    return family_number(directory)


def canonical_model_module(name):
    """Resolve source moves without changing manifest module names/hashes."""
    first, separator, remainder = name.partition(".")
    if first == "models" and separator:
        directory, dot, suffix = remainder.partition(".")
        name = first + "." + canonical_selector(directory) + dot + suffix
    return name


def import_model_module(name):
    return import_module(canonical_model_module(name))


def resolve_model_file(path, root):
    """Resolve historical local model manifest paths, never arbitrary/Volume paths."""
    path = Path(path)
    if (not path.exists()
            and path.parent.parent.resolve() == (Path(root) / "models").resolve()):
        return path.parent.with_name(canonical_selector(path.parent.name)) / path.name
    return path
