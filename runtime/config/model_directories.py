"""Source directory numbering only; deployment manifests retain their original identity."""
from pathlib import Path

# Retired source names and numbers stay reserved for backwards-compatible CLI
# selection. Never use these aliases to rewrite remote app/cache identities.
MOVED_DIRECTORIES = {
    "006-minimax-h3-image-vllm": "005-minimax-h3-image-vllm",
    "018-seedvr2-3b-int8-tela": "011-seedvr2-3b-int8-tela",
    "021-singularity-v3-sglang": "010-singularity-v3-sglang",
    "032-qwen-image-21-vllm": "024-qwen-image-21-vllm",
    "033-flux-3-image-klein-vllm": "025-flux-3-image-klein-vllm",
    "034-flux-3-image-klein-resident": "025-flux-3-image-klein-resident",
}
RETIRED_NUMBERS = {name.partition("-")[0]: target for name, target in MOVED_DIRECTORIES.items()}

# Preserve the original numeric selection, not the lexicographic first variant.
FAMILY_DEFAULTS = {
    "005": "005-minimax-h3-image-sglang",
    "024": "024-qwen-image-21",
    "025": "025-flux-3-image-klein",
}


def canonical_selector(selector):
    return MOVED_DIRECTORIES.get(selector, RETIRED_NUMBERS.get(selector, selector))


def require_current_directory(directory):
    if directory.partition("-")[0] in RETIRED_NUMBERS:
        raise ValueError(f"Retired model directory number: {directory}; choose its family number or a new number")


def resolve_model_file(path, root):
    """Resolve historical local model manifest paths, never arbitrary/Volume paths."""
    path = Path(path)
    if (not path.exists() and path.parent.name in MOVED_DIRECTORIES
            and path.parent.parent.resolve() == (Path(root) / "models").resolve()):
        return path.parent.with_name(MOVED_DIRECTORIES[path.parent.name]) / path.name
    return path
