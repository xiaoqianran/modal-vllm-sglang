"""Compatibility import for orchestration.collection."""
import sys
from orchestration import collection as _implementation

sys.modules[__name__] = _implementation
