"""Compatibility import for orchestration.planner."""
import sys
from orchestration import planner as _implementation

sys.modules[__name__] = _implementation
