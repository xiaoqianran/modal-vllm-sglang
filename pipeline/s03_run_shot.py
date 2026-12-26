"""Compatibility import for orchestration.execution."""
import sys
from orchestration import execution as _implementation

sys.modules[__name__] = _implementation
