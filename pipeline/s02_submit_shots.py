"""Compatibility import for orchestration.scheduler."""
import sys
from orchestration import scheduler as _implementation

sys.modules[__name__] = _implementation
