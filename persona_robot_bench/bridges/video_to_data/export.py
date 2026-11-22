"""Compatibility alias for :mod:`v2d_workflow.export`."""
import sys
from v2d_workflow import export as _implementation

sys.modules[__name__] = _implementation
