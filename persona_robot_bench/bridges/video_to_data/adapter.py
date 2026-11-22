"""Compatibility alias for :mod:`v2d_workflow.adapter`."""
import sys
from v2d_workflow import adapter as _implementation

# Keep a single module object, including attributes patched by existing callers.
sys.modules[__name__] = _implementation
