"""Compatibility alias for :mod:`v2d_workflow.ingestion`."""
import sys
from v2d_workflow import ingestion as _implementation

sys.modules[__name__] = _implementation
