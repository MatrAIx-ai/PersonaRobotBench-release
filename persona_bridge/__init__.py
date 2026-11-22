"""Portable persona → personalized robot instruction interface.

Core imports use only the Python standard library. NumPy is needed only for
the optional GR00T adapter; Isaac Sim is needed only for physical execution.
"""
from .catalog import export_case, load_task, task_catalog
from .instructions import personalize_instruction
from .profiles import load_profile, normalize_profile

__all__ = ["export_case", "load_task", "task_catalog", "personalize_instruction",
           "load_profile", "normalize_profile"]
