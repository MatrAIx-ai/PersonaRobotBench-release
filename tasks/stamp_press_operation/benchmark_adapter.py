"""Benchmark interface for this contact-driven push task; see persona_robot_bench/native_push.py.

Scoring reads the complete native 120 Hz trace preserved in a separate episode array. The
native evaluator, its tolerances and the package's push controller are unchanged.
"""
from persona_robot_bench.native_push import adapter_namespace

globals().update(adapter_namespace("stamp_press_operation"))
