"""Benchmark interface for this behaviour task; see persona_robot_bench/native_behavior.py.

Scoring reads the complete measured history (every physics step's joint positions and object poses)
preserved in a separate episode array. The package's evaluator and its thresholds are unchanged.
"""
from persona_robot_bench.native_behavior import adapter_namespace

globals().update(adapter_namespace("greeting"))
