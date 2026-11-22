"""PersonaRobotBench benchmark layer: tasks, scoring, recording and protocol.

Importing this package never starts a simulator; Isaac Sim code lives in
`persona_robot_bench.sim` and is imported only by simulator entry points.
"""
from .registry import all_tasks, resolve
from .task_api import load_task
from .persona.schema import PersonaSample

__all__ = ["all_tasks", "resolve", "load_task", "PersonaSample"]
