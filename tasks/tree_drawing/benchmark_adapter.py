"""Measured contact bridge and task-local privileged drawing expert."""
from scripts.planner_temporal_contacts import adapter_namespace
globals().update(adapter_namespace('tree_drawing'))

from tasks.tree_drawing.expert_plan import make_expert
expert_plan = make_expert(CONFIG)
