"""Compatibility with the imported supply task's existing contact-filter adapter.

No geometry, thresholds, native measured contact logic or evaluator is changed.
The selected persona is scorer-only here; SensorPolicy receives its normal
compiled public instruction independently.
"""

import re
import numpy as np


def imported_supply_task(persona):
    from persona_robot_bench.task_api import Task

    native = Task("20").native
    task = native.isaac_adapter(persona)
    original_reset = task.reset

    def reset(reset_objects=True):
        original_reset(reset_objects=reset_objects)
        names = list(task.robot.dof_names)
        home = native.read_config("robot.json")["home_joint_positions_rad"]
        q = np.array(
            [
                [
                    next((v for k, v in home.items() if re.fullmatch(k, n)), 0.0)
                    for n in names
                ]
            ],
            np.float32,
        )
        task.robot.set_dof_positions(q)
        task.robot.set_dof_velocities(np.zeros_like(q))
        task.robot.set_dof_position_targets(q)

    def apply_joint_targets(targets):
        names = list(task.robot.dof_names)
        if set(targets) - set(names) or not all(
            np.isfinite(v) for v in targets.values()
        ):
            raise ValueError("Invalid native supply-rack joint targets")
        if targets:
            task.robot.set_dof_position_targets(
                [list(targets.values())], dof_indices=[names.index(n) for n in targets]
            )

    def score():
        rows, rest = native._validated(task.benchmark_evidence())
        state = task.object_state()
        for name in state:
            state[name].update(rows[-1]["objects"][name])
            state[name]["rest_by_shelf_s"] = rest[name]
        result = native.evaluate(state, persona, require_contacts=True)
        result["native_evidence_origin"] = "native_contact_filter"
        result["native_sensor_samples"] = len(rows)
        return result

    task.reset = reset
    task.apply_joint_targets = apply_joint_targets
    task.score = score
    return task


def joint_schema(original_names, actuated):
    """Index passive tensor columns explicitly, without inventing joint values."""
    if len(actuated) != 43 or not set(actuated).issubset(original_names):
        raise ValueError(
            "Live articulation does not contain all 43 native revolute joints"
        )
    if any(original_names.count(n) != 1 for n in actuated):
        raise ValueError("Native actuated joint names must be unique")
    return [
        n if n in actuated else f"passive_tensor_column_{i}_{n}"
        for i, n in enumerate(original_names)
    ]
