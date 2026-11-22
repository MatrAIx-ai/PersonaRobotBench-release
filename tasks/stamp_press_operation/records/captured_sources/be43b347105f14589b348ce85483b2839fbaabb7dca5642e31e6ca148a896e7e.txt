"""Baseline push controller exposed through the common runner's policy factory.

Use the task-local launch.py with run_task.py and
``--policy <task_package>._support.runner_policy:create_policy``.

``factory(task)`` receives the package's ``isaac_task.PersonalizedTask`` adapter,
as every other PersonaRobotBench policy factory does. The returned object only
emits named joint-position targets; the runtime adapter rejects anything else.
"""
from __future__ import annotations


class RunnerPolicy:
    def __init__(self, task):
        from .kinematics import USDJointKinematics
        from .push_controller import PushController

        kinematics = USDJointKinematics(task.stage)
        self.controller = PushController(task.robot, kinematics, task.config, task.persona)
        self.phase_history = self.controller.phase_history

    def step(self, observation, dt):
        action = self.controller.step(observation, dt)
        return {"joint_targets_rad": action["joint_targets_rad"], "done": bool(action.get("done", False))}


def create_policy(task):
    return RunnerPolicy(task)
