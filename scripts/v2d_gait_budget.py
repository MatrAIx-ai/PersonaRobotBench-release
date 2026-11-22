"""Stop before a Gait action would exceed the episode's simulation budget.

Executed actions use the original GaitEnvironment unchanged. An action that
cannot fit is retained in the model response but never partially executed.
The initial one-second settle counts toward the episode deadline.
"""
import math
import numpy as np
from components_gait import RATE, gait_pose
from v2d_autonomous_policy import run_loop


def action_ticks(env, action):
    skill = action['skill']
    if skill == 'walk':
        if any(value is None for value in env.gait.values()):
            return 0  # The native action fails before advancing physics.
        steps = action.get('steps')
        if not isinstance(steps, int) or steps < 1:
            return 0
        gait = env.gait
        ticks = round(steps * (60. / gait['cadence_steps_per_min']) * RATE)
        posture = env.neutral.copy()
        for name, value in gait_pose(0., steps, gait['cadence_steps_per_min'],
                gait['step_length_leg_ratio'], gait['swing_knee_flexion_rad'],
                gait['stance_knee_flexion_rad'], gait['elbow_joint_rad']).items():
            posture[env.names.index(name)] += value
        if np.max(np.abs(env.command-posture)) > 1e-6:
            ticks += round(.8 * RATE)
        return ticks
    if skill in ('hold', 'stop'):
        return max(1, round((action.get('duration_s') or 1.) * RATE))
    if skill == 'done':
        return RATE
    return 0


class WouldExceedBudget(Exception):
    def __init__(self, evidence):
        self.evidence = evidence


class BudgetedEnvironment:
    def __init__(self, env, deadline):
        self.env = env
        self.deadline_ticks = math.floor(deadline * RATE)

    def observe(self):
        return self.env.observe()

    def record(self, events):
        return self.env.record(events)

    def execute(self, action):
        now = self.env.observe()['time_s']
        if not math.isfinite(now) or now < 0:
            raise ValueError('Invalid measured simulation time')
        current = round(now * RATE)
        duration = action_ticks(self.env, action)
        if current + duration > self.deadline_ticks:
            raise WouldExceedBudget(dict(time_s=now, action=action,
                action_ticks=duration, remaining_ticks=max(0, self.deadline_ticks-current),
                timestep_seconds=1./RATE, action_executed=False,
                scope='Entire simulated episode including initial settle'))
        return self.env.execute(action)


def run_bounded_gait_loop(env, planner, max_actions=64, max_sim_seconds=180):
    initial = env.observe()['time_s']
    if initial >= max_sim_seconds:
        return dict(status='simulation_budget_exhausted', events=list(env.events))
    try:
        return run_loop(BudgetedEnvironment(env, max_sim_seconds), planner,
                        max_actions=max_actions, max_sim_seconds=max_sim_seconds-initial)
    except WouldExceedBudget as stop:
        return dict(status='simulation_budget_exhausted', events=list(env.events),
                    budget_stop=stop.evidence)
