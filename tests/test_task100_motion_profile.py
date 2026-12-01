"""The arm's joint-space profile: one minimum-jerk move per path, not one per waypoint.

Regression for the Task 100 motion fix. The old loop restarted a smoothstep at every
waypoint, so the arm came to a full stop between segments; the path below pins the
properties that make the motion read as one continuous reach.
"""
import pytest

from persona_robot_bench.control import skills
from persona_robot_bench.control.motion import minimum_jerk


class _Arm:
    def __init__(self, q):
        self.q = dict(q)


class _Task:
    spec = {}


class _Env:
    """Minimal environment: records every commanded joint target, nothing else."""

    def __init__(self, q):
        self.arm = _Arm(q)
        self.task = _Task()
        self.done = False
        self.targets = {}
        self.commands = []

    def _apply(self, joints=None, **kwargs):
        if joints:
            self.commands.append(dict(joints))


def _run(waypoints, start=(0.0, 0.0), speed=1.2):
    env = _Env({"left_shoulder_pitch": start[0], "left_elbow": start[1]})
    skills._joint_path(env, waypoints, speed)
    return env


def test_minimum_jerk_endpoints_and_monotonicity():
    assert minimum_jerk(0.0) == pytest.approx(0.0)
    assert minimum_jerk(1.0) == pytest.approx(1.0)
    values = [minimum_jerk(k / 200) for k in range(201)]
    assert all(b >= a for a, b in zip(values, values[1:]))
    # Zero velocity at both ends: the first and last 1/200 of the move advance
    # far less than the middle does.
    first = values[1] - values[0]
    last = values[-1] - values[-2]
    middle = max(b - a for a, b in zip(values, values[1:]))
    assert first < middle * 0.05 and last < middle * 0.05


def test_path_ends_exactly_on_the_last_goal():
    goals = [{"left_shoulder_pitch": 0.3, "left_elbow": 0.1},
             {"left_shoulder_pitch": 0.6, "left_elbow": 0.2},
             {"left_shoulder_pitch": 0.9, "left_elbow": 0.3}]
    env = _run(goals)
    assert env.arm.q == goals[-1]
    last = env.commands[-1]
    assert last["left_shoulder_pitch"] == pytest.approx(0.9)
    assert last["left_elbow"] == pytest.approx(0.3)


def test_move_is_continuous_through_the_intermediate_waypoint():
    goals = [{"left_shoulder_pitch": 0.3, "left_elbow": 0.2},
             {"left_shoulder_pitch": 0.6, "left_elbow": 0.4},
             {"left_shoulder_pitch": 0.9, "left_elbow": 0.6}]
    env = _run(goals)
    pitch = [c["left_shoulder_pitch"] for c in env.commands]
    deltas = [abs(b - a) for a, b in zip(pitch, pitch[1:])]
    peak = max(deltas)

    # It starts and settles at rest, but does not stop at the middle goal.
    assert deltas[0] < peak * 0.10
    assert deltas[-1] < peak * 0.10
    crossing = min(range(len(pitch)), key=lambda i: abs(pitch[i] - 0.6))
    assert 0 < crossing < len(pitch) - 1
    around = max(deltas[max(0, crossing - 1):crossing + 2])
    assert around > peak * 0.50


def test_single_segment_move_still_reaches_its_goal():
    goals = [{"left_shoulder_pitch": -0.4, "left_elbow": 0.25}]
    env = _run(goals, start=(0.0, 0.0))
    assert env.arm.q == {"left_shoulder_pitch": -0.4, "left_elbow": 0.25}
    assert len(env.commands) >= 3


def test_empty_waypoints_is_a_no_op():
    env = _run([])
    assert env.commands == []
    assert env.arm.q == {"left_shoulder_pitch": 0.0, "left_elbow": 0.0}


def test_fixture_push_uses_a_quintic_profile():
    """The monitor's contact push settles without an acceleration step at either end."""
    from persona_robot_bench.control.process_skills import fixture_motion

    samples = list(fixture_motion(0.0, 0.6, 0.3, "revolute", "minimum_jerk"))
    assert samples[-1] == pytest.approx(0.6)
    deltas = [b - a for a, b in zip([0.0] + samples, samples)]
    peak = max(deltas)
    assert deltas[0] < peak * 0.05 and deltas[-1] < peak * 0.05
    # Acceleration is continuous too: the second difference stays small at the ends,
    # which a smoothstep does not guarantee.
    accel = [b - a for a, b in zip(deltas, deltas[1:])]
    assert abs(accel[0]) < peak * 0.10 and abs(accel[-1]) < peak * 0.10


def test_unknown_fixture_profile_is_refused():
    from persona_robot_bench.control.process_skills import fixture_motion
    from persona_robot_bench.control.skills import SkillFailed

    with pytest.raises(SkillFailed):
        list(fixture_motion(0.0, 1.0, 0.3, "revolute", "ease_in_out"))


def test_task_opts_its_fixture_push_into_a_supported_profile():
    """The task's config/benchmark.json must name a profile fixture_motion accepts."""
    import json
    from pathlib import Path
    from persona_robot_bench.control.process_skills import fixture_motion

    spec = json.loads(Path("tasks/monitor_adjustment/config/benchmark.json").read_text())
    profile = spec.get("operate", {}).get("profile")
    assert profile is not None, "the monitor task must declare its operate profile"
    samples = list(fixture_motion(0.0, 0.2, 0.3, "revolute", profile))
    assert samples[-1] == pytest.approx(0.2)
