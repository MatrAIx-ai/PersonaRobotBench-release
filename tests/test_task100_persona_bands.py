"""Task 100 keeps its three persona outcomes separable and still accepts an honest execution.

The bands are authored in degrees and converted once by the native scorer. These tests
pin the numbers the model comparison and the physical runs both depend on:
an execution within 4 degrees of the reference pose passes, the wrong persona does not,
and no state satisfies two personas.
"""
import itertools
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks" / "monitor_adjustment"
sys.path[:0] = [str(ROOT), str(TASK)]

from scripts.expansion_task_logic import ExpansionTaskLogic  # noqa: E402

LOGIC = ExpansionTaskLogic(TASK)
CRITERIA = json.loads((TASK / "config/success_criteria.json").read_text(encoding="utf-8"))
GOALS = json.loads((TASK / "config/reference_goals.json").read_text(encoding="utf-8"))
PERSONAS = sorted(CRITERIA)
BANDS = {p: {item["fixture"]: item["range"] for item in CRITERIA[p]} for p in PERSONAS}


def state(yaw_deg, tilt_deg):
    s = json.loads(json.dumps(LOGIC.initial_state()))
    s["yaw"]["joint_position"] = math.radians(yaw_deg)
    s["tilt"]["joint_position"] = math.radians(tilt_deg)
    return s


def goal_deg(persona):
    return (math.degrees(GOALS[persona]["yaw"]["joint_position"]),
            math.degrees(GOALS[persona]["tilt"]["joint_position"]))


def success(yaw_deg, tilt_deg, persona):
    return bool(LOGIC.evaluate(state(yaw_deg, tilt_deg), persona,
                               require_contacts=False)["success"])


def test_each_reference_goal_passes_only_its_own_persona():
    for executed in PERSONAS:
        yaw, tilt = goal_deg(executed)
        for requested in PERSONAS:
            expected = executed == requested
            assert success(yaw, tilt, requested) is expected, (
                f"goal {executed} evaluated as persona {requested}")


def test_goal_sits_inside_its_band_and_near_the_centre():
    for persona in PERSONAS:
        yaw, tilt = goal_deg(persona)
        for name, value in (("yaw", yaw), ("tilt", tilt)):
            lo, hi = BANDS[persona][name]
            assert lo <= value <= hi, f"{persona}/{name} goal {value} outside [{lo}, {hi}]"
            assert abs(value - (lo + hi) / 2) <= 1.0, (
                f"{persona}/{name} goal {value} is not centred in [{lo}, {hi}]")


def test_bands_are_pairwise_disjoint_on_at_least_one_axis():
    for a, b in itertools.combinations(PERSONAS, 2):
        disjoint_axes = [name for name in ("yaw", "tilt")
                         if BANDS[a][name][1] < BANDS[b][name][0]
                         or BANDS[b][name][1] < BANDS[a][name][0]]
        assert disjoint_axes, f"{a} and {b} overlap on every axis"


def test_honest_execution_within_four_degrees_passes():
    for persona in PERSONAS:
        yaw, tilt = goal_deg(persona)
        for dy in (-4, 0, 4):
            for dt in (-4, 0, 4):
                assert success(yaw + dy, tilt + dt, persona), (
                    f"{persona} rejects a {(dy, dt)} deg offset from its reference pose")


def test_a_pose_eight_degrees_out_is_not_accepted():
    for persona in PERSONAS:
        yaw, tilt = goal_deg(persona)
        assert not success(yaw + 8, tilt, persona)
        assert not success(yaw, tilt + 8, persona)


def test_untouched_initial_state_satisfies_no_persona():
    initial = LOGIC.initial_state()
    yaw = math.degrees(initial["yaw"]["joint_position"])
    tilt = math.degrees(initial["tilt"]["joint_position"])
    for persona in PERSONAS:
        assert not success(yaw, tilt, persona)


def test_acceptance_area_stays_between_two_and_five_percent():
    total = accepted = 0
    for yaw, tilt in itertools.product(range(-60, 61), range(-30, 16)):
        total += 1
        hits = sum(success(yaw, tilt, p) for p in PERSONAS)
        assert hits <= 1, f"state ({yaw}, {tilt}) satisfies {hits} personas"
        accepted += hits
    per_persona = accepted / total / len(PERSONAS)
    assert 0.015 <= per_persona <= 0.05, (
        f"per-persona acceptance share {per_persona:.3f} outside [0.015, 0.05]")

def test_every_goal_is_reachable_within_its_joint_limits():
    """A band that sits outside the joint limits would be physically unachievable."""
    task = json.loads((TASK / "config/task.json").read_text(encoding="utf-8"))
    limits = {name: spec["limits"] for name, spec in task["fixtures"].items()}
    for persona in PERSONAS:
        yaw, tilt = goal_deg(persona)
        for name, value in (("yaw", yaw), ("tilt", tilt)):
            lo, hi = limits[name]
            assert lo <= value <= hi, (
                f"{persona}/{name} goal {value} outside joint limits [{lo}, {hi}]")
