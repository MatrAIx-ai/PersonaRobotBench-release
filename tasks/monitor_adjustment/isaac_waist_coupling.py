"""Measure what the G1's feet and legs do while the torso and arm work, in Isaac Sim.

Task 100's operate path now pushes the fixture under a minimum-jerk profile. The open
question is whether that motion, which loads the torso, disturbs the stance on the real
(PhysX) robot: this run samples the feet's world poses, the pelvis against its command
and every leg joint against its target, per physics step, across the real execution
sequence — and under a knee-bend control that must move the feet for the metric to be
worth anything.

  OMNI_KIT_ACCEPT_EULA=YES bash scripts/isaac_python.sh \
    tasks/monitor_adjustment/isaac_waist_coupling.py --output <json>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(HERE)]

STANCE = {"x": 0.0, "y": -0.62, "yaw": 0.0}
PROFILE = "minimum_jerk"
WAIST = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--persona", default="A", choices=("A", "B", "C"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 1280, "height": 800,
                         "limit_cpu_threads": 4, "disable_viewport_updates": True})
    code = 1
    try:
        code = _run(app, args.output, args.persona, args.seed)
    except BaseException:
        import traceback

        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
    finally:
        app.close()
    return code


def _run(app, output, persona, seed):
    import carb
    from persona_robot_bench import load_task
    from persona_robot_bench.control import skills
    from persona_robot_bench.env import PersonaEnv
    from persona_robot_bench.sim.rollout import open_task

    import coupling_metrics

    settings = carb.settings.get_settings()

    def render():
        previous = settings.get_as_bool("/app/player/playSimulations")
        try:
            settings.set_bool("/app/player/playSimulations", False)
            app.update()
        finally:
            settings.set_bool("/app/player/playSimulations", previous)

    task = load_task("monitor_adjustment")
    goals = json.loads((HERE / "config" / "reference_goals.json").read_text())[persona]
    scene, backend, _ = open_task(app, task, render, cameras=None)
    env = PersonaEnv(task, backend, track="skill", cameras=None)
    env.reset(persona, seed)

    state = {"phase": "reset"}
    samples = []
    original_step = backend.step

    def sample():
        q = backend.joint_positions()
        pelvis = backend.base_pose()
        samples.append({
            "t": float(env.elapsed), "phase": state["phase"],
            "feet": {side: [float(v) for v in backend.link_pose(f"{side}_ankle_roll_link")[:3, 3]]
                     for side in ("left", "right")},
            "base": [float(pelvis[0, 3]), float(pelvis[1, 3])],
            "command": [float(env.base["x"]), float(env.base["y"])],
            "legs": {j: float(q.get(j, float("nan"))) for j in coupling_metrics.LEG_JOINTS},
            "leg_targets": {j: float(env.targets.get(j, float("nan"))) for j in coupling_metrics.LEG_JOINTS},
            "waist": {j: float(q.get(j, float("nan"))) for j in coupling_metrics.WAIST_JOINTS},
        })

    def step():
        original_step()
        sample()

    backend.step = step
    # `operate` plans and walks to its own station, so a phase started around the skill
    # would measure the walk. The push itself begins at the first fixture write.
    original_set_fixture = backend.set_fixture

    def set_fixture(name, value, *args, **kwargs):
        if state["phase"] != f"push_{name}":
            state["phase"] = f"push_{name}"
        return original_set_fixture(name, value, *args, **kwargs)

    backend.set_fixture = set_fixture

    def settle(ticks):
        for _ in range(ticks):
            env._apply()

    hold = getattr(task.native, "hold_fixture_here", None)
    fixture = {}

    settle(6)
    state["phase"] = "ready"
    skills.ready(env, "right")
    settle(6)
    state["phase"] = "stance"
    skills.move_base(env, STANCE["x"], STANCE["y"], STANCE["yaw"])
    settle(10)
    state["phase"] = "stance_hold"
    settle(30)

    for name in ("yaw", "tilt"):
        target = float(goals[name]["joint_position"])
        try:
            before = float(backend.fixture_value(name))
            state["phase"] = f"approach_{name}"
            skills.operate(env, name, target, profile=PROFILE)
            if hold:
                hold(name)
            settle(6)
            final = float(backend.fixture_value(name))
            fixture[name] = {"start": before, "target": target, "final": final,
                             "error": abs(final - target)}
        except BaseException as exc:  # one fixture failing must not lose the rest of the run
            fixture[name] = {"error": None, "failure": f"{type(exc).__name__}: {exc}"}
            print(json.dumps({"phase": state["phase"], "failure": str(exc)}), flush=True)

    success = bool(task.native.evaluate(_state(env), persona, require_contacts=False)["success"])

    # Control: the waist swings first, on a stance that has not been disturbed, so its leg
    # reading is the waist's own. Then the knee bend, which must move the feet or the foot
    # metric cannot certify anything.
    state["phase"] = "control_waist"
    env._apply(joints={"waist_yaw_joint": 0.6})
    settle(25)
    state["phase"] = "control_waist_return"
    env._apply(joints={"waist_yaw_joint": 0.0})
    settle(20)

    state["phase"] = "control_knee"
    for side in ("left", "right"):
        knee = f"{side}_knee_joint"
        env._apply(joints={knee: float(env.targets.get(knee, 0.0)) + 0.30})
    settle(20)
    state["phase"] = "control_knee_return"
    for side in ("left", "right"):
        knee = f"{side}_knee_joint"
        env._apply(joints={knee: float(env.targets.get(knee, 0.0)) - 0.30})
    settle(20)

    grouped = coupling_metrics.by_phase(samples)
    summary = {phase: coupling_metrics.summarize(window) for phase, window in grouped.items()}
    pushes = {phase: value for phase, value in summary.items() if phase.startswith("push_")}
    worst_foot = max((foot["horizontal_m"] for value in pushes.values() for foot in value["feet"].values()),
                     default=0.0)
    worst_leg = max((value["leg_tracking_error_rad"] for value in pushes.values()), default=0.0)

    def worst(phase, key):
        value = summary.get(phase) or {}
        return max((foot[key] for foot in value.get("feet", {}).values()), default=0.0)

    def waist(phase, joint):
        return summary.get(phase, {}).get("waist_travel_rad", {}).get(joint, 0.0)

    control_travel = waist("control_waist", "waist_yaw_joint")
    verdicts = {
        "coupling_clear_during_push": bool(worst_foot < 0.010 and worst_leg < 0.05),
        "knee_control_moves_the_feet": bool(worst("control_knee", "horizontal_m") >= 0.010
                                            or worst("control_knee", "vertical_m") >= 0.010),
        "waist_control_moves_the_waist": bool(math.degrees(control_travel) >= 10.0),
        "waist_participates_in_push": bool(math.degrees(waist("push_yaw", "waist_yaw_joint")) >= 1.0
                                           or math.degrees(waist("push_tilt", "waist_yaw_joint")) >= 1.0),
    }
    report = {
        "scope": "G1 stance measured in Isaac Sim during Task 100's contact pushes under the "
                 "minimum-jerk profile, plus knee and waist controls",
        "persona": persona, "seed": seed, "stance": STANCE, "profile": PROFILE,
        "fixture": fixture, "task_success_before_controls": success,
        "verdicts": verdicts, "summary": summary,
        "worst_push": {"foot_drift_m": worst_foot, "leg_tracking_error_rad": worst_leg,
                       "waist_yaw_travel_deg": {phase: math.degrees(waist(phase, "waist_yaw_joint"))
                                                for phase in pushes}},
    }
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"verdicts": verdicts, "worst_push": report["worst_push"],
                      "control_knee_feet": [worst("control_knee", "horizontal_m"),
                                            worst("control_knee", "vertical_m")],
                      "control_waist_deg": math.degrees(control_travel),
                      "task_success": success}, indent=2), flush=True)
    return 0 if verdicts["coupling_clear_during_push"] and verdicts["knee_control_moves_the_feet"] else 1


def _state(env):
    return {name: {"joint_position": float(env.backend.fixture_value(name))}
            for name in env.task.fixture_names}


if __name__ == "__main__":
    raise SystemExit(main())
