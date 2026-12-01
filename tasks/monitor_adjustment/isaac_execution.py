"""Run the G1 on Task 100 in Isaac Sim and measure what the robot actually achieved.

Everything here is measured from the simulator: the base walks to a stance, the arm
reaches the monitor, the fixture is operated through the contact handle, and the joint
angles are read back and scored against the persona's reference goal.

This is an execution check, not a policy benchmark: no model chooses the actions.

  OMNI_KIT_ACCEPT_EULA=YES ISAACSIM_PYTHON=<isaac python> \
    bash scripts/isaac_python.sh tasks/monitor_adjustment/isaac_execution.py --output <json>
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

# Where the robot stands to reach the monitor: in front of the desk, facing +Y.
STANCE = {"x": 0.0, "y": -0.62, "yaw": 0.0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--persona", default="A", choices=("A", "B", "C"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    from isaacsim import SimulationApp

    # The config is inlined: importing any persona_robot_bench/omni module before the app
    # exists is refused by Carbonite, and the repo root is not on sys.path by default.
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

    before = _joints(env)
    steps = []

    def record(label):
        now = _joints(env)
        steps.append({"step": label, "elapsed_s": round(env.elapsed, 2),
                      "yaw_deg": round(math.degrees(now["yaw"]), 3),
                      "tilt_deg": round(math.degrees(now["tilt"]), 3),
                      "base": {k: round(float(env.base[k]), 3) for k in ("x", "y", "yaw")}})
        print(json.dumps(steps[-1]), flush=True)

    record("reset")
    skills.ready(env, "right")
    record("ready")
    skills.move_base(env, STANCE["x"], STANCE["y"], STANCE["yaw"])
    record("at_stance")
    for name in ("yaw", "tilt"):
        target = float(goals[name]["joint_position"])
        skills.operate(env, name, target)
        if hasattr(env.task.native, "hold_fixture_here"):
            env.task.native.hold_fixture_here(name)
        record("operated_" + name)

    final = _joints(env)
    success = bool(task.native.evaluate(_state(env), persona, require_contacts=False)["success"])
    report = {
        "scope": "G1 executes Task 100 in Isaac Sim: base stance, ready, contact-handle fixture operate",
        "persona": persona, "seed": seed, "stance": STANCE,
        "start_deg": {n: round(math.degrees(before[n]), 3) for n in ("yaw", "tilt")},
        "target_deg": {n: round(math.degrees(float(goals[n]["joint_position"])), 3) for n in ("yaw", "tilt")},
        "final_deg": {n: round(math.degrees(final[n]), 3) for n in ("yaw", "tilt")},
        "error_deg": {n: round(math.degrees(abs(final[n] - float(goals[n]["joint_position"]))), 3)
                      for n in ("yaw", "tilt")},
        "steps": steps,
        "task_success": success,
    }
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("target_deg", "final_deg", "error_deg", "task_success")}, indent=2),
          flush=True)
    return 0 if success else 1


def _state(env):
    """Measured fixture angles straight from the simulator backend."""
    return {name: {"joint_position": float(env.backend.fixture_value(name))}
            for name in env.task.fixture_names}


def _joints(env):
    state = _state(env)
    return {name: state[name]["joint_position"] for name in ("yaw", "tilt")}


if __name__ == "__main__":
    raise SystemExit(main())
