"""Rest-state probe: does a task's initial scene stay where it was authored?

Loads one registered task in Isaac Sim, resets it, and steps physics with the robot idle.
Every object's displacement and every fixture's drift over that time is measured from the
backend's own readers (the ones the task is scored with). A scene whose plant starts in the
air, whose letter starts inside a shelf or whose mirror slides down its post shows up as a
number here instead of as an opinion.

  OMNI_KIT_ACCEPT_EULA=YES ISAACSIM_PYTHON=<isaac python> \
    bash scripts/isaac_python.sh scripts/isaac_rest_probe.py --task plants --output <json>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--goal", action="store_true",
                        help="Put the scene in each persona's reference goal first: does the goal hold?")
    args = parser.parse_args(argv)

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 640, "height": 400,
                         "limit_cpu_threads": 4, "disable_viewport_updates": True})
    report = {"task": args.task, "ok": False}
    try:
        report.update(_run(app, args.task, args.seconds, args.goal))
        report["ok"] = True
    except BaseException as error:  # noqa: BLE001 - the probe records why a task did not load
        import traceback

        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()[-2000:]
    finally:
        args.output.write_text(json.dumps(report, indent=1) + "\n")
        app.close()
    return 0 if report["ok"] else 1


def _run(app, name, seconds, goal=False):
    import carb
    from persona_robot_bench import load_task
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

    task = load_task(name)
    _, backend, _ = open_task(app, task, render, cameras=None)
    env = PersonaEnv(task, backend, track="skill", cameras=None)
    if goal:
        return {"personas": {persona: _measure(task, env, backend, persona, seconds, True)
                             for persona in sorted(task.personas)}}
    return _measure(task, env, backend, sorted(task.personas)[0], seconds, False)


def _measure(task, env, backend, persona, seconds, goal):
    env.reset(persona, 0)
    if goal:
        # Poses and joint values go in as objects; other entries of the reference state
        # (a table height, a visited list, a flag) are scene-level keys.
        reference = task.reference_state(persona)
        state = {key: value for key, value in reference.items() if not isinstance(value, dict)}
        state["objects"] = {key: value for key, value in reference.items() if isinstance(value, dict)}
        backend.pose(state)

    def snapshot():
        # Fixture entries without a world pose are covered by the fixture reader below.
        objects = {key: [float(v) for v in state["position"]] + [float(v) for v in state.get("orientation_wxyz", ())]
                   for key, state in backend.object_state().items()
                   if isinstance(state, dict) and "position" in state}
        fixtures = {}
        for key in task.config.get("fixtures", {}):
            fixtures[key] = float(backend.fixture_value(key))
        return objects, fixtures

    start_objects, start_fixtures = snapshot()
    before = env.elapsed
    steps = 0
    while env.elapsed - before < seconds and steps < 2000:
        backend.step()
        steps += 1
        if env.elapsed == before:  # the env clock is not driven by backend.step here
            if steps >= round(seconds * 120):
                break
    end_objects, end_fixtures = snapshot()

    objects = {}
    for key, start in start_objects.items():
        end = end_objects[key]
        delta = [end[i] - start[i] for i in range(3)]
        objects[key] = {"start": [round(v, 4) for v in start[:3]],
                        "moved_m": round(math.sqrt(sum(v * v for v in delta)), 4),
                        "dz_m": round(delta[2], 4),
                        "delta_m": [round(v, 4) for v in delta],
                        "end_orientation_wxyz": [round(v, 5) for v in end[3:]]}
    fixtures = {}
    for key, start in start_fixtures.items():
        config = task.config["fixtures"][key]
        fixtures[key] = {"type": config.get("type"), "start": round(start, 4),
                         "drift": round(end_fixtures[key] - start, 4)}
    return {"persona": persona, "steps": steps, "objects": objects, "fixtures": fixtures,
            "runtime_checks": {k: bool(v) for k, v in backend.runtime_checks().items()}}


if __name__ == "__main__":
    raise SystemExit(main())
