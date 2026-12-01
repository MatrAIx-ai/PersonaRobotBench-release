"""Diagnostic: why does Task 100's monitor yaw joint leave its authored pose in a run?

The values here come from three independent readers so they can be compared:

  dof      the fixture articulation's own joint positions (theta in radians)
  link     the YawLink world pose, the same reader the task scores with
  attr     the USD ``state:angular:physics:position`` PhysX writes back (degrees)

Run headless with the repository's Isaac Sim Python:

  OMNI_KIT_ACCEPT_EULA=YES ISAACSIM_PYTHON=<isaac python> \
    bash scripts/isaac_python.sh tasks/monitor_adjustment/isaac_yaw_diagnose.py --output <json>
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--persona", default="A", choices=("A", "B", "C"))
    args = parser.parse_args(argv)

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 640, "height": 400,
                         "limit_cpu_threads": 4, "disable_viewport_updates": True})
    code = 1
    try:
        code = _run(app, args.output, args.persona)
    except BaseException:
        import traceback

        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
    finally:
        app.close()
    return code


def _run(app, output, persona):
    import carb
    import omni.usd
    from pxr import UsdPhysics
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
    scene, backend, _ = open_task(app, task, render, cameras=None)
    env = PersonaEnv(task, backend, track="skill", cameras=None)
    env.reset(persona, 0)
    stage = omni.usd.get_context().get_stage()
    adapter = backend.adapter

    report = {"structure": [], "snapshots": []}
    for path, articulation in adapter.fixture_articulations.items():
        report["structure"].append({
            "prim_path": path,
            "dof_names": list(articulation.dof_names),
            "link_paths": [[str(p) for p in row] for row in getattr(articulation, "link_paths", [])],
        })
    drives = {}
    for name in ("yaw", "tilt"):
        joint = stage.GetPrimAtPath(task.config["fixtures"][name]["joint_path"])
        d = UsdPhysics.DriveAPI(joint, "angular")
        drives[name] = {
            "stiffness": d.GetStiffnessAttr().Get(),
            "damping": d.GetDampingAttr().Get(),
            "target_deg": d.GetTargetPositionAttr().Get(),
            "max_force": d.GetMaxForceAttr().Get(),
        }
    report["drives"] = drives

    def snapshot(label):
        row = {"step": label, "elapsed_s": round(env.elapsed, 3), "fixtures": {}}
        for name in ("yaw", "tilt"):
            config = task.config["fixtures"][name]
            joint = stage.GetPrimAtPath(config["joint_path"])
            attr = joint.GetAttribute("state:angular:physics:position")
            link = adapter.fixture_links[name]
            p, q = link.get_world_poses()
            p = p.numpy() if hasattr(p, "numpy") else p
            q = q.numpy() if hasattr(q, "numpy") else q
            row["fixtures"][name] = {
                "scored_deg": round(math.degrees(float(backend.fixture_value(name))), 3),
                "attr_deg": None if attr.Get() is None else round(float(attr.Get()), 3),
                "link_pos": [round(float(v), 4) for v in p[0]],
                "link_quat": [round(float(v), 4) for v in q[0]],
            }
        for path, articulation in adapter.fixture_articulations.items():
            names = list(articulation.dof_names)
            values = articulation.get_dof_positions()
            values = values.numpy() if hasattr(values, "numpy") else values
            row.setdefault("dof_rad", {})[path] = {
                n: round(math.degrees(float(values[0][i])), 3) for i, n in enumerate(names)}
        report["snapshots"].append(row)
        print(json.dumps(row), flush=True)

    snapshot("reset")
    for _ in range(120):
        backend.step()
    snapshot("idle_1s")

    # Does writing the DOF each step hold it? Same call the assist uses.
    for target, label in ((-40.0, "written_minus40"), (-15.0, "written_minus15")):
        for _ in range(120):
            try:
                backend.set_fixture("yaw", math.radians(target))
            except Exception as exc:  # noqa: BLE001 - the diagnostic records refusals
                report.setdefault("write_errors", []).append(repr(exc))
            backend.step()
        snapshot(label)
    # The hold must keep the joint where it was left, with nothing writing to it.
    for _ in range(120):
        backend.step()
    snapshot("held_after_writes")

    skills.ready(env, "right")
    snapshot("ready")
    skills.move_base(env, 0.0, -0.62, 0.0)
    snapshot("at_stance")

    output.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
