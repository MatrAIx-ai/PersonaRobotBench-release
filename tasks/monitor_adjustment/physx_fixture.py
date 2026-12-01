"""Task 100 in PhysX: the same four push cases as `cpu_fixture.py`, in the real engine.

`cpu_fixture.py` measures the authored passive joints in MuJoCo; this file measures the
same numbers in the simulator the benchmark actually runs on. The cases are identical so
the two receipts can be read side by side:

  hold      no force, 2.0 s              -> gravity and friction alone must hold the panel
  gentle    6 N into the screen, 1.0 s   -> below the authored joint friction: holds
  firm     30 N into the screen, 1.0 s   -> above it: yields
  settle   12 N for 1.0 s, then 2.0 s idle -> stays where it was left

The `gentle`/`firm` pair is the check's power: a welded joint fails `firm`, a free joint
fails `gentle`.

Run headless with the repository's Isaac Sim Python:

  OMNI_KIT_ACCEPT_EULA=YES ISAACSIM_PYTHON=<isaac python> \
    bash scripts/isaac_python.sh tasks/monitor_adjustment/physx_fixture.py --output <json>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CONFIG = HERE / "config" / "task.json"
SCENE = HERE / "scenes" / "monitor_adjustment.usda"
PANEL_CORNER = (-0.32, -0.0225, 0.19)  # TiltLink frame, far corner of the screen face
SCREEN_NORMAL = np.array([0.4162, 0.8925, 0.1736])


def _panel_point(stage):
    from pxr import Gf, Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    tilt = stage.GetPrimAtPath("/World/Fixtures/Monitor/TiltLink")
    matrix = cache.GetLocalToWorldTransform(tilt)
    return np.array(matrix.Transform(Gf.Vec3d(*PANEL_CORNER)))


def _joint_positions(stage, names):
    """Joint angles from the USD state attributes PhysX writes back each step.

    Only meaningful when the articulation is anchored: with a floating root the whole
    tree falls while these angles stay at their authored values (measured 2026-11-26,
    0.29 m in 1 s), so every case also checks the links' world poses.
    """
    values = {}
    for name in names:
        prim = stage.GetPrimAtPath(f"/World/Fixtures/Monitor/Joints/{name}")
        attribute = prim.GetAttribute("state:angular:physics:position")
        value = attribute.Get()
        if value is None:
            raise RuntimeError(f"joint {name} has no measured position")
        # PhysX stores revolute joint state in degrees (the authored pose is -25 for yaw,
        # the scoring layer's joint_position is radians); return radians.
        values[name] = math.radians(float(value))
    return values


def _link_positions(stage):
    """World positions of both moving links: the reader that sees a floating tree fall."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    positions = {}
    for name, link in (("yaw", "YawLink"), ("tilt", "TiltLink")):
        matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f"/World/Fixtures/Monitor/{link}"))
        positions[name] = np.array(matrix.ExtractTranslation())
    return positions


CASES = (
    {"name": "hold", "seconds": 2.0, "newtons": 0.0},
    {"name": "gentle", "seconds": 1.0, "newtons": 6.0},
    {"name": "firm", "seconds": 1.0, "newtons": 30.0},
    {"name": "settle", "seconds": 3.0, "newtons": 12.0, "push_seconds": 1.0},
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-tilt", type=float, metavar="SECONDS",
                        help="Diagnostic: no force, print both joint angles once per second")
    parser.add_argument("--yaw-torque", type=float,
                        help="Diagnostic: constant world-Z torque (N*m) on YawLink; skips the cases")
    parser.add_argument("--friction", type=float,
                        help="Override both joints' physxJoint:jointFriction (session layer only)")
    args = parser.parse_args(argv)

    from isaacsim import SimulationApp

    # fastShutdown swallows in-flight exceptions and exits 0 with no report, so it is off
    # and the traceback is printed before the app closes (repository pitfall).
    app = SimulationApp({"headless": True, "width": 640, "height": 400,
                         "fast_shutdown": False})
    code = 1
    try:
        code = _run(app, args.output, args.friction, args.yaw_torque, args.trace_tilt)
    except BaseException:
        import traceback

        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
    finally:
        app.close()
    return code


def _run(app, output, friction_override=None, yaw_torque=None, trace_tilt=None):
    import omni.usd
    from isaacsim.core.prims import Articulation, RigidPrim

    config = json.loads(CONFIG.read_text())
    dt = float(config["physics_dt"])
    friction = {name: float(config["fixtures"][name]["friction"]) for name in ("yaw", "tilt")}
    mass = {name: float(config["fixtures"][name]["mass"]) for name in ("yaw", "tilt")}

    context = omni.usd.get_context()
    if not context.open_stage(str(SCENE)):
        raise RuntimeError(f"cannot open {SCENE}")
    stage = context.get_stage()
    if friction_override is not None:
        # Session-layer override: characterises how PhysX reads the authored number
        # without touching the shipped scene.
        stage.SetEditTarget(stage.GetSessionLayer())
        from pxr import Sdf

        for name in ("yaw", "tilt"):
            prim = stage.GetPrimAtPath(f"/World/Fixtures/Monitor/Joints/{name}")
            prim.CreateAttribute("physxJoint:jointFriction",
                                 Sdf.ValueTypeNames.Float).Set(float(friction_override))
            friction[name] = float(friction_override)
    for _ in range(20):
        app.update()

    # Physics must exist before any tensor view: the articulation view is None otherwise
    # (deprecated isaacsim.core.prims path; same order the task runner uses).
    from isaacsim.core.simulation_manager import SimulationManager
    import omni.timeline

    if hasattr(SimulationManager, "setup_simulation"):
        SimulationManager.setup_simulation(dt=dt, device="cpu")
    else:
        SimulationManager.set_physics_sim_device("cpu")
        SimulationManager.set_physics_dt(dt)
        SimulationManager.initialize_physics()
    omni.timeline.get_timeline_interface().play()
    app.update()
    for _ in range(5):
        SimulationManager.step()

    articulation = Articulation("/World/Fixtures/Monitor")
    articulation.initialize()
    tilt_link = RigidPrim("/World/Fixtures/Monitor/TiltLink")
    tilt_link.initialize()

    names = ("yaw", "tilt")
    if trace_tilt:
        rows = []
        for second in range(int(trace_tilt)):
            for _ in range(120):
                SimulationManager.step()
            now = _joint_positions(stage, names)
            rows.append({"t_s": second + 1,
                         **{n: round(math.degrees(now[n]), 3) for n in names}})
        report = {"scope": "diagnostic: gravity-only trace", "rows": rows}
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        return 0
    if yaw_torque:
        # Does the yaw hinge respond to a pure world-Z torque at all? A fixed articulation
        # root link ignores its world joint, which this separates from a friction effect.
        yaw_link = RigidPrim("/World/Fixtures/Monitor/YawLink")
        yaw_link.initialize()
        start = _joint_positions(stage, names)
        for _ in range(120):
            yaw_link.apply_forces_and_torques_at_pos(
                forces=np.zeros((1, 3)),
                torques=np.array([[0.0, 0.0, float(yaw_torque)]]),
                is_global=True)
            SimulationManager.step()
        end = _joint_positions(stage, names)
        report = {"scope": "diagnostic: constant yaw torque", "torque_nm": yaw_torque,
                  "seconds": 1.0,
                  "start_deg": {n: round(math.degrees(start[n]), 4) for n in names},
                  "end_deg": {n: round(math.degrees(end[n]), 4) for n in names}}
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        return 0
    authored = {name: math.radians(config["fixtures"][name]["initial"]) for name in names}
    measured = _joint_positions(stage, names)
    for name in names:
        if abs(measured[name] - authored[name]) > math.radians(2.0):
            raise RuntimeError(
                f"{name} starts at {math.degrees(measured[name]):.2f} deg, "
                f"authored {math.degrees(authored[name]):.2f} deg: the joints are not "
                f"initialised to the authored pose")

    point = _panel_point(stage)
    direction = -SCREEN_NORMAL / np.linalg.norm(SCREEN_NORMAL)

    results = {}
    for case in CASES:
        # Restart from the authored pose for every case.
        start = _joint_positions(stage, names)
        start_links = _link_positions(stage)
        push_steps = int(case.get("push_seconds", case["seconds"]) / dt)
        total_steps = int(case["seconds"] / dt)
        force_vector = direction * case["newtons"]
        peak = {"yaw": 0.0, "tilt": 0.0}
        release = None
        halfway = None
        for step in range(total_steps):
            # PhysX adds the forces a view applies on top of whatever it already holds, so
            # every step clears first and then applies exactly one push (otherwise the
            # force accumulates and the run measures an ever-growing torque).
            tilt_link.apply_forces_and_torques_at_pos(
                forces=np.zeros((1, 3)), torques=np.zeros((1, 3)),
                positions=point.reshape(1, 3), is_global=True)
            if step < push_steps and case["newtons"]:
                tilt_link.apply_forces_and_torques_at_pos(
                    forces=force_vector.reshape(1, 3),
                    torques=None,
                    positions=point.reshape(1, 3),
                    is_global=True,
                )
            elif release is None:
                release = _joint_positions(stage, names)
            SimulationManager.step()
            now = _joint_positions(stage, names)
            if step == total_steps // 2:
                halfway = dict(now)
            for name in names:
                peak[name] = max(peak[name], abs(now[name] - start[name]))
        end = _joint_positions(stage, names)
        end_links = _link_positions(stage)

        entry = {
            "force_n": case["newtons"],
            "seconds": case["seconds"],
            "start_deg": {n: round(math.degrees(start[n]), 4) for n in names},
            "end_deg": {n: round(math.degrees(end[n]), 4) for n in names},
            "delta_deg": {n: round(math.degrees(abs(end[n] - start[n])), 4) for n in names},
            "peak_deg": {n: round(math.degrees(peak[n]), 4) for n in names},
            # The joint angles stay at their authored values even when the whole tree falls,
            # so the links' world drift is what proves the anchor holds.
            "anchor_drift_m": {n: round(float(np.linalg.norm(end_links[n] - start_links[n])), 5)
                               for n in names},
        }
        if halfway is not None:
            # Motion over the second half of the window: a panel at rest reads ~0 here even
            # when the first half contains an initial settle from the authored pose.
            entry["second_half_drift_deg"] = {
                n: round(math.degrees(abs(end[n] - halfway[n])), 4) for n in names}
        if release is not None:
            entry["drift_after_release_deg"] = {
                n: round(math.degrees(abs(end[n] - release[n])), 4) for n in names}
        results[case["name"]] = entry

    gentle, firm, settle = results["gentle"], results["firm"], results["settle"]
    verdicts = {
        # Without an anchored tree every angle below reads as steady while the monitor falls.
        "anchor_holds_the_tree": all(
            max(entry["anchor_drift_m"].values()) < 0.01 for entry in results.values()),
        # Stability, not "no motion": the panel may settle a little from the authored pose,
        # but it must be at rest by the second half and must not creep.
        "gravity_settles_and_rests": all(
            results["hold"]["second_half_drift_deg"][n] < 0.2 for n in names),
        "gentle_push_holds": (gentle["peak_deg"]["yaw"] < 2.0
                              and gentle["peak_deg"]["tilt"] < 2.0
                              and gentle["second_half_drift_deg"]["tilt"] < 1.0),
        "panel_stays_where_left": (settle["drift_after_release_deg"]["yaw"] < 1.5
                                   and settle["drift_after_release_deg"]["tilt"] < 1.5),
    }
    report = {
        "scope": ("Isaac Sim 6 / PhysX dynamics of the authored Task 100 passive joints; "
                  "no robot policy, no task success"),
        "engine": {"simulator": "Isaac Sim", "physics": "PhysX"},
        "model": {"mass_kg": mass, "joint_friction_nm": friction, "physics_dt_s": dt},
        "cases": results,
        "verdicts": verdicts,
        "all_passed": all(verdicts.values()),
    }
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
