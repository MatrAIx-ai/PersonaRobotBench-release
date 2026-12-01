"""Task 100 CPU contact fixture: MuJoCo dynamics of the monitor's passive yaw/tilt joints.

Scope: the authored fixture numbers from `config/task.json` (masses 1.5 kg / 3.0 kg, joint
friction 5.0 / 3.0, damping 1.2 / 1.0, limits -60..60 / -30..15 deg) resolved by MuJoCo 3.x.
This is a CPU check of whether those numbers hold the monitor where the robot leaves it.
It is NOT Isaac Sim / PhysX, NOT the G1, and NOT a task success run: MuJoCo's hinge
`frictionloss` is a constant resistive joint torque, a close but not identical analogue of
PhysX's `physxJoint:jointFriction`.

Cases, each a real measurement:
  hold      no external force, 2.0 s        -> gravity alone must not move the panel
  gentle    6 N against the screen, 1.5 s   -> below the friction torque, panel holds
  firm     30 N against the screen, 1.5 s   -> above it, the joint must yield
  settle    push released, 1.0 s            -> it must stay where it was left, not spring back

The `gentle` and `firm` cases are a positive/negative pair: the same measurement machinery
that shows "holds" at low torque must show "yields" at high torque, or it has no power.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config" / "task.json"

# Panel corners in the authored TiltLink frame; the push point is the front-left one,
# which is the far corner from both axes and so produces the largest moment.
PANEL_CORNER = (-0.32, -0.0225, 0.19)
SCREEN_NORMAL = np.array([0.4162, 0.8925, 0.1736])  # local +Y in world at the authored pose


def _fixture(cfg, name):
    return cfg["fixtures"][name]


def _geometry_xml(spec, body_label, masses):
    lines = []
    for (geom, mass) in zip(spec["geometry"], masses):
        kind = geom.get("kind", "cube")
        pos = " ".join(format(v, ".9g") for v in geom["position"])
        if kind == "cube":
            size = " ".join(format(v / 2.0, ".9g") for v in geom["size"])
            lines.append(f'      <geom name="{body_label}_{len(lines)}" type="box" size="{size}" '
                         f'pos="{pos}" mass="{mass:.6g}" contype="0" conaffinity="3" rgba=".5 .5 .5 1"/>')
        elif kind == "cylinder":
            radius, height = geom["radius"], geom["height"]
            axis = geom.get("axis", "Z").lower()
            quat = {"x": "0.7071068 0 0.7071068 0", "y": "0.7071068 0 0 0.7071068",
                    "z": "1 0 0 0"}[axis]
            lines.append(f'      <geom name="{body_label}_{len(lines)}" type="cylinder" '
                         f'size="{radius:.9g} {height / 2.0:.9g}" pos="{pos}" quat="{quat}" '
                         f'mass="{mass:.6g}" contype="0" conaffinity="3" rgba=".5 .5 .5 1"/>')
    return "\n".join(lines)


def _masses(spec, total):
    """Split a body's mass across its colliders by volume, as a rigid body would."""
    volumes = []
    for geom in spec["geometry"]:
        if geom.get("kind", "cube") == "cube":
            sx, sy, sz = geom["size"]
            volumes.append(sx * sy * sz)
        else:
            volumes.append(math.pi * geom["radius"] ** 2 * geom["height"])
    scale = total / sum(volumes)
    return [v * scale for v in volumes]


def build(cfg):
    yaw, tilt = _fixture(cfg, "yaw"), _fixture(cfg, "tilt")
    tilt_initial = math.radians(tilt["initial"])
    half = tilt_initial / 2.0
    # The authored TiltLink pose is the yaw link's orientation composed with a rotation
    # about X; as a MuJoCo child body that is a fixed offset in the parent frame, so the
    # hinge's zero position carries the initial tilt and qpos starts at the authored values.
    child_quat = f"{math.cos(half):.9g} {math.sin(half):.9g} 0 0"
    parent_offset = " ".join(format(v, ".9g") for v in tilt["parent_offset"])
    return f"""<mujoco model="task100_monitor">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="Euler" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="desk" type="plane" size="2 2 0.1" pos="0 0 0.755" rgba=".6 .5 .4 1"/>
    <body name="yaw" pos="{' '.join(format(v, '.9g') for v in yaw['link_initial_position'])}">
      <joint name="yaw" type="hinge" axis="0 0 1" pos="0 0 0"
             range="{yaw['limits'][0] * math.pi / 180:.9g} {yaw['limits'][1] * math.pi / 180:.9g}"
             frictionloss="{yaw['friction']:.9g}" damping="{yaw['damping']:.9g}"/>
{_geometry_xml(yaw, 'yaw', _masses(yaw, yaw['mass']))}
      <body name="tilt" pos="{parent_offset}" quat="{child_quat}">
        <joint name="tilt" type="hinge" axis="1 0 0" pos="0 0 0"
               range="{tilt['limits'][0] * math.pi / 180:.9g} {tilt['limits'][1] * math.pi / 180:.9g}"
               frictionloss="{tilt['friction']:.9g}" damping="{tilt['damping']:.9g}"/>
{_geometry_xml(tilt, 'tilt', _masses(tilt, tilt['mass']))}
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _initial_qpos(cfg):
    return np.array([math.radians(_fixture(cfg, "yaw")["initial"]),
                     math.radians(_fixture(cfg, "tilt")["initial"])])


def _panel_point(model, data):
    """World position of the push point on the panel front face."""
    import mujoco

    body = model.body("tilt").id
    local = np.array([PANEL_CORNER[0], PANEL_CORNER[1] - 0.0207, PANEL_CORNER[2]])
    return data.xpos[body] + data.xmat[body].reshape(3, 3) @ local


def _axis_torque(model, data, point, force):
    """Torque each hinge sees from `force` applied at `point` (N*m, about its world axis)."""
    import mujoco

    out = {}
    for name in ("yaw", "tilt"):
        joint = model.joint(name)
        axis = data.xmat[joint.bodyid[0]].reshape(3, 3) @ model.jnt_axis[joint.id]
        lever = point - data.xanchor[joint.id]
        out[name] = float(np.dot(np.cross(lever, force), axis))
    return out


def _run_case(model, case, cfg):
    """Integrate one case and report the torque the push actually applied.

    The torque is recorded at the start of the push and at its maximum, because the lever
    arm shortens as the joints move: quoting only the final value understates what the
    push asked for and makes a yielding joint look sub-threshold.
    """
    import mujoco

    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[:] = _initial_qpos(cfg)
    mujoco.mj_forward(model, data)

    start = data.qpos.copy()
    force = np.asarray(case.get("force", np.zeros(3)), float)
    peak = {"yaw": 0.0, "tilt": 0.0}
    torque = {"initial": {"yaw": 0.0, "tilt": 0.0},
              "max": {"yaw": 0.0, "tilt": 0.0},
              "final": {"yaw": 0.0, "tilt": 0.0}}
    steps = int(case["seconds"] / model.opt.timestep)
    push_steps = int(case.get("push_seconds", 0.0) / model.opt.timestep)
    release_qpos = None

    for step in range(steps):
        data.qfrc_applied[:] = 0.0
        if step < push_steps:
            point = _panel_point(model, data)
            moment = _axis_torque(model, data, point, force)
            for name, value in moment.items():
                if step == 0:
                    torque["initial"][name] = value
                if abs(value) > abs(torque["max"][name]):
                    torque["max"][name] = value
                torque["final"][name] = value
            generalized = np.zeros(model.nv)
            mujoco.mj_applyFT(model, data, force, np.zeros(3), point,
                              model.body("tilt").id, generalized)
            data.qfrc_applied[:] += generalized
        elif release_qpos is None:
            release_qpos = data.qpos.copy()
        mujoco.mj_step(model, data)
        for index, name in enumerate(("yaw", "tilt")):
            peak[name] = max(peak[name], abs(data.qpos[index] - start[index]))

    final = data.qpos.copy()
    result = {
        "seconds": case["seconds"],
        "force_n": round(float(np.linalg.norm(force)), 3),
        "torque_nm": {k: {n: round(v, 3) for n, v in moment_.items()} for k, moment_ in torque.items()},
        "delta_deg": {name: round(math.degrees(abs(final[i] - start[i])), 3)
                      for i, name in enumerate(("yaw", "tilt"))},
        "peak_deg": {name: round(math.degrees(peak[name]), 3) for name in ("yaw", "tilt")},
    }
    if release_qpos is not None:
        result["drift_after_release_deg"] = {
            name: round(math.degrees(abs(final[i] - release_qpos[i])), 3)
            for i, name in enumerate(("yaw", "tilt"))}
    return result


CASES = [
    {"name": "hold", "seconds": 2.0},
    {"name": "gentle", "seconds": 1.5, "push_seconds": 1.0, "newtons": 6.0},
    {"name": "firm", "seconds": 1.5, "push_seconds": 1.0, "newtons": 30.0},
    {"name": "settle", "seconds": 3.0, "push_seconds": 1.0, "newtons": 12.0},
]


def run(cfg, output):
    import mujoco

    model = mujoco.MjModel.from_xml_string(build(cfg))
    friction = {"yaw": _fixture(cfg, "yaw")["friction"], "tilt": _fixture(cfg, "tilt")["friction"]}
    results = {}
    for case in CASES:
        case = dict(case)
        newtons = case.get("newtons", 0.0)
        # The push is a horizontal force into the screen face at the far panel corner.
        case["force"] = -SCREEN_NORMAL / np.linalg.norm(SCREEN_NORMAL) * newtons
        results[case["name"]] = _run_case(model, case, cfg)

    gentle, firm, settle = results["gentle"], results["firm"], results["settle"]
    verdicts = {
        "gravity_holds_panel": (results["hold"]["peak_deg"]["tilt"] < 0.5
                                and results["hold"]["peak_deg"]["yaw"] < 0.5),
        "gentle_push_is_below_friction": (gentle["torque_nm"]["max"]["yaw"] < friction["yaw"]
                                          and gentle["torque_nm"]["max"]["tilt"] < friction["tilt"]),
        "gentle_push_holds": (gentle["peak_deg"]["yaw"] < 2.0
                              and gentle["peak_deg"]["tilt"] < 2.0),
        "firm_push_is_above_friction": firm["torque_nm"]["initial"]["yaw"] > friction["yaw"],
        "firm_push_yields": firm["peak_deg"]["yaw"] > 5.0,
        "panel_stays_where_left": (settle["drift_after_release_deg"]["yaw"] < 1.5
                                   and settle["drift_after_release_deg"]["tilt"] < 1.5),
    }
    report = {
        "scope": ("MuJoCo dynamics of the authored Task 100 passive joints; not Isaac/PhysX, "
                  "not the G1, not task success"),
        "model": {"mass_kg": {"yaw": _fixture(cfg, "yaw")["mass"],
                             "tilt": _fixture(cfg, "tilt")["mass"]},
                  "joint_friction_nm": friction,
                  "timestep_s": model.opt.timestep},
        "cases": results,
        "verdicts": verdicts,
        "all_passed": all(verdicts.values()),
    }
    Path(output).write_text(json.dumps(report, indent=2) + "\n")
    return report


def _run_case_no_push(model, case, cfg):
    return _run_case(model, {**case, "push_seconds": 0.0}, cfg)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--output", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = json.loads(CONFIG.read_text())
    if args.command == "build":
        args.output.write_text(build(cfg))
        print(json.dumps({"model": str(args.output)}))
        return 0
    report = run(cfg, args.output)
    print(json.dumps({"all_passed": report["all_passed"], "verdicts": report["verdicts"]}, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
