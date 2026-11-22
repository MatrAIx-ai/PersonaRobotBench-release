"""Offline jar geometry preparation, not a source task or an Astra adapter.

Reuses the primitive dimensions/masses in build_interaction_scenes.py. The two
layouts exercise loose contact only: neither asserts thread engagement, a
source endpoint, robot reachability, grasping, or personalized success.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

LAYOUTS = ("lid_on_rim", "lid_beside")
TABLE_TOP = .72
DT = 1 / 240
STEPS = 480
# Component smoke-test gates fixed before execution; not task success criteria.
GATES = dict(max_support_error_m=.0015, max_xy_drift_m=.005,
             max_tail_linear_speed_m_s=.02, max_tail_angular_speed_rad_s=.1,
             min_gravity_drop_m=.0005, min_upright_cosine=.99)


def initial_positions(layout):
    if layout not in LAYOUTS:
        raise ValueError("Unknown geometry layout")
    return {"jar": [0., 0., TABLE_TOP + .062],
            "lid": ([0., 0., TABLE_TOP + .132] if layout == "lid_on_rim"
                    else [.16, 0., TABLE_TOP + .010])}


def build_scene(out, layout):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
    from build_interaction_scenes import body, shape, xform

    positions = initial_positions(layout)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    stage = Usd.Stage.CreateNew(str(out / "initial.usda"))
    stage.SetDefaultPrim(xform(stage, "/World").GetPrim())
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    physics = UsdPhysics.Scene.Define(stage, "/World/Physics")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    physics.GetPrim().AddAppliedSchema("PhysxSceneAPI")
    physics.GetPrim().CreateAttribute("physxScene:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
    material = UsdShade.Material.Define(stage, "/World/Friction")
    material_api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    material_api.CreateStaticFrictionAttr(.8)
    material_api.CreateDynamicFrictionAttr(.6)
    material_api.CreateRestitutionAttr(0.)
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(1800)
    shape(stage, "/World/Supports/table", (0, 0, TABLE_TOP-.025),
          (.8, .65, .05), (.42, .25, .12))
    body(stage, "/World/Objects/jar", positions["jar"], .35)
    for i in range(32):
        angle = i * math.tau / 32
        wall = shape(stage, f"/World/Objects/jar/Wall{i:02d}",
                     (.042*math.cos(angle), .042*math.sin(angle), 0),
                     (.008, .010, .12), (.5, .3, .12))
        wall.AddRotateZOp().Set(i * 360 / 32)
        ops = wall.GetOrderedXformOps()
        wall.SetXformOpOrder(sorted(ops, key=lambda op:
            0 if op.GetOpType() == UsdGeom.XformOp.TypeTranslate else
            2 if op.GetOpType() == UsdGeom.XformOp.TypeScale else 1))
    shape(stage, "/World/Objects/jar/Bottom", (0, 0, -.056),
          (.045, .045, .008), (.5, .3, .12), "cylinder")
    body(stage, "/World/Objects/lid", positions["lid"], .06)
    shape(stage, "/World/Objects/lid/Shape", (0, 0, 0),
          (.049, .049, .016), (.85, .4, .13), "cylinder")
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            prim.AddAppliedSchema("PhysxCollisionAPI")
            prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.002)
            prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(32)
            prim.CreateAttribute("physxRigidBody:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(8)
    stage.GetRootLayer().Save()
    source = Path(__file__).with_name("build_interaction_scenes.py")
    report = dict(layout=layout, initial_positions_m=positions, table_top_m=TABLE_TOP,
                  scope="Unassigned loose jar/lid geometry component; no robot or source task",
                  geometry_source="scripts/build_interaction_scenes.py: open_jar primitives",
                  geometry_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  scene_sha256=hashlib.sha256((out/"initial.usda").read_bytes()).hexdigest(),
                  object_masses_kg=dict(jar=.35, lid=.06), contact_offset_m=.002,
                  rest_offset_m=0., initial_support_clearance_m=.002,
                  screw_model_enabled=False, object_attachments=0,
                  task_success="NOT RUN", designed_persona="N/A", source_persona="NOT VALIDATED",
                  astra_calls=0, dt=DT, steps=STEPS, diagnostic_gates=GATES)
    (out/"geometry.json").write_text(json.dumps(report, indent=2))
    return report


def score_trace(trace, layout):
    """Check measured settling, including evidence gravity actually acted."""
    import numpy as np
    initial = initial_positions(layout)
    metrics = {}
    for name in ("jar", "lid"):
        p = np.asarray(trace[name]["position_m"], dtype=float)
        q = np.asarray(trace[name]["quaternion_wxyz"], dtype=float)
        v = np.asarray(trace[name]["velocity"], dtype=float)
        if p.shape != (STEPS+1, 3) or q.shape != (STEPS+1, 4) or v.shape != (STEPS+1, 6):
            raise ValueError("Incomplete measured trace")
        if not all(np.isfinite(a).all() for a in (p, q, v)):
            raise ValueError("Non-finite measured state")
        if not np.allclose(np.linalg.norm(q, axis=1), 1., atol=1e-4):
            raise ValueError("Non-unit measured orientation")
        if not np.allclose(p[0], initial[name], atol=1e-5):
            raise ValueError("Initial state does not match the frozen geometry")
        expected = (TABLE_TOP+.06 if name == "jar" else
                    TABLE_TOP+.128 if layout == "lid_on_rim" else TABLE_TOP+.008)
        m = dict(max_support_error_m=float(np.abs(p[60:, 2]-expected).max()),
                 max_xy_drift_m=float(np.linalg.norm(p[:, :2]-p[0, :2], axis=1).max()),
                 max_tail_linear_speed_m_s=float(np.linalg.norm(v[-60:, :3], axis=1).max()),
                 max_tail_angular_speed_rad_s=float(np.linalg.norm(v[-60:, 3:], axis=1).max()),
                 min_gravity_drop_m=float(p[0, 2]-p[-1, 2]),
                 min_upright_cosine=float((1-2*(q[:, 1]**2+q[:, 2]**2)).min()))
        m["passed"] = all(m[k] <= limit if k.startswith("max_") else m[k] >= limit
                          for k, limit in GATES.items())
        metrics[name] = m
    return dict(component_contact_settling_pass=all(m["passed"] for m in metrics.values()),
                measured_metrics=metrics, frozen_diagnostic_gates=GATES,
                task_success="NOT RUN", designed_persona="N/A", source_persona="NOT VALIDATED")


def simulate(out, layout):
    import numpy as np
    from isaacsim import SimulationApp
    gpu = int(os.environ.get("ISAAC_GPU_INDEX", "0"))
    app = SimulationApp(dict(headless=True, multi_gpu=False, active_gpu=gpu,
        physics_gpu=0, limit_cpu_threads=4, create_new_stage=False,
        extra_args=["--/app/vulkan=true", "--/renderer/multiGpu/enabled=false",
                    "--/app/exts/registryEnabled=false", "--/app/extensions/registryEnabled=false",
                    "--/rtx/verifyDriverVersion/enabled=false",
                    "--/telemetry/enableAnonymousData=false"]))
    try:
        from pxr import UsdPhysics
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.prims import RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        metadata = build_scene(out, layout)
        SimulationManager.enable_usd_notice_handler(True)
        context = omni.usd.get_context()
        context.open_stage(str(Path(out)/"initial.usda"))
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        assert not any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse())
        world = World(physics_dt=DT, rendering_dt=DT, physics_prim_path="/World/Physics", device="cpu")
        bodies = {name: world.scene.add(RigidPrim("/World/Objects/"+name, name=name,
                  reset_xform_properties=False)) for name in ("jar", "lid")}
        world.reset()
        trace = {n: dict(position_m=[], quaternion_wxyz=[], velocity=[]) for n in bodies}
        for step in range(STEPS+1):
            if step:
                world.step(render=False)
            for name, body_view in bodies.items():
                pos, quat = body_view.get_world_poses()
                trace[name]["position_m"].append(pos[0].tolist())
                trace[name]["quaternion_wxyz"].append(quat[0].tolist())
                trace[name]["velocity"].append(body_view.get_velocities()[0].tolist())
        path = Path(out)/"measured_trace.json"
        path.write_text(json.dumps(trace))
        result = score_trace(trace, layout)
        result.update(scene_sha256=metadata["scene_sha256"], trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      physics_device="cpu", physics_hz=240, simulation_seconds=2., seed="unseeded",
                      implementation_sha256=metadata["implementation_sha256"],
                      object_pose_assignments_during_execution=0, external_object_forces=0,
                      screw_model_enabled=False, astra_calls=0, gpu_index=gpu)
        (Path(out)/"settling_result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
        return 0 if result["component_contact_settling_pass"] else 2
    finally:
        app.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout", choices=LAYOUTS, required=True)
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output directory; existing evidence is immutable")
    if args.simulate:
        return simulate(args.out.resolve(), args.layout)
    print(json.dumps(build_scene(args.out.resolve(), args.layout), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
