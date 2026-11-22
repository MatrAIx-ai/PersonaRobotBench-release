"""CS01 engineering probe: complete G1 composition, real motor actuation and RGB.

Not a manipulation positive control, an Astra episode or a source-motion replay.
Source arrays and task goals are never loaded or rewritten by this probe.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import time
import traceback


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--shared-lock", type=Path, required=True)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--joint", default="left_elbow_joint")
    p.add_argument("--delta-rad", type=float, default=.08)
    a = p.parse_args()
    if os.name != "posix":
        p.error("Run this physics probe on the Linux execution host")
    scene = a.scene.resolve(strict=True)
    out = a.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    report = {"status": "QUEUED", "scope": __doc__, "scene": str(scene),
              "scene_sha256": sha(scene), "probe_sha256": sha(Path(__file__)),
              "model_calls": 0, "task_success": "NOT_EVALUATED",
              "source_persona_success": "NOT_EVALUATED", "physical_quality": "NOT_EVALUATED",
              "object_pose_commands": 0, "external_object_forces": 0, "GPU": a.gpu}

    def save():
        (out / "runtime_probe.json").write_text(json.dumps(report, indent=2) + "\n")

    save()
    import fcntl
    a.shared_lock.parent.mkdir(parents=True, exist_ok=True)
    with a.shared_lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        free = int(subprocess.check_output(["nvidia-smi", "-i", str(a.gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
        if free < 20000:
            report.update(status="BLOCKED_GPU_BUSY", free_MiB=free); save(); return 2
        report.update(status="STARTING", started_unix=time.time()); save()
        from isaacsim import SimulationApp
        app = SimulationApp(dict(headless=True, renderer="RaytracedLighting", multi_gpu=False,
                                  active_gpu=a.gpu, physics_gpu=a.gpu, create_new_stage=False,
                                  limit_cpu_threads=6, extra_args=["--/app/vulkan=true", "--/renderer/multiGpu/enabled=false", "--/renderer/asyncInit=false"]))
        try:
            import numpy as np
            import omni.usd
            import omni.timeline
            from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils, Sdf
            from isaacsim.core.api import World
            from isaacsim.core.prims import Articulation
            ctx = omni.usd.get_context(); ctx.open_stage(str(scene))
            for _ in range(5):
                app.update()
            stage = ctx.get_stage(); stage.Load()
            _, _, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(scene)))
            report["unresolved_assets"] = [str(x) for x in unresolved]
            # ComputeAllDependencies also visits unselected variants (Inspire,
            # backpack, sensors). Only active composition errors block this
            # ThreeFinger/PhysX/None fixture; retain the full packaging warnings.
            active_errors = [str(error) for prim in stage.TraverseAll()
                             for error in prim.GetPrimIndex().localErrors]
            report["active_composition_errors"] = active_errors
            assert not active_errors, ("Broken active scene composition", active_errors)
            robot_prim = stage.GetPrimAtPath("/World/Robot"); assert robot_prim.IsValid()
            joints = [x for x in Usd.PrimRange(robot_prim) if x.IsA(UsdPhysics.RevoluteJoint)]
            bodies = [x for x in Usd.PrimRange(robot_prim) if x.HasAPI(UsdPhysics.RigidBodyAPI)]
            left = [str(x.GetPath()) for x in bodies if "left" in str(x.GetPath()).lower() and "hand" in str(x.GetPath()).lower()]
            right = [str(x.GetPath()) for x in bodies if "right" in str(x.GetPath()).lower() and "hand" in str(x.GetPath()).lower()]
            report.update(robot_revolute_joint_count=len(joints), robot_rigid_body_count=len(bodies),
                          left_hand_bodies=left, right_hand_bodies=right)
            assert len(joints) == 43 and left and right, "Expected complete29body+14hand articulated G1"
            anchors = []
            for prim in Usd.PrimRange(robot_prim):
                if prim.IsA(UsdPhysics.FixedJoint):
                    joint = UsdPhysics.FixedJoint(prim)
                    if not joint.GetBody0Rel().GetTargets() and joint.GetBody1Rel().GetTargets():
                        anchors.append(str(prim.GetPath()))
            report.update(fixed_base=bool(anchors), fixed_base_anchors=anchors,
                          setup="Existing complete G1 task fixture; base anchoring is explicit, not a locomotion or balance test.")
            scenes = [x for x in stage.Traverse() if x.IsA(UsdPhysics.Scene)]
            assert len(scenes) == 1
            dt = 1 / 240
            world = World(physics_dt=dt, rendering_dt=1 / 60,
                          physics_prim_path=str(scenes[0].GetPath()), device="cpu")
            robot = world.scene.add(Articulation("/World/Robot", name="g1_runtime_probe"))
            world.reset()
            names = list(robot.dof_names); assert len(names) == 43
            assert a.joint in names, (a.joint, names)
            j = names.index(a.joint)
            q0 = np.asarray(robot.get_joint_positions())[0].copy()
            limits = np.asarray(robot.get_dof_limits())[0]
            target = q0.copy(); target[j] += a.delta_rad
            assert limits[j, 0] < target[j] < limits[j, 1]
            trace_t = []; trace_q = []
            robot.set_joint_position_targets(q0[None, :])
            for _ in range(120):
                world.step(render=False)
            settled = np.asarray(robot.get_joint_positions())[0].copy()
            for k in range(240):
                command = q0 + (target - q0) * min(1., (k + 1) / 120)
                robot.set_joint_position_targets(command[None, :]); world.step(render=False)
                if k % 4 == 0:
                    trace_t.append((k + 1) * dt); trace_q.append(np.asarray(robot.get_joint_positions())[0].copy())
            actual = np.asarray(robot.get_joint_positions())[0]
            error = abs(float(actual[j] - target[j])); moved = abs(float(actual[j] - settled[j]))
            trace = out / "measured_joint_probe.npz"
            np.savez_compressed(trace, time=np.asarray(trace_t), joint_names=np.asarray(names), positions_rad=np.asarray(trace_q))
            report.update(joint_names=names, commanded_joint=a.joint, requested_delta_rad=a.delta_rad,
                          actual_delta_rad=moved, terminal_target_error_rad=error,
                          measured_trace_sha256=sha(trace), actual_joint_actuation_pass=bool(moved > .04 and error < .02))
            # Render the real resulting state; no object/body pose writes.
            import omni.replicator.core as rep
            from PIL import Image
            omni.timeline.get_timeline_interface().pause()
            stage.SetEditTarget(stage.GetSessionLayer())
            product = rep.create.render_product("/World/Cameras/Overview", (960, 720))
            rgb = rep.AnnotatorRegistry.get_annotator("rgb"); rgb.attach(product)
            rep.orchestrator.step(rt_subframes=4, delta_time=0., pause_timeline=True)
            pixels = np.asarray(rgb.get_data(), dtype=np.uint8)[..., :3]
            assert pixels.shape == (720, 960, 3) and float(pixels.std()) > 2
            image = out / "g1_actuation_probe.png"; Image.fromarray(pixels).save(image)
            report.update(capture_sha256=sha(image), capture_shape=list(pixels.shape),
                          status="ACTUATION_SMOKE_PASS" if report["actual_joint_actuation_pass"] else "ACTUATION_SMOKE_FAIL",
                          completed_unix=time.time())
            save()
            return 0 if report["actual_joint_actuation_pass"] else 1
        except BaseException:
            report.update(status="ENGINEERING_ERROR", error=traceback.format_exc(), completed_unix=time.time()); save(); raise
        finally:
            app.close()


if __name__ == "__main__":
    raise SystemExit(main())
