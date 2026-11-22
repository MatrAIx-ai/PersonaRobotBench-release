"""Prototype measured G1 laptop interface for source clip 454.

The scene is an explicitly authored G1 fixture, not an ARCTIC source replay.
No policy outcome is certified until task controls and physical-quality audits
are complete. Source motion is neither loaded as a controller nor overwritten.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


class InvalidControlAction(ValueError):
    """A caller action is invalid; a policy runner must not call it an engine fault."""


def validate_action_shape(action):
    """Reject malformed commands and hidden state-write fields before physics."""
    if not isinstance(action, dict):
        raise InvalidControlAction('Action must be an object')
    skill = action.get('skill')
    if skill == 'done':
        if set(action) != {'skill'}:
            raise InvalidControlAction('done accepts only the skill field')
        return
    if skill not in ('joint_targets', 'hold'):
        raise InvalidControlAction('Unsupported control operation')
    if set(action) != {'skill', 'duration_s', 'joints'}:
        raise InvalidControlAction('Control requires exactly skill, duration_s and joints')
    duration = action['duration_s']
    if (isinstance(duration, bool) or not isinstance(duration, (int, float))
            or not math.isfinite(duration) or not .1 <= duration <= 5):
        raise InvalidControlAction('duration_s must be a finite number in [.1,5]')
    if not isinstance(action['joints'], dict):
        raise InvalidControlAction('joints must be an object')
    if skill == 'hold' and action['joints']:
        raise InvalidControlAction('Hold cannot change joints')


def setup(root, handoff):
    root, handoff = Path(root).resolve(), Path(handoff).resolve()
    payload = json.loads(handoff.read_text())
    binding = payload["binding"]
    if (binding["source_dataset"], binding["query_id"], binding["user_id"]) != ("arctic", "s10/laptop_use_02", "s10"):
        raise ValueError("This prototype is bound to source clip 454 only")
    return {"root": root, "handoff": payload, "handoff_sha256": hashlib.sha256(handoff.read_bytes()).hexdigest(),
            "scene": root/"laptop_lid/scenes/laptop_lid_g1.usda"}


def reset(context, world, robot, bodies):
    """One fresh process/scene per episode; reset is forbidden after execution."""
    if context.get("started"):
        raise RuntimeError("Use a fresh process to reset; never rewind a scored episode")
    world.reset()
    import numpy as np
    names = list(robot.dof_names)
    assert len(names) == 43
    q = np.asarray(robot.get_joint_positions())[0].copy()
    context.update(world=world, robot=robot, bodies=bodies, names=names,
                   limits=np.asarray(robot.get_dof_limits())[0].copy(),
                   target=q, time_s=0., trace=[], started=True, terminated=False)
    robot.set_joint_position_targets(q[None, :])
    advance(context, .5)
    context["initial_lid_angle_rad"] = context["trace"][-1]["lid_angle_rad"]
    return observe(context)


def observe(context):
    import numpy as np
    from scipy.spatial.transform import Rotation
    result = {"time_s": context["time_s"], "objects": {}}
    for name, body in context["bodies"].items():
        p, q = body.get_world_poses()
        v = np.asarray(body.get_velocities())[0]
        force = np.asarray(body.get_contact_force_matrix(dt=1/240))[0]
        assert np.isfinite(np.r_[p.ravel(), q.ravel(), v, force.ravel()]).all()
        mags = np.linalg.norm(force, axis=-1)
        result["objects"][name] = {"position_m": p[0].tolist(), "quaternion_wxyz": q[0].tolist(),
                                     "velocity_m_s_rad_s": v.tolist(), "hand_contact_N": float(mags[1:].sum()),
                                     "table_contact_N": float(mags[0])}
    base, lid = [result["objects"][n] for n in ("base", "lid")]
    rb = Rotation.from_quat(np.asarray(base["quaternion_wxyz"])[[1,2,3,0]])
    rl = Rotation.from_quat(np.asarray(lid["quaternion_wxyz"])[[1,2,3,0]])
    result["lid_angle_rad"] = float((rb.inv()*rl).as_rotvec()[0])
    q = np.asarray(context["robot"].get_joint_positions())[0]
    result["robot"] = {"joint_names": context["names"], "joint_positions_rad": q.tolist(),
                       "joint_limits_rad": context["limits"].tolist()}
    return result


def advance(context, seconds, target=None):
    import numpy as np
    if context["terminated"]:
        raise RuntimeError("Episode already terminated")
    robot, world = context["robot"], context["world"]
    start = context["target"].copy()
    end = start if target is None else target
    count = max(1, math.ceil(seconds*240))
    for k in range(count):
        command = start+(end-start)*((k+1)/count)
        robot.set_joint_position_targets(command[None, :])
        world.step(render=False); context["time_s"] += 1/240
        if k % 4 == 0 or k+1 == count:
            context["trace"].append(observe(context))
    context["target"] = np.asarray(end).copy()


def act(context, action):
    import numpy as np
    validate_action_shape(action)
    if context.get('terminated', False):
        raise InvalidControlAction('Episode already terminated')
    if action["skill"] == "done":
        return terminate(context)
    duration = float(action["duration_s"])
    target = context["target"].copy()
    joints = action["joints"]
    if not isinstance(joints, dict) or set(joints)-set(context["names"]):
        raise InvalidControlAction("Unknown joint target")
    if action["skill"] == "hold" and joints:
        raise InvalidControlAction("Hold cannot change joints")
    for name, value in joints.items():
        i = context["names"].index(name)
        if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value):
            raise InvalidControlAction("Finite numeric joint targets required")
        if not context["limits"][i,0] <= value <= context["limits"][i,1]:
            raise InvalidControlAction("Joint target outside actual USD limits")
        target[i] = value
    # Conservative actuator command envelope, not an inferred source trajectory.
    rate = np.asarray([1. if "hand_" in n else .4 for n in context["names"]])
    required = float(np.max(abs(target-context["target"])/rate))
    if required > duration+1e-6:
        return {"status": "failed", "reason": "Command exceeds controller slew envelope; request smaller increments or longer duration",
                "minimum_duration_s": required}
    advance(context, duration, target)
    actual = np.asarray(context["robot"].get_joint_positions())[0]
    error = float(np.max(abs(actual-target)))
    return {"status": "success" if error < .08 else "failed", "maximum_joint_target_error_rad": error}


def terminate(context):
    advance(context, 1.)
    context["terminated"] = True
    return {"status": "success", "finished": True}


def score(context):
    """Return measurements only until semantic/physical controls are certified."""
    frames = context["trace"]
    initial = context["initial_lid_angle_rad"]
    return {"task_success": "NOT_EVALUATED", "source_persona_success": "NOT_EVALUATED",
            "physical_quality": "NOT_EVALUATED", "frame_count": len(frames),
            "maximum_lid_excursion_rad": max(abs(f["lid_angle_rad"]-initial) for f in frames),
            "hand_contact_samples": sum(any(o["hand_contact_N"] > .1 for o in f["objects"].values()) for f in frames),
            "reason": "Authored G1 fixture prototype: task positive/idle/wrong controls, source asset alignment, mobile-base support and physical quality audit pending.",
            "object_runtime_pose_commands": 0, "external_object_forces": 0,
            "source_motion_modified": False, "source_replay": False, "fixed_base_prototype": True}


def replay(context, output):
    import numpy as np
    import omni.replicator.core as rep
    from PIL import Image
    product = rep.create.render_product("/World/Cameras/Overview", (960,720))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb"); rgb.attach(product)
    rep.orchestrator.step(rt_subframes=4, delta_time=0., pause_timeline=True)
    pixels = np.asarray(rgb.get_data(), dtype=np.uint8)[...,:3]
    Image.fromarray(pixels).save(Path(output)/"terminal.png")
    (Path(output)/"measured_replay.json").write_text(json.dumps(context["trace"])+"\n")
    # This frame/state trace is not yet a clear video replay delivery.


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--handoff", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--actions", type=Path, help="Explicit engineering control file; never a source trajectory")
    p.add_argument("--shared-lock", type=Path, required=True)
    p.add_argument("--gpu", type=int, default=1)
    a = p.parse_args()
    context = setup(a.root, a.handoff)
    actions = json.loads(a.actions.read_text()) if a.actions else [{"skill":"hold","joints":{},"duration_s":2.}]
    if not isinstance(actions, list) or len(actions) > 80:
        p.error("At most 80 explicit engineering actions allowed")
    for action in actions:
        validate_action_shape(action)
    a.output.mkdir(parents=True, exist_ok=False)
    import fcntl
    a.shared_lock.parent.mkdir(parents=True, exist_ok=True)
    with a.shared_lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        import subprocess
        free = int(subprocess.check_output(["nvidia-smi","-i",str(a.gpu),"--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())
        if free < 20000:
            raise RuntimeError("GPU busy; refusing to contend with another job")
        from isaacsim import SimulationApp
        app = SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=a.gpu,physics_gpu=a.gpu,
                                  limit_cpu_threads=6,create_new_stage=False))
        try:
            import omni.usd
            from pxr import Usd, UsdPhysics
            from isaacsim.core.api import World
            from isaacsim.core.prims import Articulation, RigidPrim
            usd = omni.usd.get_context(); usd.open_stage(str(context["scene"]))
            for _ in range(5): app.update()
            stage = usd.get_stage()
            robot_prim = stage.GetPrimAtPath("/World/Robot")
            hands = [str(x.GetPath()) for x in Usd.PrimRange(robot_prim)
                     if x.HasAPI(UsdPhysics.RigidBodyAPI) and "_hand/" in str(x.GetPath())]
            assert len(hands) == 16
            scenes = [str(x.GetPath()) for x in stage.Traverse() if x.IsA(UsdPhysics.Scene)]
            assert len(scenes) == 1
            world = World(physics_dt=1/240,rendering_dt=1/60,physics_prim_path=scenes[0],device="cpu")
            robot = world.scene.add(Articulation("/World/Robot",name="g1"))
            bodies = {name: world.scene.add(RigidPrim(path,name=name,reset_xform_properties=False,
                       track_contact_forces=True,contact_filter_prim_paths_expr=["/World/Desk",*hands],max_contact_count=16384))
                      for name,path in {"base":"/World/Objects/LaptopSet/Laptop","lid":"/World/Objects/LaptopSet/Lid"}.items()}
            reset(context,world,robot,bodies)
            events=[]
            for action in actions:
                if context["time_s"] >= 240:
                    raise RuntimeError("Engineering action budget exceeded")
                events.append({"action":action,"result":act(context,action)})
                if context["terminated"]:break
            if not context["terminated"]:terminate(context)
            result=score(context);result.update(model_calls=0,control="EXPLICIT_ENGINEERING_ACTIONS" if a.actions else "IDLE_NEGATIVE_CANDIDATE",
                                                source_binding=context["handoff"]["binding"],events=events)
            replay(context,a.output)
            (a.output/"result.json").write_text(json.dumps(result,indent=2)+"\n")
        except BaseException:
            import traceback
            (a.output/"engineering_error.json").write_text(json.dumps({"status":"ENGINEERING_ERROR",
                "error":traceback.format_exc(),"model_calls":0,"task_success":"NOT_EVALUATED"},indent=2)+"\n")
            raise
        finally:app.close()


if __name__ == "__main__":main()
