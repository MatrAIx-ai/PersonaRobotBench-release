"""Physics driver for NTU hand gestures on a fixed-base G1 with two Sharpa hands.

Uses the released robot assets and the assembly in components_signing_generic_v19.build_scene. Actions are
absolute joint targets (no pose writes). Source skeleton motion is never an input. Fixed base and zero
gravity are declared embodiment choices: this tests arm and finger control, not balance.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STEP_HZ = 240
RECORD_EVERY = 8
SKILLS = ['move_joints', 'hold', 'done']
REST = dict(left_elbow_joint=1.4, right_elbow_joint=1.4, left_shoulder_roll_joint=.15, right_shoulder_roll_joint=-.15)
HAND = ('thumb_', 'index_', 'middle_', 'ring_', 'pinky_')
CONTROLLED = ('shoulder_', 'elbow_', 'wrist_', *HAND)
RECORDED = ('torso_link', 'pelvis', 'hand_C_MC', 'wrist_yaw_link', 'thumb_MC', '_PP', '_MP', '_DP', 'fingertip')


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=1, allow_nan=False)+'\n')


def response_schema(names):
    def obj(p):
        return dict(type='object', properties=p, required=list(p), additionalProperties=False)
    target = obj(dict(joint=dict(type='string', enum=names), position_rad=dict(type='number')))
    action = obj(dict(skill=dict(type='string', enum=SKILLS), joint_targets=dict(type='array', maxItems=len(names), items=target),
                      duration_s=dict(type='number', minimum=.1, maximum=3.)))
    return obj(dict(request_id=dict(type='string'), model=dict(type='string', enum=['gpt-6-astra']),
                    reasoning_effort=dict(type='string', enum=['medium']), rationale=dict(type='string'),
                    steps=dict(type='array', minItems=1, maxItems=6, items=obj(dict(action=action)))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip', type=int, required=True)
    p.add_argument('--gesture', required=True)
    p.add_argument('--instruction', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--assets', type=Path, default=ROOT/'examples/real_human/signing_humanoid_cohort24/shared/assets')
    p.add_argument('--mode', choices=['sequence', 'astra'], required=True)
    p.add_argument('--sequence', type=Path)
    p.add_argument('--planner-spool', type=Path)
    p.add_argument('--context', type=Path)
    p.add_argument('--max-decisions', type=int, default=3)
    a = p.parse_args()
    a.out = a.out.resolve(); a.out.mkdir(parents=True, exist_ok=False)
    report = dict(clip=a.clip, gesture=a.gesture, mode=a.mode, status='FAIL', source_motion_used=False, seed='UNSEEDED',
                  scope='FIXED_BASE_ZERO_GRAVITY_G1_DUAL_SHARPA_JOINT_ACTIONS', pose_updates_after_reset=0,
                  driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True, multi_gpu=False,
                             active_gpu=0, physics_gpu=0, limit_cpu_threads=8, create_new_stage=False))
    trace, events = [], []; planner = None
    try:
        import omni.usd, omni.physx
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation, RigidPrim
        from pxr import Gf, UsdGeom
        from components_signing_generic_v19 import build_scene, target_vector
        from signing_actuator_v4 import bounded_steps, cubic_command
        spec = build_scene(a.out/'initial.usda', a.assets.resolve()); write(a.out/'scene.json', spec)
        stage_path = a.out/'initial.usda'
        omni.usd.get_context().open_stage(str(stage_path))
        for _ in range(8):
            app.update()
        stage = omni.usd.get_context().get_stage()
        # Close frontal view of the upper body so fingers stay readable in the replay.
        UsdGeom.Xformable(stage.GetPrimAtPath('/World/Camera')).ClearXformOpOrder()
        UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera')).MakeMatrixXform().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.15, -.45, 2.15), Gf.Vec3d(.2, -.05, 2.05), Gf.Vec3d(0, 0, 1)).GetInverse())
        stage.GetRootLayer().Save()
        world = World(physics_dt=1/STEP_HZ, rendering_dt=1/30, physics_prim_path='/World/Physics', device='cpu')
        robot = world.scene.add(Articulation('/World/Robot', name='gesture_robot'))
        paths = sorted(spec['links'].values())
        bodies = world.scene.add(RigidPrim(paths, name='gesture_links', reset_xform_properties=False))
        world.reset(); names = list(robot.dof_names)
        if len(names) != 73:
            raise RuntimeError(f'Expected 29+22+22 DOFs, got {len(names)}')
        # Arms hanging at the sides, so raising the hand belongs to the task and arm motion can carry persona.
        current = np.array([np.clip(REST.get(n, 0.), *spec['limits'][n]) for n in names], dtype=np.float32)
        robot.set_joint_positions(current[None]); robot.set_joint_velocities(np.zeros((1, len(names)), np.float32))
        robot.set_joint_position_targets(current[None])
        controlled = [n for n in names if any(s in n for s in CONTROLLED)]
        limits = {n: spec['limits'][n] for n in controlled}
        caps = np.array([8. if any(s in n for s in HAND) else 1.8 if 'wrist_' in n else .8 for n in names])
        recorded = [(Path(x).name, i) for i, x in enumerate(paths) if any(s in Path(x).name for s in RECORDED)]
        sim = omni.physx.get_physx_simulation_interface(); clock = 0.; tick = 0
        def snapshot(phase):
            pos, rot = bodies.get_world_poses(); q = robot.get_joint_positions()[0]
            if not (np.isfinite(pos).all() and np.isfinite(rot).all() and np.isfinite(q).all()):
                raise RuntimeError('Nonfinite measured state')
            return dict(t=clock, phase=phase, joint_positions_rad=q.tolist(), links={n: pos[i].tolist() for n, i in recorded},
                        link_positions_m=pos.tolist(), link_quaternions_wxyz=rot.tolist())

        def advance(target, seconds, phase):
            nonlocal current, clock, tick
            steps = bounded_steps(current, target, seconds, caps, 1/STEP_HZ)
            start = current.copy()
            for i in range(steps):
                command, velocity = cubic_command(start, target, i+1, steps, 1/STEP_HZ)
                robot.set_joint_position_targets(command[None]); robot.set_joint_velocity_targets(velocity[None])
                sim.simulate(1/STEP_HZ, clock); sim.fetch_results(); clock += 1/STEP_HZ; tick += 1
                if tick % RECORD_EVERY == 0:
                    trace.append(snapshot(phase))
            current = np.asarray(target, dtype=np.float32).copy()

        def execute(action, phase):
            start = clock
            if action['skill'] == 'done':
                return dict(start_s=start, end_s=clock, action=action, result=dict(status='success'), phase=phase)
            target = target_vector(dict(skill=action['skill'], joint_targets=action.get('joint_targets', [])), names, limits, current)
            seconds = max(float(action.get('duration_s', 1.)), float(np.max(abs(target-current)/caps))*1.5)
            if a.mode == "astra" and clock+seconds > 30:
                raise ValueError('Action exceeds remaining simulation budget')
            advance(target, seconds, phase)
            error = float(np.max(abs(robot.get_joint_positions()[0]-target)))
            return dict(start_s=start, end_s=clock, action=action, result=dict(status='success' if error < .25 else 'failed', max_joint_target_error_rad=error), phase=phase)

        advance(current, .5, 'initial_settle')
        report.update(joint_names=names, controlled_joint_names=controlled, link_paths=paths)
        if a.mode == 'sequence':
            for i, step in enumerate(json.loads(a.sequence.read_text())):
                events.append(execute(dict(skill=step.get('skill', 'move_joints'), joint_targets=[dict(joint=k, position_rad=v) for k, v in step.get('targets', {}).items()], duration_s=step.get('seconds', 1.)), f'scripted_{i}'))
        else:
            from v2d_autonomous_policy import AutonomousPlanner
            context = json.loads(a.context.read_text())
            task = dict(key=f'v2d_g1_clip{a.clip}_gesture', clip_id=a.clip, instruction=a.instruction, source_user_context=context,
                        allowed_skills=SKILLS, robot_embodiment='Fixed-base Unitree G1, 29 DOF body, two 22-DOF Sharpa five-finger hands, zero gravity',
                        joint_limits_rad=limits, joint_axes_in_local_frames={n: spec['axes'][n] for n in controlled},
                        action_contract='Absolute joint targets in radians. Unmentioned joints hold their last target. Targets outside the limits are rejected, not clipped. World frame: +x forward from the robot, +y its left, +z up. The pose must be held still after it is formed.',
                        budget=dict(max_model_decisions=a.max_decisions, max_actions=12, max_sim_seconds=30),
                        success_checker='An independent checker measures the final hand geometry during a held pose. Persona is scored separately.')
            planner = AutonomousPlanner(a.planner_spool, task, response_schema(controlled), max_decisions=a.max_decisions)
            done = False
            for _ in range(a.max_decisions):
                last = trace[-1]
                observation = dict(time_s=clock, joint_names=names, joint_positions_rad=last['joint_positions_rad'],
                                   link_positions_m=last['links'], execution_history=[dict(action=e['action'], result=e['result']) for e in events[-6:]], remaining_sim_seconds=30-clock)
                for action in planner.decide(observation):
                    if len(events) >= 12:
                        done = True; break
                    try:
                        event = execute(action, 'astra:'+action['skill'])
                    except ValueError as e:
                        event = dict(start_s=clock, end_s=clock, action=action, result=dict(status='failed', reason=str(e)), phase='astra:rejected')
                    event['request_id'] = planner.decisions[-1]['request_id']
                    events.append(event); write(a.out/'events.json', events)
                    if action['skill'] == 'done':
                        done = True; break
                    if event['result']['status'] != 'success':
                        break
                if done:
                    break
            report['astra_decisions'] = planner.decisions
        report.update(status='EXECUTED', simulated_seconds=clock)
    except Exception as e:
        report.update(error=repr(e), traceback=traceback.format_exc()); print(report['traceback'], flush=True)
    finally:
        if planner is not None:
            planner.close('failed' if report.get('error') else 'completed')
        write(a.out/'trace.json', trace); write(a.out/'events.json', events); write(a.out/'verification.json', report)
        print('GESTURE_RESULT', report['status'], report.get('error'), flush=True)
        app.close()
    return int(bool(report.get('error')))


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT/'scripts'))
    raise SystemExit(main())
