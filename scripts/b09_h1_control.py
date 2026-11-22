"""B09 physical H1 controller qualification; never an Astra result."""
import argparse
import hashlib
import json
from pathlib import Path
import traceback
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
p.add_argument('--mode', choices=['forward', 'stand', 'backward', 'astra'], required=True)
p.add_argument('--clip', type=int)
p.add_argument('--planner-spool')
p.add_argument('--assets',type=Path)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=False)
ROOT = Path(__file__).resolve().parents[1]
assets = a.assets or ROOT / 'outputs/claims/B09_full_20261019/h1_assets'
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'multi_gpu': False, 'active_gpu': 0,
                     'physics_gpu': 0, 'limit_cpu_threads': 8,
                     'extra_args': ['--/renderer/multiGpu/enabled=false']})
report = {'scope': 'physical controller qualification only; no Astra inference',
          'mode': a.mode, 'seed': 'unseeded', 'status': 'RUNNING',
          'policy_sha256': hashlib.sha256((assets/'physx_policy.pt').read_bytes()).hexdigest()}
trace = []
planner = None
try:
    import torch
    import warp as wp
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import RigidPrim
    from isaacsim.robot.policy.examples.robots.h1 import H1FlatTerrainPolicy
    from pxr import UsdPhysics
    world = World(physics_dt=.005, rendering_dt=.005, device='cpu')
    world.scene.add_default_ground_plane()
    h1 = H1FlatTerrainPolicy('/World/H1', position=[0, 0, 1.05],
        usd_path=str(assets/'tree/Isaac/Robots/Unitree/H1/h1.usd'),
        policy_path=str(assets/'physx_policy.pt'), env_config_path=str(assets/'physx_env.yaml'))
    stage = omni.usd.get_context().get_stage()
    feet_paths = [str(prim.GetPath()) for prim in stage.Traverse()
                  if prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.GetName() in ('left_ankle_link','right_ankle_link')]
    if len(feet_paths) != 2:
        raise ValueError('Expected two ankle bodies: ' + str(feet_paths))
    # PhysX 6 requires a filter-pattern group per sensor pattern, including
    # net-force sensors. The legacy API default supplies only one group.
    feet = world.scene.add(RigidPrim(feet_paths, name='feet', reset_xform_properties=False,
                                     track_contact_forces=True, contact_filter_prim_paths_expr=[[], []]))
    body_paths=[str(prim.GetPath()) for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    bodies=world.scene.add(RigidPrim(body_paths,name='saved_bodies',reset_xform_properties=False))
    world.reset()
    h1.initialize()
    feet.initialize()
    bodies.initialize()
    report.update(feet_paths=feet_paths, joint_names=h1.robot.dof_names,
                  gravity_m_s2=9.81, root_pose_writes_after_initialization=0,
                  physics_dt=.005, policy_dt=h1._dt, decimation=h1._decimation, body_paths=body_paths)
    print('PHYSICAL_CONTROL_READY', flush=True)
    tick=0
    def advance(speed, seconds):
        global tick
        cmd=torch.tensor([float(speed),0.,0.])
        for _ in range(round(seconds/.005)):
            h1.forward(.005,cmd)
            world.step(render=False)
            tick+=1
            if tick%4:continue
            pos, quat = h1.robot.get_world_poses()
            lv, av = h1.robot.get_velocities()
            fp, fq = feet.get_world_poses()
            bp,bq=bodies.get_world_poses()
            trace.append(dict(t=tick*.005, root_position=pos.numpy()[0].tolist(),
                root_quaternion_wxyz=quat.numpy()[0].tolist(),
                root_linear_velocity=lv.numpy()[0].tolist(), root_angular_velocity=av.numpy()[0].tolist(),
                joint_positions=h1.robot.get_dof_positions().numpy()[0].tolist(),
                joint_velocities=h1.robot.get_dof_velocities().numpy()[0].tolist(),
                foot_positions=np.asarray(fp).tolist(), foot_contact_forces=np.asarray(feet.get_net_contact_forces(dt=.005)).tolist(),
                body_positions=np.asarray(bp).tolist(),body_quaternions_wxyz=np.asarray(bq).tolist(),
                command=cmd.tolist(), policy_calls=h1._policy_counter))
    advance(0.,2.)
    if a.mode!='astra':
        advance({'forward':.6,'stand':0.,'backward':-.6}[a.mode],10.)
    else:
        assert a.clip in range(1,49) and a.planner_spool
        from v2d_autonomous_policy import AutonomousPlanner,run_loop
        from b09_walking_score import THRESHOLDS
        def obj(props):return dict(type='object',properties=props,required=list(props),additionalProperties=False)
        schema=obj(dict(request_id={'type':'string'},model={'type':'string','enum':['gpt-6-astra']},
            reasoning_effort={'type':'string','enum':['medium']},rationale={'type':'string'},
            steps=dict(type='array',minItems=1,maxItems=4,items=obj(dict(action=obj(dict(
                skill={'type':'string','enum':['walk','stand','done']},
                speed_m_s={'type':'number','minimum':-.6,'maximum':.6},
                duration_s={'type':'number','minimum':.1,'maximum':5.})))))))
        row=next(r for r in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if r['number']==a.clip)
        task=dict(key=f'b09_clip{a.clip}_walking',clip_id=a.clip,
            instruction='Walk forward continuously on level ground, upright with alternating steps for at least 8 seconds and at least 1 metre forward displacement. Then finish.',
            source_identity=dict(sample_id=row['sample_id'],user_id=row['user_id']),
            scope='Authored H1 forward-walking fixture. No Gait3D query motion, source video fidelity or source-persona evaluation.',
            allowed_skills={'walk':'Run the vetted closed-loop H1 policy at speed_m_s for duration_s; measured contacts and state continue.',
                'stand':'Run the same balance controller at zero forward speed for duration_s.',
                'done':'Finish the episode without additional movement; never grants success.'},
            execution_contract='Choose speed and durations yourself, up to 4 steps per plan, 3 decisions and 6 actions total, 20 simulated seconds after initial settle. Each action lasts at most 5 seconds. No reference replay. The checker requires sustained measured locomotion; standing alone fails.',
            thresholds=THRESHOLDS)
        planner=AutonomousPlanner(a.planner_spool,task,schema,max_decisions=3)
        report.update(scope=task['scope'],clip=a.clip,source_identity=task['source_identity'],source_persona='NOT_VALIDATED',
            designed_persona='N/A',source_reference_motion_used=False,astra_decisions=planner.decisions)
        class Environment:
            def observe(self):
                f=trace[-1]
                return dict(time_s=f['t'],root_position=f['root_position'],root_quaternion_wxyz=f['root_quaternion_wxyz'],
                    root_linear_velocity=f['root_linear_velocity'],foot_positions=f['foot_positions'],
                    foot_contact_forces=f['foot_contact_forces'],joint_positions=f['joint_positions'],
                    elapsed_task_s=f['t']-2.,remaining_sim_seconds=22.-f['t'])
            def execute(self,action):
                if action['skill']=='done':return dict(status='success',finished=True)
                if tick*.005+action['duration_s']>22.:return dict(status='failed',reason='Remaining simulation budget too small')
                advance(action['speed_m_s'] if action['skill']=='walk' else 0.,action['duration_s'])
                return dict(status='success',reason='Bounded controller execution completed; semantic result is independently checked')
            def record(self,events):
                report['autonomous_events']=events
                (a.out/'autonomous_events.json').write_text(json.dumps(events,indent=2))
        outcome=run_loop(Environment(),planner,max_actions=6,max_sim_seconds=20)
        report['autonomous_status']=outcome['status']
    report['status'] = 'MEASURED_CONTROL_COMPLETED'
except BaseException:
    report.update(status='FAIL', error=traceback.format_exc())
    print(report['error'], flush=True)
finally:
    if planner is not None:planner.close(report['status'])
    (a.out/'trace.json').write_text(json.dumps(trace))
    (a.out/'verification.json').write_text(json.dumps(report, indent=2))
    app.close()
