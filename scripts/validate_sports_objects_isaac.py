"""CS01 dynamic-object audit of source BODY joint replay, not an object controller.

Source wrists/fingers stay neutral as supplied. Base stays fixed at authored pose.
Joint targets interpolate nominal 30Hz source timing; this is a distinct dynamic
diagnostic, not the original kinematic replay. Objects never receive pose/force commands.
All NTU-derived trace/media stay local-only. Public summary contains no source poses.
"""
import argparse
import hashlib
import json
import os
import platform
import traceback
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from sports_object_scoring import score

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--numbers',type=int,nargs='*')
p.add_argument('--no-action',action='store_true');p.add_argument('--output',type=Path)
a=p.parse_args();out=a.output or ROOT/'outputs/sports_object_validation_20261016'
out.mkdir(parents=True,exist_ok=True)
index=json.loads((ROOT/'motion_player/task_models/index.json').read_text())
rows=[r for r in index['samples'] if r.get('object_criteria_available') and (not a.numbers or r['number'] in a.numbers)]
catalog=json.loads((ROOT/'motion_player/index.json').read_text())
import osqp
from isaacsim import SimulationApp
gpu=int(os.environ.get('ISAAC_GPU_INDEX','1'))
app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,
                       limit_cpu_threads=8,create_new_stage=False,
                       extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']))
report=dict(host=platform.node(),gpu=gpu,mode='NO_ACTION' if a.no_action else 'SOURCE_BODY_JOINT_TARGET_REPLAY',
            scope='Real PhysX object/contact telemetry; fixed base; neutral source hands; nominal source timing',
            object_pose_commands=0,external_object_forces=0,hand_object_constraints=0,
            source_distribution='LOCAL_ONLY',samples=[])
try:
    import omni.usd,omni.physx
    from pxr import Usd,UsdPhysics
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation,RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager
    SimulationManager.enable_usd_notice_handler(True)
    from omni.physx.bindings import _physx
    import carb
    carb.settings.get_settings().set_bool(_physx.SETTING_UPDATE_TO_USD,True)
    ctx=omni.usd.get_context()
    for row in rows:
        number=row['number'];entry=dict(number=number,task_group=row['task_group'],physics_status='FAIL',task_outcome='NOT_EVALUABLE')
        report['samples'].append(entry);world=None
        try:
            scene=ROOT/row['scene'];spec=json.loads((scene/'scene.json').read_text())
            config=json.loads((scene/'object_success.json').read_text())
            source=catalog['samples'][number-1];playback=source['playback']
            base=ROOT/'outputs/recheck700_20261015/input/motion_player/bundles'/playback['bundle']
            meta=json.loads((base/playback['metadata']).read_text())
            motion=base/meta['motion']
            with np.load(motion,allow_pickle=False) as data:
                times=data['target_times_seconds'].copy();source_q=data['joint_positions_rad'].copy();source_names=data['joint_names'].tolist()
            entry.update(source_motion_sha256=hashlib.sha256(motion.read_bytes()).hexdigest(),
                         scene_sha256=hashlib.sha256((scene/'initial.usda').read_bytes()).hexdigest(),
                         config_sha256=hashlib.sha256((scene/'object_success.json').read_bytes()).hexdigest())
            World.clear_instance();ctx.open_stage(str(scene/'initial.usda'))
            for _ in range(10):app.update()
            stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
            assert not any(UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get() for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Objects')) if prim.HasAPI(UsdPhysics.RigidBodyAPI))
            dt=1/240
            world=World(physics_dt=dt,rendering_dt=1/60,physics_prim_path='/World/Physics',device='cpu')
            robot=world.scene.add(Articulation('/World/Robot',name='robot'))
            sides={side:[str(prim.GetPath()) for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot'))
                         if prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.GetName().startswith(side+'_hand_')]
                   for side in ['left','right']}
            handpaths=sides['left']+sides['right'];nh=len(handpaths)
            assert all(sides.values()),'Missing physical hand bodies'
            filters=handpaths+['/World/Floor']+[s['path'] for s in spec['supports'].values()]
            names=list(spec['objects']);bodies={n:world.scene.add(RigidPrim(spec['objects'][n]['path'],name=n,
                reset_xform_properties=False,track_contact_forces=True,contact_filter_prim_paths_expr=filters,max_contact_count=32768)) for n in names}
            world.reset();dofs=list(robot.dof_names)
            q0=np.array([spec['initial_joint_positions_rad'].get(n,0) for n in dofs],np.float32)
            mapping=[(dofs.index(n),i) for i,n in enumerate(source_names) if n in dofs]
            command=q0.copy()
            if not a.no_action:
                for j,k in mapping:command[j]=source_q[0,k]
            robot.set_joint_positions(command[None,:]);robot.set_joint_velocities(np.zeros((1,len(dofs)),np.float32))
            sim=omni.physx.get_physx_simulation_interface()
            clock=0.;trace={k:[] for k in ['time','position','quaternion_wxyz','linear_velocity','angular_velocity','hand_force','grip_force','floor_force','support_force']}
            max_tracking=0.
            # Include initial settling in telemetry so contacts cannot be hidden from scorer.
            duration=float(times[-1]-times[0])+1.
            for step in range(int((duration+.5)/dt)):
                local=clock-.5
                if not a.no_action:
                    for j,k in mapping:command[j]=np.interp(max(0,local)+times[0],times,source_q[:,k])
                robot.set_joint_position_targets(command[None,:])
                sim.simulate(dt,clock);sim.fetch_results();clock+=dt
                if step%120==0:app.update()
                trace['time'].append(clock)
                values={key:[] for key in trace if key!='time'}
                for name,body in bodies.items():
                    pos,quat=body.get_world_poses();vel=body.get_velocities()[0]
                    forces=np.linalg.norm(np.asarray(body.get_contact_force_matrix(dt=dt))[0],axis=-1)
                    hands=[float(forces[:len(sides['left'])].sum()),float(forces[len(sides['left']):nh].sum())]
                    grip=[0.,0.]
                    if name=='tennis_racket' and max(hands)>0:
                        # Only measured contact points on the physical Grip collider qualify.
                        normal,points,normals,separation,counts,starts=body.get_contact_force_data(dt=dt)
                        points=np.asarray(points);normal=np.asarray(normal).reshape(-1)
                        counts=np.asarray(counts)[0];starts=np.asarray(starts)[0]
                        rot=Rotation.from_quat(quat[0][[1,2,3,0]])
                        for f in range(nh):
                            begin=int(starts[f]);end=begin+int(counts[f])
                            if end<=begin:continue
                            local_points=rot.inv().apply(points[begin:end]-pos[0])
                            on_grip=(local_points[:,1]>=-.267)&(local_points[:,1]<=-.093)&(np.linalg.norm(local_points[:,[0,2]],axis=1)<=.022)
                            grip[0 if f<len(sides['left']) else 1]+=float(normal[begin:end][on_grip].sum())
                    values['position'].append(pos[0]);values['quaternion_wxyz'].append(quat[0]);values['linear_velocity'].append(vel[:3]);values['angular_velocity'].append(vel[3:])
                    values['hand_force'].append(hands);values['grip_force'].append(grip)
                    values['floor_force'].append(float(forces[nh]));values['support_force'].append(float(forces[nh+1:].sum()))
                for key in values:trace[key].append(values[key])
                max_tracking=max(max_tracking,float(np.max(abs(robot.get_joint_positions()[0]-command))))
            arrays={k:np.asarray(v) for k,v in trace.items()};arrays['names']=np.array(names)
            scored=score(arrays,config)
            assert scored['task_outcome']!='NOT_EVALUABLE',scored
            folder=out/f'{number:03d}';folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/'object_trace.npz',**arrays)
            entry.update(physics_status='PASS',**scored,physics_steps=len(arrays['time']),physics_dt_s=dt,
                         max_joint_tracking_error_rad=max_tracking,
                         peak_hand_contact_N=float(np.max(arrays['hand_force'])),
                         peak_floor_contact_N=float(np.max(arrays['floor_force'])),
                         trace_sha256=hashlib.sha256((folder/'object_trace.npz').read_bytes()).hexdigest())
            (folder/'result.json').write_text(json.dumps(entry,indent=2)+'\n')
            print('SPORT_RESULT',number,entry['physics_status'],entry['task_outcome'],entry['failed_checks'],flush=True)
        except Exception:
            entry['error']=traceback.format_exc();print(entry['error'],flush=True)
        finally:
            if world is not None:world.stop()
            World.clear_instance();ctx.close_stage()
            (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    report['physics_status']='PASS' if rows and all(r['physics_status']=='PASS' for r in report['samples']) else 'FAIL'
    report['task_pass_count']=sum(r['task_outcome']=='PASS' for r in report['samples'])
finally:
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');app.close()
