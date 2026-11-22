"""Mobile G1 reference-controller diagnostic: physical objects plus fidelity.

No runtime base/object pose commands or holding constraints. Source fingers are
unobserved; neutral Dex3 hands are an explicit adapter. NTU traces stay private.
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
from robot_motion_similarity import compare

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--numbers',type=int,nargs='*')
p.add_argument('--no-action',action='store_true');p.add_argument('--output',type=Path)
a=p.parse_args();out=a.output or ROOT/'outputs/sports_mobile_20261017'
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
            scope='Mobile base; actual joint/root/object telemetry; original elapsed clock; neutral derived Dex3 fingers are not observed source fingers',
            object_pose_commands=0,external_object_forces=0,hand_object_constraints=0,
            source_distribution='LOCAL_ONLY',samples=[])
try:
    import omni.usd,omni.physx
    from pxr import Usd,UsdPhysics,Sdf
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
                original={k:data[k].copy() for k in data.files}
                times=data['target_times_seconds'].copy();source_q=data['joint_positions_rad'].copy();source_names=data['joint_names'].tolist()
            entry.update(source_motion_sha256=hashlib.sha256(motion.read_bytes()).hexdigest(),
                         scene_sha256=hashlib.sha256((scene/'initial.usda').read_bytes()).hexdigest(),
                         config_sha256=hashlib.sha256((scene/'object_success.json').read_bytes()).hexdigest())
            World.clear_instance();ctx.open_stage(str(scene/'initial.usda'))
            for _ in range(10):app.update()
            stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
            link_names=original['g1_link_names'].tolist();link_paths=[]
            for name in link_names:
                matches=[str(v.GetPath()) for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if v.HasAPI(UsdPhysics.RigidBodyAPI) and v.GetName()==name]
                assert len(matches)==1,(name,matches)
                link_paths.append(matches[0])
            for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
                if prim.HasAPI(UsdPhysics.ArticulationRootAPI):prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                if prim.IsA(UsdPhysics.Joint):
                    joint=UsdPhysics.Joint(prim)
                    if not joint.GetBody0Rel().GetTargets() or not joint.GetBody1Rel().GetTargets():joint.CreateJointEnabledAttr(False)
            root=stage.GetPrimAtPath(link_paths[link_names.index('pelvis')]);UsdPhysics.ArticulationRootAPI.Apply(root)
            root.AddAppliedSchema('PhysxArticulationAPI');root.CreateAttribute('physxArticulation:enabledSelfCollisions',Sdf.ValueTypeNames.Bool).Set(True)
            root.CreateAttribute('physxArticulation:solverPositionIterationCount',Sdf.ValueTypeNames.Int).Set(32)
            root.CreateAttribute('physxArticulation:solverVelocityIterationCount',Sdf.ValueTypeNames.Int).Set(8)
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
                reset_xform_properties=False,track_contact_forces=True,contact_filter_prim_paths_expr=[filters],max_contact_count=32768)) for n in names}
            probe=world.scene.add(RigidPrim(link_paths,name='measured_g1_links',reset_xform_properties=False))
            world.reset();dofs=list(robot.dof_names)
            q0=np.array([spec['initial_joint_positions_rad'].get(n,0) for n in dofs],np.float32)
            mapping=[(dofs.index(n),i) for i,n in enumerate(source_names) if n in dofs]
            command=q0.copy()
            for j,k in mapping:command[j]=source_q[0,k]
            robot.set_joint_positions(command[None,:]);robot.set_joint_velocities(np.zeros((1,len(dofs)),np.float32))
            actual_link_names=[next(n for n,path in zip(link_names,link_paths) if path==v) for v in probe.prim_paths]
            pelvis=link_names.index('pelvis');rp=original['g1_positions_m'][:,pelvis];rq=original['g1_quaternions_wxyz'][:,pelvis]
            robot.set_world_poses(rp[:1].astype(np.float32),rq[:1].astype(np.float32))
            initial_dt=times[1]-times[0];r=Rotation.from_quat(rq[:2][:,[1,2,3,0]])
            robot.set_velocities(np.asarray([np.r_[(rp[1]-rp[0])/initial_dt,(r[1]*r[0].inv()).as_rotvec()/initial_dt]],np.float32))
            sim=omni.physx.get_physx_simulation_interface()
            clock=0.;trace={k:[] for k in ['time','position','quaternion_wxyz','linear_velocity','angular_velocity','hand_force','grip_force','floor_force','support_force']}
            executed={k:[] for k in ['time','joint_positions_rad','link_positions_m','link_quaternions_wxyz']};clips=0
            max_tracking=0.
            duration=float(times[-1]-times[0]);limits=np.asarray(robot.get_dof_limits())[0]
            for step in range(int(np.floor(duration/dt))):
                local=clock+dt
                if not a.no_action:
                    for j,k in mapping:command[j]=np.interp(max(0,local)+times[0],times,source_q[:,k])
                clips+=int(np.any(command<limits[:,0]) or np.any(command>limits[:,1]));command=np.clip(command,limits[:,0],limits[:,1]);robot.set_joint_position_targets(command[None,:])
                sim.simulate(dt,clock);sim.fetch_results();clock+=dt
                if step%120==0:app.update()
                pos,quat=probe.get_world_poses();executed['time'].append(clock);executed['joint_positions_rad'].append(robot.get_joint_positions()[0].copy());executed['link_positions_m'].append(pos.copy());executed['link_quaternions_wxyz'].append(quat.copy())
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
            actual={k:np.asarray(v) for k,v in executed.items()};actual.update(joint_names=np.array(dofs),link_names=np.array(actual_link_names))
            similarity=compare(original,actual)
            scored=score(arrays,config)
            assert scored['task_outcome']!='NOT_EVALUABLE',scored
            folder=out/f'{number:03d}';folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/'object_trace.npz',**arrays)
            np.savez_compressed(folder/'executed_robot_trace.npz',**actual)
            entry.update(physics_status='PASS',**scored,physics_steps=len(arrays['time']),physics_dt_s=dt,
                         motion_similarity=similarity,base_mode='mobile',source_fingers_observed=False,command_limit_clip_steps=clips,
                         source_archive_unchanged=hashlib.sha256(motion.read_bytes()).hexdigest()==entry['source_motion_sha256'],
                         max_joint_tracking_error_rad=max_tracking,
                         peak_hand_contact_N=float(np.max(arrays['hand_force'])),
                         peak_floor_contact_N=float(np.max(arrays['floor_force'])),
                         trace_sha256=hashlib.sha256((folder/'object_trace.npz').read_bytes()).hexdigest())
            entry['task_and_retention_pass']=bool(scored['success'] and similarity.get('retention_gate_pass',False))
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
