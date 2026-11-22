"""Explicit free-base G1 engineering probe, not a task, source replay or policy episode.

Borrow the existing authored laptop fixture only to validate the full robot.
Session overrides remove world anchors and initialize a declared standing pose.
Only joint targets are commanded during physics. Video replays actual body poses
after physics is disabled; those rendering writes are not execution commands.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import traceback


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--shared-lock', type=Path, required=True)
    p.add_argument('--gpu', type=int, default=1)
    p.add_argument('--seconds', type=float, default=8.)
    p.add_argument('--execute-engineering', action='store_true')
    p.add_argument('--balance-ankles', action='store_true',
                   help='Independent IMU ankle-feedback controller; never source motion')
    p.add_argument('--leg-drive-damping-min',type=float,default=0.,
                   help='Explicit engineering actuator variant; original scene unchanged')
    a = p.parse_args()
    if os.name != 'posix' or not a.execute_engineering:
        p.error('Linux CS01 execution requires explicit --execute-engineering')
    if not 4 <= a.seconds <= 12:
        p.error('Probe duration must be4..12seconds')
    if not 0 <= a.leg_drive_damping_min <= 10:
        p.error('leg-drive-damping-min must be finite in [0,10]')
    scene = a.scene.resolve(strict=True)
    out = a.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(status='QUEUED', owner_pid=os.getpid(), scope=__doc__,
                  original_scene=str(scene), original_scene_sha256=sha(scene),
                  probe_sha256=sha(Path(__file__)), model_calls=0,
                  task_success='NOT_EVALUATED', persona_success='NOT_EVALUATED',
                  physical_quality='NOT_EVALUATED', source_replay=False,
                  source_motion_loaded=False, original_motion_modified=False,
                  runtime_root_pose_commands=0, external_robot_forces=0,
                  runtime_object_pose_commands=0, hand_object_attachments=0)

    def save():
        (out/'probe.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')

    save()
    (out/'probe_snapshot.py').write_bytes(Path(__file__).read_bytes())
    import fcntl
    a.shared_lock.parent.mkdir(parents=True, exist_ok=True)
    with a.shared_lock.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        free = int(subprocess.check_output(['nvidia-smi','-i',str(a.gpu),
            '--query-gpu=memory.free','--format=csv,noheader,nounits'], text=True).strip())
        if free < 20000:
            report.update(status='GPU_BUSY', free_MiB=free); save(); return 2
        report['status'] = 'INITIALIZING'; save()
        from isaacsim import SimulationApp
        app = SimulationApp(dict(headless=True,renderer='RaytracedLighting',
            multi_gpu=False,active_gpu=a.gpu,physics_gpu=a.gpu,
            create_new_stage=False,limit_cpu_threads=6,
            extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false',
                        '--/renderer/asyncInit=false']))
        try:
            import numpy as np
            from scipy.spatial.transform import Rotation
            import omni.usd, omni.timeline
            from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, Gf
            from isaacsim.core.api import World
            from isaacsim.core.prims import Articulation, RigidPrim
            ctx=omni.usd.get_context(); ctx.open_stage(str(scene))
            for _ in range(5): app.update()
            stage=ctx.get_stage(); stage.Load()
            errors=[str(e) for prim in stage.TraverseAll() for e in prim.GetPrimIndex().localErrors]
            assert not errors, errors
            stage.SetEditTarget(stage.GetSessionLayer())
            robot_prim=stage.GetPrimAtPath('/World/Robot'); assert robot_prim
            removed=[]
            for prim in list(Usd.PrimRange(robot_prim)):
                if prim.IsA(UsdPhysics.FixedJoint):
                    j=UsdPhysics.FixedJoint(prim)
                    if not j.GetBody0Rel().GetTargets() and j.GetBody1Rel().GetTargets():
                        removed.append(str(prim.GetPath())); prim.SetActive(False)
            pelvis=stage.GetPrimAtPath('/World/Robot/pelvis'); assert pelvis
            UsdPhysics.ArticulationRootAPI.Apply(pelvis)
            for prim in Usd.PrimRange(robot_prim):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(False)
                    assert not UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get()
            damping_changes=[]
            for prim in Usd.PrimRange(robot_prim):
                if prim.IsA(UsdPhysics.RevoluteJoint) and any(s in prim.GetName() for s in ('_hip_','_knee_','_ankle_')):
                    drive=UsdPhysics.DriveAPI.Get(prim,'angular')
                    old=float(drive.GetDampingAttr().Get() or 0.)
                    if old<a.leg_drive_damping_min:
                        drive.CreateDampingAttr(a.leg_drive_damping_min)
                        damping_changes.append({'joint':prim.GetName(),'original':old,'applied':a.leg_drive_damping_min})
            report['engineering_leg_damping_changes']=damping_changes
            assert not any(p.IsA(UsdPhysics.FixedJoint) and
                not UsdPhysics.FixedJoint(p).GetBody0Rel().GetTargets() and
                UsdPhysics.FixedJoint(p).GetBody1Rel().GetTargets()
                for p in Usd.PrimRange(robot_prim))
            floor=stage.GetPrimAtPath('/World/Floor'); assert floor
            cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'],False,True)
            floor_top=float(cache.ComputeWorldBound(floor).ComputeAlignedBox().GetMax()[2])
            foot_shapes=[p for p in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies())
                         if p.HasAPI(UsdPhysics.CollisionAPI) and
                         any(str(p.GetPath()) == '/World/Robot/'+name or
                             str(p.GetPath()).startswith('/World/Robot/'+name+'/')
                             for name in ('left_ankle_roll_link','right_ankle_roll_link'))]
            assert foot_shapes, 'Foot collision shapes required: '+str([
                str(p.GetPath()) for p in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies())
                if 'ankle' in str(p.GetPath())])
            report['foot_collision_paths']=[str(p.GetPath()) for p in foot_shapes]
            sole=min(float(cache.ComputeWorldBound(p).ComputeAlignedBox().GetMin()[2]) for p in foot_shapes)
            dz=floor_top+.004-sole; assert abs(dz)<.2, (sole,floor_top)
            world_cache=UsdGeom.XformCache()
            assert np.allclose(np.asarray(world_cache.GetLocalToWorldTransform(robot_prim.GetParent())),np.eye(4))
            M=np.asarray(world_cache.GetLocalToWorldTransform(robot_prim)).copy(); M[3,2]+=dz
            UsdGeom.Xformable(robot_prim).MakeMatrixXform().Set(Gf.Matrix4d(M.tolist()))
            report.update(removed_world_anchors=removed, free_base=True,
                          initial_floor_calibration_m=dz, floor_top_m=floor_top)
            scenes=[p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]; assert len(scenes)==1
            gravity=UsdPhysics.Scene(scenes[0]); assert abs(float(gravity.GetGravityMagnitudeAttr().Get())-9.81)<1e-5
            world=World(physics_dt=1/240,rendering_dt=1/60,
                        physics_prim_path=str(scenes[0].GetPath()),device='cpu')
            robot=world.scene.add(Articulation('/World/Robot',name='mobile_g1'))
            body_paths=[str(p.GetPath()) for p in stage.Traverse()
                        if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            desk_paths=[str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Desk'))
                        if p.HasAPI(UsdPhysics.CollisionAPI)]
            assert desk_paths, 'Concrete desk collision actors required'
            contact_filters=['/World/Floor',*desk_paths]
            bodies=world.scene.add(RigidPrim(body_paths,name='measured_bodies',
                reset_xform_properties=False,track_contact_forces=True,
                contact_filter_prim_paths_expr=[list(contact_filters) for _ in body_paths],
                max_contact_count=32768))
            world.reset(); names=list(robot.dof_names); assert len(names)==43
            home=np.asarray(robot.get_joint_positions())[0].copy()
            authored={p.GetName():UsdPhysics.DriveAPI.Get(p,'angular').GetTargetPositionAttr().Get()
                      for p in Usd.PrimRange(robot_prim) if p.IsA(UsdPhysics.RevoluteJoint)}
            for i,name in enumerate(names):
                if authored.get(name) is not None:home[i]=np.deg2rad(authored[name])
            limits=np.asarray(robot.get_dof_limits())[0]
            assert np.all(home>=limits[:,0]-1e-6) and np.all(home<=limits[:,1]+1e-6)
            robot.set_joint_positions(home[None,:]); robot.set_joint_position_targets(home[None,:])
            report.update(joint_names=names,initialized_joint_positions_rad=home.tolist(),
                          body_paths=list(bodies.prim_paths),robot_joint_count=len(names),
                          contact_filter_paths=contact_filters,
                          status='RUNNING_PHYSICS'); save()
            body_paths=list(bodies.prim_paths); pi=body_paths.index('/World/Robot/pelvis')
            foot_ids=[i for i,p in enumerate(body_paths) if p.endswith(('left_ankle_roll_link','right_ankle_roll_link'))]
            assert len(foot_ids)==2
            times=[]; qs=[]; vs=[]; positions=[]; quats=[]; contacts=[]; commands=[]
            arm=names.index('left_elbow_joint'); target=home.copy(); target[arm]+=.08
            assert target[arm]<=limits[arm,1]
            initial_root_q=np.asarray(robot.get_world_poses()[1])[0]
            initial_root_R=Rotation.from_quat(initial_root_q[[1,2,3,0]])
            yaw=initial_root_R.as_euler('xyz')[2]
            heading=Rotation.from_euler('z',yaw)
            ankle_ids={kind:[names.index(side+'_ankle_'+kind+'_joint') for side in ('left','right')]
                       for kind in ('pitch','roll')}
            previous_command=home.copy()
            report['ankle_feedback_adapter']={'enabled':a.balance_ankles,
                'kind':'Explicit inferred engineering controller, not source or policy motion',
                'gains':{'orientation':1.25,'angular_velocity':.2},
                'maximum_residual_rad':.35,'maximum_ankle_target_rate_rad_s':2.,
                'root_or_external_force_control':False};save()
            for k in range(round(a.seconds*240)):
                t=(k+1)/240; alpha=min(1.,max(0.,t-2.))
                command=home+alpha*(target-home)
                if a.balance_ankles:
                    root_q=np.asarray(robot.get_world_poses()[1])[0]
                    angles=(heading.inv()*Rotation.from_quat(root_q[[1,2,3,0]])).as_euler('xyz')
                    omega=heading.inv().apply(np.asarray(robot.get_velocities())[0,3:])
                    for kind,component in (('pitch',1),('roll',0)):
                        residual=float(np.clip(1.25*angles[component]+.2*omega[component],-.35,.35))
                        for i in ankle_ids[kind]:
                            desired=np.clip(home[i]+residual,limits[i,0],limits[i,1])
                            command[i]=previous_command[i]+np.clip(desired-previous_command[i],-2/240,2/240)
                robot.set_joint_position_targets(command[None,:]);previous_command=command.copy();world.step(render=False)
                if k%4==0:
                    pp,qq=bodies.get_world_poses(); ff=np.asarray(bodies.get_contact_force_matrix(dt=1/240))
                    assert ff.shape==(len(body_paths),len(contact_filters),3),ff.shape
                    q=np.asarray(robot.get_joint_positions())[0]; v=np.asarray(robot.get_joint_velocities())[0]
                    assert np.isfinite(np.r_[pp.ravel(),qq.ravel(),ff.ravel(),q,v]).all()
                    times.append(t);qs.append(q.copy());vs.append(v.copy());positions.append(np.array(pp));quats.append(np.array(qq));contacts.append(ff);commands.append(command.copy())
                if (k+1)%240==0:
                    report.update(physics_steps_completed=k+1,simulated_seconds=t);save()
            x=dict(time_s=np.array(times),joint_names=np.array(names),joint_position_rad=np.array(qs),
                   joint_velocity_rad_s=np.array(vs),body_paths=np.array(body_paths),
                   body_position_m=np.array(positions),body_quaternion_wxyz=np.array(quats),
                   commanded_joint_position_rad=np.array(commands),
                   contact_force_world_N=np.array(contacts))
            trace=out/'measured_state.npz'; np.savez_compressed(trace,**x)
            relative=Rotation.from_quat(x['body_quaternion_wxyz'][:,pi][:,[1,2,3,0]])
            up=relative.apply([0,0,1]); tilt=np.arccos(np.clip(up[:,2],-1,1))
            height=x['body_position_m'][:,pi,2]; contact=np.linalg.norm(x['contact_force_world_N'][:,foot_ids,0],axis=-1).sum(axis=1)
            robot_ids=[i for i,p in enumerate(body_paths) if p.startswith('/World/Robot/')]
            nonfoot_ids=[i for i in robot_ids if i not in foot_ids]
            desk_force=np.linalg.norm(x['contact_force_world_N'][:,robot_ids,1:],axis=-1).sum(axis=(1,2))
            nonfoot_floor=np.linalg.norm(x['contact_force_world_N'][:,nonfoot_ids,0],axis=-1).sum(axis=1)
            standing=bool(np.all(height>height[0]-.1) and np.max(tilt)<.35 and
                          np.mean(contact[len(times)//2:]>10)>.9 and
                          np.max(desk_force)<.05 and np.max(nonfoot_floor)<.05)
            report.update(status='STANDING_PROBE_PASS' if standing else 'STANDING_PROBE_FAIL',
                standing_probe_pass=standing,root_height_initial_m=float(height[0]),
                root_height_min_m=float(height.min()),root_height_terminal_m=float(height[-1]),
                maximum_tilt_rad=float(tilt.max()),terminal_floor_contact_N=float(contact[-1]),
                maximum_robot_desk_contact_N=float(desk_force.max()),
                maximum_nonfoot_floor_contact_N=float(nonfoot_floor.max()),
                actual_elbow_delta_rad=float(x['joint_position_rad'][-1,arm]-x['joint_position_rad'][0,arm]),
                trace_sha256=sha(trace),physics_frames=round(a.seconds*240),measured_frames=len(times),
                object_and_root_runtime_pose_commands=0,
                scope_limit='Free-base standing/actuation only; not locomotion,manipulation,source alignment or task/persona/physical certification')
            save()
            # Geometry baseline plus actual recorded world matrices form replay.
            stage.Flatten().Export(str(out/'asset_scene.usdc'))
            report['asset_scene_sha256']=sha(out/'asset_scene.usdc')
            omni.timeline.get_timeline_interface().stop()
            for _ in range(2):app.update()
            for prim in list(stage.Traverse()):
                if prim.IsA(UsdPhysics.Joint):prim.SetActive(False)
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
                if prim.HasAPI(UsdPhysics.ArticulationRootAPI):prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            scenes[0].SetActive(False); ops={}
            for path in body_paths:
                xf=UsdGeom.Xformable(stage.GetPrimAtPath(path));xf.ClearXformOpOrder();xf.SetResetXformStack(True);ops[path]=xf.AddTransformOp(opSuffix='measured_probe_replay')
            camera=UsdGeom.Camera.Define(stage,'/World/Cameras/MobileProbe')
            camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(2.1,-2.7,1.7),Gf.Vec3d(0,-.3,.75),Gf.Vec3d(0,0,1)).GetInverse())
            camera.CreateFocalLengthAttr(24.)
            import omni.replicator.core as rep
            from PIL import Image,ImageDraw,ImageFont
            import imageio_ffmpeg
            product=rep.create.render_product(str(camera.GetPath()),(960,720));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
            video=out/'measured_replay.mp4';indices=list(range(0,len(times),4));font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
            with (out/'ffmpeg.log').open('w') as log:
                ff=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','960x720','-r','15','-i','-','-an','-c:v','libx264','-crf','20','-pix_fmt','yuv420p',str(video)],stdin=subprocess.PIPE,stderr=log)
                for i in indices:
                    for j,path in enumerate(body_paths):
                        T=np.eye(4);T[:3,:3]=Rotation.from_quat(x['body_quaternion_wxyz'][i,j][[1,2,3,0]]).as_matrix();T[:3,3]=x['body_position_m'][i,j];ops[path].Set(Gf.Matrix4d(T.T.tolist()))
                    rep.orchestrator.step(rt_subframes=4,delta_time=0.,pause_timeline=True)
                    frame=Image.fromarray(np.asarray(rgb.get_data(),dtype=np.uint8)[...,:3]);draw=ImageDraw.Draw(frame)
                    draw.rectangle((0,0,960,68),fill=(16,20,27));draw.text((12,8),f"Complete G1 free-base engineering | actual t={times[i]:.3f}s | {report['status']}",font=font,fill='white')
                    draw.text((12,37),'NOT TASK / SOURCE / PERSONA ACCEPTANCE | no runtime root commands',font=font,fill=(255,195,110));ff.stdin.write(frame.tobytes())
                ff.stdin.close();assert ff.wait()==0
            report.update(video_sha256=sha(video),video_frames=len(indices),video_fps=15,
                          replay_sample_indices=indices,original_scene_file_unchanged=sha(scene)==report['original_scene_sha256'])
            policy_camera='/World/Robot/torso_link/PolicyCamera'
            if stage.GetPrimAtPath(policy_camera):
                product2=rep.create.render_product(policy_camera,(640,480))
                sensor=rep.AnnotatorRegistry.get_annotator('rgb');sensor.attach([product2])
                previews=[]
                for label,i in [('initial',0),('terminal',len(times)-1)]:
                    for j,path in enumerate(body_paths):
                        T=np.eye(4);T[:3,:3]=Rotation.from_quat(x['body_quaternion_wxyz'][i,j][[1,2,3,0]]).as_matrix();T[:3,3]=x['body_position_m'][i,j]
                        ops[path].Set(Gf.Matrix4d(T.T.tolist()))
                    rep.orchestrator.step(rt_subframes=4,delta_time=0.,pause_timeline=True)
                    path=out/('policy_camera_'+label+'.png')
                    Image.fromarray(np.asarray(sensor.get_data(),dtype=np.uint8)[...,:3]).save(path)
                    previews.append({'file':path.name,'sha256':sha(path),'measured_time_s':times[i],
                                     'camera_world_matrix':np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(policy_camera))).tolist()})
                report['policy_camera_previews']={'camera':policy_camera,'frames':previews,
                    'scope':'Robot-mounted camera on actual measured-state replay; not a live policy episode'}
            assert report['original_scene_file_unchanged'];save()
            return 0 if standing else 1
        except BaseException:
            report.update(status='ENGINEERING_ERROR',error=traceback.format_exc());save();raise
        finally:app.close()


if __name__=='__main__':raise SystemExit(main())
