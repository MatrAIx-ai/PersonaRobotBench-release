"""Private measured-state visualization, never a physics rerun or G1 claim."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import imageio_ffmpeg,osqp

p=argparse.ArgumentParser();p.add_argument('--measurement',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);p.add_argument('--stride',type=int,default=3)
a=p.parse_args();assert 1<=a.stride<=6;a.output.mkdir(parents=True,exist_ok=False)
renderer_bytes=Path(__file__).read_bytes()
(a.output/'renderer_snapshot.py').write_bytes(renderer_bytes)
m=json.loads(a.measurement.read_text());folder=a.measurement.parent
assert m['status']=='MEASURED_PHYSICAL_CONTACT_REPLAY' and not m['original_source_motion_or_timestamps_modified']
scene=folder/'private_physical_initial.usdc';trace=folder/'private_measured_trace.npz'
assert hashlib.sha256(scene.read_bytes()).hexdigest()==m['initial_physical_scene_sha256']
assert hashlib.sha256(trace.read_bytes()).hexdigest()==m['measured_trace_sha256']
with np.load(trace,allow_pickle=False) as z:x={k:z[k].copy() for k in z.files}
native=np.r_[0.,x['finger_readback_times_seconds']];names=x['finger_joint_names'].tolist()
assert np.all(np.diff(native)>0)
from isaacsim import SimulationApp
gpu=int(os.getenv('ISAAC_GPU_INDEX','3'))
app=SimulationApp(dict(headless=True,width=800,height=600,renderer='RaytracedLighting',multi_gpu=False,
    active_gpu=gpu,physics_gpu=gpu,create_new_stage=False,limit_cpu_threads=6,
    extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']))
try:
    import omni.usd,omni.timeline,omni.replicator.core as rep
    from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Gf
    from PIL import Image,ImageDraw,ImageFont
    ctx=omni.usd.get_context();ctx.open_stage(str(scene))
    for _ in range(4):app.update()
    omni.timeline.get_timeline_interface().pause();stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
    cache=UsdGeom.XformCache();palms=['/World/'+s+'/'+s+'_hand_C_MC' for s in ['left','right']]
    initial={path:np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T for path in palms}
    joints=[];q0={}
    def matrix(position,quaternion):
        out=np.eye(4);out[:3,3]=position;out[:3,:3]=Rotation.from_quat(np.asarray(quaternion)[[1,2,3,0]]).as_matrix();return out
    for prim in list(stage.Traverse()):
        if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName() in names:
            j=UsdPhysics.RevoluteJoint(prim);assert j.GetAxisAttr().Get()=='Z'
            assert np.linalg.norm(j.GetLocalPos1Attr().Get())<1e-8
            qq=j.GetLocalRot0Attr().Get();qq=np.r_[qq.GetReal(),qq.GetImaginary()]
            joints.append((prim.GetName(),str(j.GetBody0Rel().GetTargets()[0]),str(j.GetBody1Rel().GetTargets()[0]),matrix(j.GetLocalPos0Attr().Get(),qq)))
            q0[prim.GetName()]=np.deg2rad(PhysxSchema.JointStateAPI(prim,UsdPhysics.Tokens.angular).GetPositionAttr().Get())
        if prim.IsA(UsdPhysics.Joint):prim.SetActive(False)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    physics=stage.GetPrimAtPath('/World/Physics')
    if physics:physics.SetActive(False)
    assert set(q0)==set(names) and len(joints)==44
    q_native=np.vstack([[q0[n] for n in names],x['executed_finger_joint_positions_rad_native']])
    paths=palms+[j[2] for j in joints]+['/World/object/'+str(n) for n in x['object_names']]
    ops={}
    for path in paths:
        xf=UsdGeom.Xformable(stage.GetPrimAtPath(path));xf.ClearXformOpOrder();xf.SetResetXformStack(True)
        ops[path]=xf.AddTransformOp(opSuffix='measured_review')
    def sampled(position,quaternion,t):
        if t<=x['time'][0]:return matrix(position[0],quaternion[0])
        i=min(len(x['time'])-2,max(0,int(np.searchsorted(x['time'],t))-1))
        u=float(np.clip((t-x['time'][i])/(x['time'][i+1]-x['time'][i]),0,1))
        q=Slerp([0,1],Rotation.from_quat(quaternion[i:i+2][:,[1,2,3,0]]))([u]).as_quat()[0]
        return matrix((1-u)*position[i]+u*position[i+1],q[[3,0,1,2]])
    target=np.median(x['position'].reshape(-1,3),axis=0);target[2]=1.02;eye=target+np.array([1.5,-1.9,1.1])
    camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'))
    camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float,eye)),Gf.Vec3d(*map(float,target)),Gf.Vec3d(0,0,1)).GetInverse());camera.GetFocalLengthAttr().Set(26)
    product=rep.create.render_product('/World/Camera',(800,600));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
    indices=sorted(set(range(0,len(native),a.stride))|{len(native)-1});concat=[]
    for count,i in enumerate(indices):
        t=float(native[i]);poses={path:(initial[path] if i==0 else sampled(x['hand_palm_position'][:,h],x['hand_palm_quaternion_wxyz'][:,h],t)) for h,path in enumerate(palms)}
        values=dict(zip(names,q_native[i]));remaining=list(joints)
        while remaining:
            ready=[j for j in remaining if j[1] in poses];assert ready,'Disconnected hand FK'
            for name,parent,child,zero in ready:
                r=np.eye(4);r[:3,:3]=Rotation.from_rotvec([0,0,values[name]]).as_matrix();poses[child]=poses[parent]@zero@r
            remaining=[j for j in remaining if j not in ready]
        for j,name in enumerate(x['object_names']):poses['/World/object/'+str(name)]=sampled(x['position'][:,j],x['quaternion_wxyz'][:,j],t)
        for path,pose in poses.items():ops[path].Set(Gf.Matrix4d(pose.T.tolist()))
        rep.orchestrator.step(rt_subframes=2,delta_time=0.,pause_timeline=True)
        picture=Image.fromarray(np.asarray(rgb.get_data(),dtype=np.uint8)[...,:3]);draw=ImageDraw.Draw(picture)
        control='held' if m['control']=='HELD_INITIAL_HANDS' else 'source'
        draw.rectangle((0,0,800,68),fill=(15,20,26));draw.text((10,5),f"ID {m['id']} | {m['sample_id']} | {control} | t={t:.3f}s",font=font,fill='white')
        draw.text((10,27),'Recorded object + palm states; measured native finger FK; physics disabled for video',font=font,fill='white')
        draw.text((10,48),'Hand/object component only | full G1, source-persona and Astra NOT validated',font=font,fill=(255,190,100))
        name=f'frame_{i:05d}.png';picture.save(a.output/name);concat.extend([f"file '{name}'",'option framerate 1000000'])
        if count+1<len(indices):concat.append(f'duration {native[indices[count+1]]-t:.9f}')
        if count%40==0:print('RENDER_MEASURED',m['id'],i,len(native),flush=True)
    (a.output/'frames.ffconcat').write_text('\n'.join(concat))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','concat','-safe','0','-i',str(a.output/'frames.ffconcat'),'-fps_mode','vfr','-enc_time_base','1:1000000','-c:v','libx264','-pix_fmt','yuv420p','-video_track_timescale','1000000','-movflags','+faststart',str(a.output/'measured_review.mp4')],check=True)
    (a.output/'render_provenance.json').write_text(json.dumps(dict(status='RENDERED_MEASURED_HAND_OBJECT_REVIEW',id=m['id'],
        renderer_sha256=hashlib.sha256(renderer_bytes).hexdigest(),
        measured_report_sha256=hashlib.sha256(a.measurement.read_bytes()).hexdigest(),trace_sha256=m['measured_trace_sha256'],
        sampled_native_frame_indices=indices,initial_hands='Hash-bound reset stage with verified initial physical readback',
        later_hand_states='Actual palm readbacks plus actual native joint-angle readbacks, not commanded finger targets',
        object_states='Actual recorded physical body poses; visualization interpolation only',physics_rerun=False,
        source_arrays_or_timestamps_modified=False,full_G1_or_persona_or_astra_success_claim=False),indent=2))
finally:app.close()
