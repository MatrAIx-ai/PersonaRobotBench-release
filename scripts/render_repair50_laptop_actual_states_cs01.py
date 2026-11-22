"""Render recorded actual full-hand/object states; physics stays disabled."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import imageio_ffmpeg,osqp
p=argparse.ArgumentParser();p.add_argument('--measurement',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--stride',type=int,default=3);a=p.parse_args();assert 1<=a.stride<=6;a.output.mkdir(parents=True,exist_ok=False)
m=json.loads(a.measurement.read_text());folder=a.measurement.parent;scene=folder/'private_physical_initial.usdc';trace=folder/'private_measured_trace.npz';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert m['status']=='MEASURED_PHYSICAL_CONTACT_REPLAY' and sha(scene)==m['initial_physical_scene_sha256'] and sha(trace)==m['measured_trace_sha256']
with np.load(trace,allow_pickle=False) as z:x={k:z[k].copy() for k in z.files}
assert 'all_hand_position_m' in x and len(x['all_hand_body_paths'])==46
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,width=960,height=720,renderer='RaytracedLighting',multi_gpu=False,active_gpu=int(os.getenv('ISAAC_GPU_INDEX','1')),physics_gpu=int(os.getenv('ISAAC_GPU_INDEX','1')),create_new_stage=False,limit_cpu_threads=6,extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']))
try:
 import omni.usd,omni.timeline,omni.replicator.core as rep
 from pxr import Usd,UsdGeom,UsdPhysics,Gf
 from PIL import Image,ImageDraw,ImageFont
 ctx=omni.usd.get_context();ctx.open_stage(str(scene))
 for _ in range(4):app.update()
 omni.timeline.get_timeline_interface().pause();stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer());cache=UsdGeom.XformCache()
 paths=x['all_hand_body_paths'].tolist()+['/World/object/'+n for n in x['object_names'].tolist()]
 initial={path:np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T.copy() for path in paths}
 for prim in list(stage.Traverse()):
  if prim.IsA(UsdPhysics.Joint):prim.SetActive(False)
  if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
  if prim.HasAPI(UsdPhysics.ArticulationRootAPI):prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
 physics=stage.GetPrimAtPath('/World/Physics')
 if physics:physics.SetActive(False)
 ops={}
 for path in paths:
  xf=UsdGeom.Xformable(stage.GetPrimAtPath(path));xf.ClearXformOpOrder();xf.SetResetXformStack(True);ops[path]=xf.AddTransformOp(opSuffix='actual_recorded_state_review')
 target=np.median(x['position'][:min(100,len(x['time']))].reshape(-1,3),axis=0);target[2]=1.0;eye=target+np.array([.95,-1.15,.7]);camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'));camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float,eye)),Gf.Vec3d(*map(float,target)),Gf.Vec3d(0,0,1)).GetInverse());camera.GetFocalLengthAttr().Set(28)
 product=rep.create.render_product('/World/Camera',(960,720));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product]);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
 native=np.r_[0.,x['finger_readback_times_seconds']];indices=sorted(set(range(0,len(native),a.stride))|{len(native)-1});concat=[];top=x['object_names'].tolist().index('top')
 def pose(position,q):
  out=np.eye(4);out[:3,3]=position;out[:3,:3]=Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).as_matrix();return out
 for count,i in enumerate(indices):
  t=float(native[i]);k=min(len(x['time'])-1,int(np.argmin(abs(x['time']-t))))
  if i==0:poses=initial
  else:
   assert abs(x['time'][k]-t)<1e-8
   poses={path:pose(x['all_hand_position_m'][k,j],x['all_hand_quaternion_wxyz'][k,j]) for j,path in enumerate(x['all_hand_body_paths'].tolist())}
   poses.update({'/World/object/'+name:pose(x['position'][k,j],x['quaternion_wxyz'][k,j]) for j,name in enumerate(x['object_names'].tolist())})
  for path,matrix in poses.items():ops[path].Set(Gf.Matrix4d(matrix.T.tolist()))
  rep.orchestrator.step(rt_subframes=2,delta_time=0.,pause_timeline=True);picture=Image.fromarray(np.asarray(rgb.get_data(),dtype=np.uint8)[...,:3]);draw=ImageDraw.Draw(picture)
  control='held negative' if m['control']=='HELD_INITIAL_HANDS' else ('contact ablation negative' if 'ABLATION' in m['control'] else 'source motion')
  angle=float(np.rad2deg(x['hinge_angle_rad'][k]));force=float(x['hand_force'][k,top].sum());contact=force>=.05
  draw.rectangle((0,0,960,85),fill=(15,20,26));draw.text((12,5),f'454 | {control} | actual recorded body states | t={t:.2f}s',font=font,fill='white');draw.text((12,30),f'Lid angle: {angle:.1f} deg / 60 deg task excursion | lid hand contact: {force:.3f} N',font=font,fill=(130,240,170) if contact else (255,195,115));draw.text((12,55),'Original motion/clock unchanged | all46 hand bodies measured | not policy/persona validation',font=font,fill='white')
  draw.rectangle((20,670,600,690),fill=(35,40,50));draw.rectangle((20,670,20+min(580,max(0,angle/180*580)),690),fill=(90,180,240));draw.line((20+60/180*580,665,20+60/180*580,695),fill='white',width=3)
  name=f'frame_{i:05d}.png';picture.save(a.output/name);concat.extend([f"file '{name}'",'option framerate 1000000'])
  if count+1<len(indices):concat.append(f'duration {native[indices[count+1]]-t:.9f}')
  if count%50==0:print('RENDER_ACTUAL',i,len(native),flush=True)
 (a.output/'frames.ffconcat').write_text('\n'.join(concat));subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','concat','-safe','0','-i',str(a.output/'frames.ffconcat'),'-fps_mode','vfr','-enc_time_base','1:1000000','-c:v','libx264','-pix_fmt','yuv420p','-video_track_timescale','1000000','-movflags','+faststart',str(a.output/'measured_review.mp4')],check=True)
 (a.output/'renderer_snapshot.py').write_bytes(Path(__file__).read_bytes());(a.output/'render_provenance.json').write_text(json.dumps(dict(status='RENDERED_ACTUAL_FULL_HAND_OBJECT_STATES',report_sha256=sha(a.measurement),trace_sha256=sha(trace),renderer_sha256=sha(Path(__file__)),video_sha256=sha(a.output/'measured_review.mp4'),hand_poses='Actual46 rigid body readbacks at native times; no FK or commanded finger pose substitution',object_poses='Actual measured object states',visualization_only=True,physics_rerun=False,source_arrays_or_timestamps_modified=False,frame_indices=indices),indent=2))
finally:app.close()
