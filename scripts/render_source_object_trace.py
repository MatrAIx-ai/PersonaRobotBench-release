"""CS01 render of measured object traces and unchanged native robot keyframes."""
import argparse,hashlib,json,os,subprocess
from pathlib import Path
import numpy as np
import imageio_ffmpeg,osqp
p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,required=True);p.add_argument('--validation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--stride',type=int,default=4);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
case=json.loads((a.scene.parent/'case.json').read_text());source=np.load(case['motion_path']);trace=json.loads((a.validation/'object_trace.json').read_text());report=json.loads((a.validation/'validation.json').read_text());times=np.array([f['t'] for f in trace['frames']]);assert np.array_equal(times,source['target_times_seconds']);assert hashlib.sha256(Path(case['motion_path']).read_bytes()).hexdigest()==case['motion_sha256']
from isaacsim import SimulationApp
gpu=int(os.getenv('ISAAC_GPU_INDEX','7'));app=SimulationApp(dict(headless=True,width=960,height=540,renderer='RaytracedLighting',multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,create_new_stage=False,limit_cpu_threads=8,extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false']))
try:
 import omni.usd,omni.replicator.core as rep
 from pxr import Usd,UsdGeom,UsdPhysics,Gf
 from PIL import Image,ImageDraw,ImageFont
 ctx=omni.usd.get_context();ctx.open_stage(str(a.scene));stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
 if stage.GetPrimAtPath('/World/Physics'):stage.GetPrimAtPath('/World/Physics').SetActive(False)
 for prim in list(stage.Traverse()):
  if prim.IsA(UsdPhysics.Joint):prim.SetActive(False)
  if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
 actors=[]
 for actor in case['actors']:
  for k,name in enumerate(source[actor+'_link_names'].tolist()):
   xf=UsdGeom.Xformable(stage.GetPrimAtPath(case['actor_prim_paths'][actor][name]));xf.ClearXformOpOrder();xf.SetResetXformStack(True);actors.append((actor,k,xf.AddTranslateOp(),xf.AddOrientOp()))
 props=[]
 for path in trace['paths']:
  xf=UsdGeom.Xformable(stage.GetPrimAtPath(path));xf.ClearXformOpOrder();xf.SetResetXformStack(True);props.append((xf.AddTranslateOp(),xf.AddOrientOp()))
 camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'))
 names=source['g1_link_names'].tolist();pelvis=source['g1_positions_m'][0,names.index('pelvis')];supports=case['object_scene_spec'].get('supports',{});support=supports.get('board',supports.get('destination'));center=np.asarray(support['center'] if support else np.mean(trace['frames'][0]['positions_m'],axis=0));direction=center-pelvis;direction[2]=0
 if np.linalg.norm(direction)<1e-6:direction=np.array([0.,1.,0.])
 direction/=np.linalg.norm(direction);side=np.cross(direction,[0,0,1]);target=(center+pelvis)/2;target[2]=.93;eye=target+direction*2.5+side*.5+np.array([0,0,.8]);camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse())
 camera.GetFocalLengthAttr().Set(22);camera.GetClippingRangeAttr().Set(Gf.Vec2f(.01,100));product=rep.create.render_product('/World/Camera',(960,540));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
 try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
 except OSError:font=ImageFont.load_default()
 indices=sorted(set(range(0,len(times),a.stride))|{len(times)-1});concat=[]
 def setpose(t,q,pos,quat):t.Set(Gf.Vec3d(*map(float,pos)));q.Set(Gf.Quatf(float(quat[0]),Gf.Vec3f(*map(float,quat[1:]))))
 for j,i in enumerate(indices):
  for actor,k,t,q in actors:setpose(t,q,source[actor+'_positions_m'][i,k],source[actor+'_quaternions_wxyz'][i,k])
  for k,(t,q) in enumerate(props):setpose(t,q,trace['frames'][i]['positions_m'][k],trace['frames'][i]['quaternions_wxyz'][k])
  for _ in range(2):rep.orchestrator.step(rt_subframes=2,delta_time=0.)
  picture=Image.fromarray(np.asarray(rgb.get_data(),dtype=np.uint8)[:,:,:3]);draw=ImageDraw.Draw(picture);draw.rectangle((0,0,960,52),fill=(15,20,25));draw.text((10,5),f"Clip {case['number']} | original motion + measured object physics | t={times[i]:.6f}s",font=font,fill='white');draw.text((10,28),'Scene-specific contact replay | '+report['object_condition_diagnostic']['task_outcome']+' | not autonomous policy validation',font=font,fill=(255,190,100));filename=f'frame_{i:04d}.png';picture.save(a.output/filename);concat.extend([f"file '{filename}'",'option framerate 1000000'])
  if j+1<len(indices):concat.append('duration '+format((round(float(times[indices[j+1]])*1e6)-round(float(times[i])*1e6))/1e6,'.6f'))
  print('RENDER',i,flush=True)
 concat.extend([f"file 'frame_{indices[-1]:04d}.png'",'option framerate 1000000']);(a.output/'frames.ffconcat').write_text('\n'.join(concat));subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','concat','-safe','0','-i',str(a.output/'frames.ffconcat'),'-fps_mode','vfr','-enc_time_base','1:1000000','-c:v','libx264','-pix_fmt','yuv420p','-video_track_timescale','1000000','-movflags','+faststart',str(a.output/'source_physics_review.mp4')],check=True)
 (a.output/'render_provenance.json').write_text(json.dumps({'source_hash':case['motion_sha256'],'object_trace_sha256':hashlib.sha256((a.validation/'object_trace.json').read_bytes()).hexdigest(),'native_frames':indices,'sampling':'Original native timestamps, VFR MP4; measured objects only; no physics rerun','source_motion_unchanged':True},indent=2))
finally:app.close()
