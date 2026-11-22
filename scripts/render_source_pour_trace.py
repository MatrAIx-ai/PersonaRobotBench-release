"""Render recorded physics and immutable source poses; never executes control."""
import argparse,json,os,subprocess,traceback
import imageio_ffmpeg
from pathlib import Path
import numpy as np
import osqp
p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,required=True);p.add_argument('--validation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--stride',type=int,default=4);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
case=json.loads((a.scene.parent/'case.json').read_text());source=np.load(case['motion_path']);trace=np.load(a.validation/'water_trace.npz');report=json.loads((a.validation/'validation.json').read_text())
assert np.array_equal(source['target_times_seconds'],trace['time'])
from isaacsim import SimulationApp
gpu=int(os.getenv('ISAAC_GPU_INDEX','4'));app=SimulationApp(dict(headless=True,width=960,height=540,renderer='RaytracedLighting',multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,create_new_stage=False,limit_cpu_threads=8,extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false']))
try:
 import omni.usd,omni.replicator.core as rep
 from pxr import Usd,UsdGeom,UsdPhysics,Gf
 from PIL import Image,ImageDraw,ImageFont
 from pour_water_scoring import quantities
 ctx=omni.usd.get_context();ctx.open_stage(str(a.scene));stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
 for path in ['/World/Physics','/World/MaterialSystem']:
  if stage.GetPrimAtPath(path):stage.GetPrimAtPath(path).SetActive(False)
 for prim in list(stage.Traverse()):
  if prim.IsA(UsdPhysics.Joint):prim.SetActive(False)
  if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
 actors=[]
 for actor in case['actors']:
  for k,name in enumerate(source[actor+'_link_names'].tolist()):
   xf=UsdGeom.Xformable(stage.GetPrimAtPath(case['actor_prim_paths'][actor][name]));xf.ClearXformOpOrder();xf.SetResetXformStack(True);t=xf.AddTranslateOp();q=xf.AddOrientOp();actors.append((actor,k,t,q))
 props=[]
 for name,prefix in [('pitcher','pitcher'),('receiving_cup','cup')]:
  xf=UsdGeom.Xformable(stage.GetPrimAtPath('/World/SourceSceneCandidate/Objects/'+name));xf.ClearXformOpOrder();props.append((prefix,xf.AddTranslateOp(),xf.AddOrientOp()))
 particles=UsdGeom.Points(stage.GetPrimAtPath('/World/MaterialParticles'))
 for schema in list(particles.GetPrim().GetAppliedSchemas()):
  if 'Particle' in schema:particles.GetPrim().RemoveAppliedSchema(schema)
 particles.GetWidthsAttr().Set([case['fit_parameters']['particle_rest_offset']*2]*case['water_measurement']['particle_count'])
 framing=np.r_[source['right_positions_m'][:,0],trace['pitcher_position']+np.array([0,0,case['fit_parameters']['height']/2]),trace['cup_position']]
 center=(framing.min(0)+framing.max(0))/2;span=float(np.max(np.ptp(framing,axis=0)));direction=np.array([-.72,.65,.28]);direction/=np.linalg.norm(direction);eye=center+direction*max(1.6,span*2.2);cam=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'))
 cam.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*center),Gf.Vec3d(0,0,1)).GetInverse());cam.GetFocalLengthAttr().Set(27);cam.GetClippingRangeAttr().Set(Gf.Vec2f(.01,100))
 product=rep.create.render_product('/World/Camera',(960,540));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
 try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
 except OSError:font=ImageFont.load_default()
 indices=sorted(set(list(range(0,len(trace['time']),a.stride))+[len(trace['time'])-1]));concat=[]
 for j,i in enumerate(indices):
  def setpose(t,q,pos,quat):t.Set(Gf.Vec3d(*map(float,pos)));q.Set(Gf.Quatf(float(quat[0]),Gf.Vec3f(*map(float,quat[1:]))))
  for actor,k,t,q in actors:setpose(t,q,source[actor+'_positions_m'][i,k],source[actor+'_quaternions_wxyz'][i,k])
  for prefix,t,q in props:setpose(t,q,trace[prefix+'_position'][i],trace[prefix+'_quaternion_wxyz'][i])
  particles.GetPointsAttr().Set([Gf.Vec3f(*map(float,v)) for v in trace['particle_positions'][i]])
  for _ in range(2):rep.orchestrator.step(rt_subframes=2,delta_time=0.)
  image=Image.fromarray(np.asarray(rgb.get_data(),dtype=np.uint8)[:,:,:3]);draw=ImageDraw.Draw(image);draw.rectangle((0,0,960,54),fill=(15,20,25))
  draw.text((10,5),f"Clip {case['number']} | source motion + measured physics | t={trace['time'][i]:.6f}s",font=font,fill='white')
  draw.text((10,29),'Scene candidate only | original keyframes unchanged | '+str(report['object_condition_diagnostic']['task_outcome']),font=font,fill=(255,190,100))
  v=quantities(trace['particle_positions'][i],{'pitcher':(trace['pitcher_position'][i],trace['pitcher_quaternion_wxyz'][i]),'receiving_cup':(trace['cup_position'][i],trace['cup_quaternion_wxyz'][i])},case['water_measurement'])
  draw.rectangle((0,512,960,540),fill=(15,20,25));draw.text((10,517),f"Cup {v['receiving_cup']:.1f} ml | Jug {v['pitcher']:.1f} ml | Outside vessels {v['spill_volume']:.1f} ml",font=font,fill='white')
  filename=f'frame_{i:04d}.png';image.save(a.output/filename);concat.extend([f"file '{filename}'",'option framerate 1000000'])
  if j+1<len(indices):
   delta_us=int(round(float(trace['time'][indices[j+1]])*1e6))-int(round(float(trace['time'][i])*1e6));concat.append(f"duration {delta_us/1e6:.6f}")
  print('RENDER',i,flush=True)
 concat.extend([f"file 'frame_{indices[-1]:04d}.png'",'option framerate 1000000']);(a.output/'frames.ffconcat').write_text('\n'.join(concat))
 subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','concat','-safe','0','-i',str(a.output/'frames.ffconcat'),'-fps_mode','vfr','-enc_time_base','1:1000000','-c:v','libx264','-pix_fmt','yuv420p','-video_track_timescale','1000000','-movflags','+faststart',str(a.output/'source_physics_review.mp4')],check=True)
 (a.output/'render_provenance.json').write_text(json.dumps({'source_hash':case['motion_sha256'],'trace':str(a.validation/'water_trace.npz'),'native_frames':indices,'sampling':'subset of original timestamps, VFR video; no motion optimization','video_only_replay':True},indent=2))
except Exception:
 (a.output/'render_error.txt').write_text(traceback.format_exc());raise
finally:app.close()
