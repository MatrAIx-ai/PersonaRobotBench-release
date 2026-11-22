"""Render saved measured material/robot states; never resimulate or score."""
import argparse,hashlib,json,os,subprocess,traceback
from pathlib import Path
import numpy as np
import osqp
from components_material_registry import SPREAD_CLIPS

p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
p.add_argument('--frames',type=int,default=180);p.add_argument('--fps',type=float,default=10);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
meta=json.loads((a.run/'scene.json').read_text());result=json.loads((a.run/'result.json').read_text())
# NpzFile decompresses a member on every access. Load each measured array once
# so frame-by-frame rendering does not repeatedly inflate the full trajectory.
with np.load(a.run/'trace.npz',allow_pickle=False) as archive:
    trace={name:archive[name] for name in archive.files}
times=trace['times'];indices=np.unique(np.linspace(0,len(times)-1,min(a.frames,len(times))).astype(int))
from isaacsim import SimulationApp
gpu=int(os.getenv('ISAAC_GPU_INDEX','0'))
physics_gpu=int(os.getenv('ISAAC_PHYSICS_GPU_INDEX',str(gpu)))
extra_args=json.loads(os.getenv('PRB_ISAAC_EXTRA_ARGS_JSON','[]'))
if not isinstance(extra_args,list) or not all(isinstance(x,str) for x in extra_args):
    raise ValueError('PRB_ISAAC_EXTRA_ARGS_JSON must be a JSON array of strings')
app=SimulationApp(dict(headless=True,width=960,height=720,renderer='RaytracedLighting',active_gpu=gpu,physics_gpu=physics_gpu,
    multi_gpu=False,limit_cpu_threads=4,create_new_stage=False,
    extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false',*extra_args]))
process=None
try:
    import omni.usd,omni.replicator.core as rep
    from pxr import Gf,UsdGeom,UsdPhysics
    from PIL import Image,ImageDraw
    from interaction_geometry import joint_graph,forward_kinematics,author_pose
    ctx=omni.usd.get_context();ctx.open_stage(str((a.run/'initial.usda').resolve()))
    for _ in range(15):app.update()
    stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
    # Only the recorded states below are rendered. No timeline physics is run.
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
    robot_is_g1=meta['embodiment'].startswith('G1')
    graph=joint_graph(stage) if robot_is_g1 else None
    camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'))
    center=np.array([*meta['surface_center_m'],meta['surface_z_m']+.03]);eye=center+[.47,-.55,.42]
    camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*center),Gf.Vec3d(0,0,1)).GetInverse())
    camera.GetFocalLengthAttr().Set(30.)
    product=rep.create.render_product('/World/Camera',(960,720));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
    error=(a.out/'encoder.log').open('w');process=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','960x720','-r',str(a.fps),'-i','-','-an','-c:v','libx264','-threads','2','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(a.out/'replay.mp4')],stdin=subprocess.PIPE,stderr=error)
    shots=[];selected=set(np.linspace(0,len(indices)-1,12).astype(int))
    for n,i in enumerate(indices):
        if robot_is_g1:author_pose(stage,forward_kinematics(*graph,dict(zip(trace['joint_names'].tolist(),trace['joint_positions'][i]))))
        prim=stage.GetPrimAtPath('/World/Tool');prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*map(float,trace['tool_positions'][i])))
        q=trace['tool_quaternions'][i];prim.GetAttribute('xformOp:orient').Set(Gf.Quatf(float(q[0]),Gf.Vec3f(*map(float,q[1:]))))
        if meta['clip'] in SPREAD_CLIPS:
            UsdGeom.Points(stage.GetPrimAtPath('/World/MaterialParticles')).GetPointsAttr().Set([Gf.Vec3f(*map(float,q)) for q in trace['positions'][i]])
        else:
            if 'dirt_quaternions' not in trace:raise ValueError('Measured dirt orientations are required for an exact-state replay')
            for path,position,q in zip(meta['dirt_state_order'],trace['positions'][i],trace['dirt_quaternions'][i]):
                prim=stage.GetPrimAtPath(path);prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*map(float,position)))
                prim.GetAttribute('xformOp:orient').Set(Gf.Quatf(float(q[0]),Gf.Vec3f(*map(float,q[1:]))))
        if 'retainer_positions' in trace:
            prim=stage.GetPrimAtPath('/World/Retainer/cup');prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*map(float,trace['retainer_positions'][i])))
            q=trace['retainer_quaternions'][i];prim.GetAttribute('xformOp:orient').Set(Gf.Quatf(float(q[0]),Gf.Vec3f(*map(float,q[1:]))))
        rep.orchestrator.step(rt_subframes=4 if n==0 else 2,delta_time=0.)
        array=np.asarray(rgb.get_data(),dtype=np.uint8)[:,:,:3];assert array.shape==(720,960,3) and array.std()>8
        image=Image.fromarray(array);draw=ImageDraw.Draw(image);draw.rectangle((0,0,960,62),fill=(12,20,28))
        draw.text((12,8),f"Clip {meta['clip']} | measured PhysX states | {result['parameters']['mode']} | t={times[i]:.2f}s",fill='white')
        draw.text((12,28),meta['embodiment']+' | mounted tool; authored material approximation',fill='white')
        draw.text((12,46),str(trace['labels'][i])+' | task '+result.get('task',{}).get('outcome','NOT_EVALUABLE'),fill='white')
        process.stdin.write(np.asarray(image).tobytes())
        if n in selected:image.save(a.out/f'frame_{n:04d}.png');shots.append(image.copy())
    process.stdin.close();assert process.wait(timeout=30)==0;process=None;error.close()
    sheet=Image.new('RGB',(960,180*((len(shots)+3)//4)),(15,20,25))
    for i,im in enumerate(shots):sheet.paste(im.resize((240,180)),((i%4)*240,(i//4)*180))
    sheet.save(a.out/'contact_sheet.jpg');shots[-1].save(a.out/'final.png')
    (a.out/'render_manifest.json').write_text(json.dumps(dict(status='PASS',scope='Measured-state replay; no scoring or new physics',
        report_sha256=hashlib.sha256((a.run/'result.json').read_bytes()).hexdigest(),
        source_trace_sha256=hashlib.sha256((a.run/'trace.npz').read_bytes()).hexdigest(),frames=len(indices),fps=a.fps,
        source_duration_s=float(times[-1]-times[0]),video_sha256=hashlib.sha256((a.out/'replay.mp4').read_bytes()).hexdigest()),indent=2))
except BaseException:
    (a.out/'error.txt').write_text(traceback.format_exc())
    traceback.print_exc()
finally:
    if process and process.poll() is None:process.terminate();process.wait(timeout=10)
    app.close()
