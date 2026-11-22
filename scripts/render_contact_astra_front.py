"""RTX replay of measured PhysX states, for visual inspection only (no scoring)."""
import argparse,json,os,hashlib
from pathlib import Path
import numpy as np
from interaction_evidence import evidence_directory,read_record
import osqp
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--frames',type=int,default=16);p.add_argument('--video-fps',type=float,default=0.);p.add_argument('--output-root',default='outputs/contact_transfer');p.add_argument('--render-dir',required=True);p.add_argument('--camera-offset',type=float,nargs=3,default=[.95,-.75,.55]);a=p.parse_args()
source=evidence_directory(a.tag,a.output_root)
folder=Path(a.render_dir);folder.mkdir(parents=True,exist_ok=False)
report=read_record(source,'verification.json');trace=read_record(source,'trace.json')
scene=ROOT/(report.get('scene') or report['parameters']['scene'])/'initial.usda'
from isaacsim import SimulationApp
gpu=int(os.environ.get('ISAAC_GPU_INDEX','1'))
app=SimulationApp({'headless':True,'width':960,'height':720,'renderer':'RaytracedLighting','active_gpu':gpu,'physics_gpu':gpu,'multi_gpu':False,'limit_cpu_threads':8,'create_new_stage':False,'extra_args':['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']})
try:
    import omni.usd,omni.replicator.core as rep
    from pxr import UsdGeom,Gf
    from PIL import Image,ImageDraw
    from interaction_geometry import joint_graph,forward_kinematics,author_pose
    ctx=omni.usd.get_context();ctx.open_stage(str(scene))
    for _ in range(20):app.update()
    stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer());root,graph=joint_graph(stage)
    if report.get('robot_root_calibration'):root=np.array(report['robot_root_calibration'])@root
    camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'));camera.GetFocalLengthAttr().Set(28.)
    if report.get('scene'):
        spec=json.loads((scene.parent/'scene.json').read_text())
        selected_frames=trace[::max(1,len(trace)//16)] + [trace[-1]]
        points=np.array([obj['position'] for f in selected_frames for name,obj in f['objects'].items() if not name.startswith('crumb_')])
        if spec.get('headphone'):
            points=np.vstack([points,trace[0]['head']['position']])
        center=(points.min(0)+points.max(0))/2
        span=max(.8,float(np.linalg.norm(points.max(0)-points.min(0))))
        eye=center+root[:3,:3]@np.array(a.camera_offset)*span
    else:
        center=np.array(trace[0]['objects']['jar']['position'])+[0,0,.05]
        eye=center+root[:3,:3]@np.array([.65,-.45,.30])
    camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*center),Gf.Vec3d(0,0,1)).GetInverse())
    product=rep.create.render_product('/World/Camera',(960,720));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
    images=[];indices=np.linspace(0,len(trace)-1,a.frames).astype(int);manifest=[];writer=None
    if a.video_fps:
        import subprocess
        class VideoWriter:
            def __init__(self):
                self.error=(folder/'encoder.log').open('w')
                self.proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x720','-r',str(a.video_fps),'-i','-','-an','-c:v','libx264','-threads','2','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/'replay.mp4')],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=self.error)
                self.closed=False
            def append_data(self,array):
                self.proc.stdin.write(np.ascontiguousarray(array).tobytes())
            def close(self):
                if self.closed:return
                self.closed=True
                self.proc.stdin.close()
                code=self.proc.wait(timeout=60);self.error.close()
                if code:raise RuntimeError('Video encoder failed; see encoder.log')
        writer=VideoWriter()
        indices=np.searchsorted([f['t'] for f in trace],np.arange(trace[0]['t'],trace[-1]['t'],1/a.video_fps))
    thread=read_record(source,'thread.json') if (source/'thread.json').exists() or (source/'thread.json.gz').exists() else []
    selected=set(np.linspace(0,len(indices)-1,a.frames).astype(int))
    for sequence,idx in enumerate(indices):
        f=trace[idx];q=dict(zip(report['joint_names'],f['joint_positions_rad']));author_pose(stage,forward_kinematics(root,graph,q))
        for name,obj in f['objects'].items():
            prim=stage.GetPrimAtPath('/World/Objects/'+name)
            prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*obj['position']))
            w,x,y,z=obj['quaternion_wxyz'];prim.GetAttribute('xformOp:orient').Set(Gf.Quatf(w,Gf.Vec3f(x,y,z)))
        if f.get('head'):
            prim=stage.GetPrimAtPath('/World/HeadProxy')
            if prim and prim.GetAttribute('xformOp:translate'):
                prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*f['head']['position']))
        for _ in range(1 if a.video_fps and sequence else 2):rep.orchestrator.step(rt_subframes=2 if a.video_fps else 8,delta_time=0.)
        array=np.asarray(rgb.get_data(),dtype=np.uint8)[:,:,:3]
        if sequence==0:
            print('FRAME_DIAGNOSTIC',array.shape,float(array.std()),int(array.min()),int(array.max()),flush=True)
            Image.fromarray(array).save(folder/'first_capture.png')
        assert array.std()>8, 'Rendered frame lacks visual content'
        image=Image.fromarray(array);draw=ImageDraw.Draw(image);draw.rectangle((0,0,960,55),fill='black');draw.text((10,8),f"Measured PhysX replay | t={f['t']:.2f}s | no hand attachments",fill='white')
        if f.get('phase'):draw.text((10,28),f['phase'],fill='white')
        if thread:
            state=min(thread,key=lambda x:abs(x['t']-f['t']));draw.text((10,28),f"{state['phase']} | turns={state['angle_rad']/(2*np.pi):.3f} | axial travel={state['travel_m']*1000:.1f} mm | thread={state['engaged']}",fill='white')
        if writer:writer.append_data(np.array(image))
        if sequence in selected:
            dest=folder/f"frame_{idx:05d}.png";image.save(dest);images.append(image);manifest.append({'t':f['t'],'path':dest.name})
    if writer:writer.close()
    images[0].save(folder/'preview.gif',save_all=True,append_images=images[1:],duration=300,loop=0)
    sheet=Image.new('RGB',(960,180*((len(images)+3)//4)),(25,25,25))
    for i,im in enumerate(images):sheet.paste(im.resize((240,180)),((i%4)*240,(i//4)*180))
    sheet.save(folder/'contact_sheet.jpg');(folder/'render_manifest.json').write_text(json.dumps({'scope':'measured state replay only; no resimulation or score changes','frames':manifest,'camera_eye':eye.tolist(),'camera_target':center.tolist(),'camera_offset_robot_frame':a.camera_offset,'render_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'trace_sha256':hashlib.sha256((source/'trace.json').read_bytes()).hexdigest()},indent=2))
    print('TRACE_RENDER_PASS',a.tag,len(images),flush=True)
except BaseException:
    import traceback
    (folder/'render_error.txt').write_text(traceback.format_exc())
    print(traceback.format_exc(),flush=True)
    if 'writer' in globals() and writer:writer.close()
    raise
finally:app.close()
