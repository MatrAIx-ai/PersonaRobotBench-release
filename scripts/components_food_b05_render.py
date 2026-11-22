"""RTX replay of recorded food physics, never used to score or resimulate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np

from components_food_b05 import GROUPS, clip_group


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--report',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--frames',type=int,default=96);p.add_argument('--fps',type=int,default=8);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    report_path=a.report or a.run/'verification.json'
    trace=json.loads((a.run/'trace.json').read_text());report=json.loads(report_path.read_text())
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,width=960,height=720,renderer='RaytracedLighting',active_gpu=int(os.environ.get('ISAAC_GPU_INDEX','0')),physics_gpu=int(os.environ.get('ISAAC_GPU_INDEX','0')),multi_gpu=False,limit_cpu_threads=8,create_new_stage=False,
        extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']))
    proc=None
    try:
        import omni.usd,omni.replicator.core as rep
        from pxr import UsdGeom,UsdPhysics,Gf
        from scipy.spatial.transform import Rotation
        from PIL import Image,ImageDraw
        ctx=omni.usd.get_context();ctx.open_stage(str((a.run/'initial.usda').resolve()))
        for _ in range(8):app.update()
        stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
        group=GROUPS[clip_group(report['parameters']['clip'])]
        center=np.array([.7,.07,group['center_z']])
        robot_origin=np.array(UsdGeom.Xformable(stage.GetPrimAtPath('/World/ToolRobot/base')).GetLocalTransformation().ExtractTranslation())
        eye=center+group['eye']
        cam=UsdGeom.Camera.Define(stage,'/World/FoodReviewCamera');cam.CreateFocalLengthAttr(36.);cam.CreateHorizontalApertureAttr(36.)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.01,100.))
        cam.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*center),Gf.Vec3d(0,0,1)).GetInverse())
        product=rep.create.render_product(str(cam.GetPath()),(960,720));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
        proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x720','-r',str(a.fps),'-i','-','-an','-c:v','libx264','-threads','2','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(a.out/'replay.mp4')],stdin=subprocess.PIPE)
        indices=np.linspace(0,len(trace)-1,a.frames).astype(int);images=[];frames=[]
        for k,index in enumerate(indices):
            row=trace[index]
            for name,obj in row['objects'].items():
                prim=stage.GetPrimAtPath('/World/Objects/'+name);prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*obj['position']))
                w,x,y,z=obj['quaternion_wxyz'];prim.GetAttribute('xformOp:orient').Set(Gf.Quatf(w,Gf.Vec3f(x,y,z)))
            q=row['joint_positions_rad'];origin=robot_origin
            offset=np.zeros(3)
            for name,i in [('x',0),('y',1),('z',2),('wrist',None)]:
                if i is not None:offset[i]=q[i]
                prim=stage.GetPrimAtPath('/World/ToolRobot/'+name);prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*(origin+offset)))
                if name=='wrist':
                    x,y,z,w=Rotation.from_rotvec([0,q[3],0]).as_quat();prim.GetAttribute('xformOp:orient').Set(Gf.Quatf(w,Gf.Vec3f(x,y,z)))
            rep.orchestrator.step(rt_subframes=4 if k==0 else 2,delta_time=0.)
            arr=np.asarray(rgb.get_data(),np.uint8)[:,:,:3];assert arr.std()>8
            image=Image.fromarray(arr);draw=ImageDraw.Draw(image)
            draw.rectangle((0,0,960,92),fill='black')
            draw.text((10,7),f"Clip {report['parameters']['clip']} | recorded PhysX | mounted Cartesian tool robot | t={row['t']:.2f}s",fill='white')
            draw.text((10,27),'AUTHORED coarse material + fixture; not recovered human grasp or continuum cutting',fill='white')
            draw.text((10,47),row['phase']+f" | broken material bonds: {len(row['broken_joint_paths'])}",fill='white')
            retained=row['material'].get('retained_fraction')
            label=f"Final checker: task {report.get('task_checker',{}).get('outcome')} / persona {report.get('persona_checker',{}).get('outcome')} | current retention {100*retained:.1f}%" if retained is not None else ''
            if 'components' in row['material']:
                label+=f" | current min gap {1000*min(v['gap_m'] for v in row['material']['components'].values()):.2f} mm"
            draw.text((10,69),label,fill='white')
            proc.stdin.write(np.asarray(image).tobytes())
            if k in set(np.linspace(0,a.frames-1,12).astype(int)):
                filename=f'frame_{k:03d}.jpg';image.save(a.out/filename);images.append(image);frames.append(dict(t=row['t'],file=filename))
        proc.stdin.close();assert proc.wait(timeout=60)==0;proc=None
        sheet=Image.new('RGB',(960,180*((len(images)+3)//4)),(20,25,30))
        for i,image in enumerate(images):sheet.paste(image.resize((240,180)),((i%4)*240,(i//4)*180))
        sheet.save(a.out/'contact_sheet.jpg');images[-1].save(a.out/'final.png')
        (a.out/'render_manifest.json').write_text(json.dumps(dict(status='PASS_RENDERED_MEASURED_STATES',scope='Visualization only, no score changes',trace_sha256=hashlib.sha256((a.run/'trace.json').read_bytes()).hexdigest(),report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),frames=frames,source_sim_seconds=trace[-1]['t']-trace[0]['t'],playback_seconds=a.frames/a.fps,time_compression=(trace[-1]['t']-trace[0]['t'])/(a.frames/a.fps)),indent=2)+'\n')
    finally:
        if proc is not None:proc.kill();proc.wait()
        app.close()


if __name__=='__main__':main()
