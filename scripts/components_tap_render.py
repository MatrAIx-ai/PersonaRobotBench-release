"""Replay saved valve angles and tool poses; no physics or scoring is executed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import traceback
import numpy as np
import osqp  # Load the existing numeric runtime before Isaac's plugin loader.


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--frames',type=int,default=96);a=p.parse_args()
    encoder=shutil.which('ffmpeg')
    if not encoder:raise RuntimeError('ffmpeg must be available on the execution process PATH; no download is attempted')
    a.out.mkdir(parents=True,exist_ok=False);report=json.loads((a.run/'result.json').read_text());trace=json.loads((a.run/'trace.json').read_text())
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,width=960,height=720,renderer='RaytracedLighting',active_gpu=int(os.getenv('ISAAC_GPU_INDEX','0')),
        physics_gpu=0,multi_gpu=False,limit_cpu_threads=4,create_new_stage=False,
        extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false',*json.loads(os.getenv('PRB_ISAAC_EXTRA_ARGS_JSON','[]'))]))
    process=None
    try:
        import omni.usd,omni.replicator.core as rep
        from pxr import Gf,UsdGeom,UsdPhysics
        from PIL import Image,ImageDraw
        ctx=omni.usd.get_context();ctx.open_stage(str((a.run/'initial.usda').resolve()))
        for _ in range(15):app.update()
        stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        stage.GetPrimAtPath('/World/Light').GetAttribute('inputs:intensity').Set(300.)
        camera=UsdGeom.Camera.Get(stage,'/World/Camera');camera.CreateFocalLengthAttr(38.)
        camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(.55,-.65,1.4),Gf.Vec3d(.03,0,.93),Gf.Vec3d(0,0,1)).GetInverse())
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
        product=rep.create.render_product('/World/Camera',(960,720));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
        indices=np.unique(np.linspace(0,len(trace)-1,min(a.frames,len(trace))).astype(int));shots=[];selected=set(np.linspace(0,len(indices)-1,12).astype(int))
        process=subprocess.Popen([encoder,'-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','960x720','-r','12','-i','-',
            '-an','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(a.out/'replay.mp4')],stdin=subprocess.PIPE)
        def pose(path,pos,q):
            prim=stage.GetPrimAtPath(path);prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*map(float,pos)))
            prim.GetAttribute('xformOp:orient').Set(Gf.Quatf(float(q[0]),Gf.Vec3f(*map(float,q[1:]))))
        for k,i in enumerate(indices):
            f=trace[i];angle=f['angle_rad']
            pose('/World/Tap/lever',[0,0,.93],[np.cos(angle/2),0,0,np.sin(angle/2)])
            pose('/World/Actuator/link_Z',f['tool_position_m'],f['tool_quaternion_wxyz'])
            rep.orchestrator.step(rt_subframes=4 if k==0 else 2,delta_time=0.)
            array=np.asarray(rgb.get_data(),dtype=np.uint8)
            for _ in range(8):
                if array.ndim==3 and array.shape[:2]==(720,960):break
                rep.orchestrator.step(rt_subframes=2,delta_time=0.)
                array=np.asarray(rgb.get_data(),dtype=np.uint8)
            if array.ndim!=3 or array.shape[:2]!=(720,960):raise RuntimeError('RGB render product did not initialize; no video evidence is accepted')
            array=array[:,:,:3];assert array.std()>8
            im=Image.fromarray(array);d=ImageDraw.Draw(im);d.rectangle((0,0,960,76),fill=(12,20,28))
            mode='Astra Medium' if report['parameters']['mode']=='astra' else report['parameters']['mode']
            d.text((12,7),f"Clip {report['parameters']['clip']} | Persona {report['parameters']['persona']} | {mode} | t={f['t']:.2f}s",fill='white')
            d.text((12,25),f"Measured valve angle {np.degrees(angle):.1f} deg | contact {f['contact_force_n']:.2f} N | saved-state replay",fill='white')
            d.text((12,43),f"Task {report['task_checker']['outcome']} | authored persona {report['persona_checker']['outcome']} | physics {report['physical_quality']['outcome']}",fill='white')
            d.text((12,61),'Cartesian tool fixture | no liquid or source-scene reconstruction | source persona N/A',fill='white')
            process.stdin.write(np.asarray(im).tobytes())
            if k in selected:shots.append(im.copy())
        process.stdin.close();assert process.wait(timeout=30)==0;process=None
        sheet=Image.new('RGB',(960,180*((len(shots)+3)//4)))
        for k,im in enumerate(shots):sheet.paste(im.resize((240,180)),((k%4)*240,(k//4)*180))
        sheet.save(a.out/'contact_sheet.jpg');shots[-1].save(a.out/'final.png')
        digest=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
        (a.out/'render_manifest.json').write_text(json.dumps(dict(status='RENDERED_SAVED_STATES',frames=len(indices),
            scope='Visualization only; no new physics, task or model evidence',source_duration_s=trace[-1]['t']-trace[0]['t'],
            trace_sha256=digest(a.run/'trace.json'),result_sha256=digest(a.run/'result.json'),video_sha256=digest(a.out/'replay.mp4'),renderer_sha256=digest(__file__)),indent=2))
    except BaseException:
        (a.out/'error.txt').write_text(traceback.format_exc());raise
    finally:
        if process and process.poll() is None:process.terminate();process.wait(timeout=10)
        app.close()


if __name__=='__main__':main()
