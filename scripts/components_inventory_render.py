"""Render saved measured states only; no physical evaluation occurs here."""
import argparse,hashlib,json,os,subprocess,traceback
from pathlib import Path
import numpy as np
import osqp

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',type=int,default=96);p.add_argument('--overhead',action='store_true',help='Replay-only view of board and tray contents')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    spec=json.loads((a.run/'scene.json').read_text());report=json.loads((a.run/'result.json').read_text());trace=json.loads((a.run/'trace.json').read_text())
    from isaacsim import SimulationApp
    gpu=int(os.getenv('ISAAC_GPU_INDEX','0'));extra=json.loads(os.getenv('PRB_ISAAC_EXTRA_ARGS_JSON','[]'))
    app=SimulationApp(dict(headless=True,width=960,height=720,renderer='RaytracedLighting',active_gpu=gpu,physics_gpu=int(os.getenv('ISAAC_PHYSICS_GPU_INDEX','0')),
      multi_gpu=False,limit_cpu_threads=4,create_new_stage=False,extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false',*extra]))
    process=None
    try:
        import omni.usd,omni.replicator.core as rep
        from pxr import Gf,UsdPhysics,UsdGeom
        from PIL import Image,ImageDraw
        ctx=omni.usd.get_context();ctx.open_stage(str((a.run/'initial.usda').resolve()))
        for _ in range(15):app.update()
        stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        if a.overhead:
            camera=UsdGeom.Camera.Get(stage,'/World/Camera')
            camera.CreateFocalLengthAttr(24)
            camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(
                Gf.Vec3d(0,.22,4.),Gf.Vec3d(0,.22,.65),Gf.Vec3d(0,1,0)).GetInverse())
        # Replay-only exposure adjustment; recorded physical state is unchanged.
        stage.GetPrimAtPath('/World/Light').GetAttribute('inputs:intensity').Set(250.)
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
        product=rep.create.render_product('/World/Camera',(960,720));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
        indices=np.unique(np.linspace(0,len(trace)-1,min(a.frames,len(trace))).astype(int));shots=[];chosen=set(np.linspace(0,len(indices)-1,12).astype(int))
        process=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','960x720','-r','10','-i','-','-an','-c:v','libx264','-threads','2','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(a.out/'replay.mp4')],stdin=subprocess.PIPE)
        def pose(path,pos,q):
            prim=stage.GetPrimAtPath(path);prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*map(float,pos)))
            prim.GetAttribute('xformOp:orient').Set(Gf.Quatf(float(q[0]),Gf.Vec3f(*map(float,q[1:]))))
        for k,i in enumerate(indices):
            f=trace[i]
            for n,obj in f['objects'].items():pose(spec['objects'][n]['path'],obj['position'],obj['quaternion_wxyz'])
            for n,obj in f.get('residue',{}).items():pose(spec['residue']['objects'][n]['path'],obj['position'],obj['quaternion_wxyz'])
            for path,pos,q in zip(spec['recorded_link_paths'],f['link_positions'],f['link_quaternions']):pose(path,pos,q)
            rep.orchestrator.step(rt_subframes=4 if k==0 else 2,delta_time=0.)
            array=np.asarray(rgb.get_data(),dtype=np.uint8)[:,:,:3];assert array.shape==(720,960,3) and array.std()>8
            image=Image.fromarray(array);d=ImageDraw.Draw(image);d.rectangle((0,0,960,64),fill=(12,20,28))
            d.text((12,7),f"Clip {spec['clip']} | {report['parameters']['mode']} | measured t={f['t']:.2f}s | {f['label']}",fill='white')
            d.text((12,27),'Cartesian jaw fixture | solid proxies | source fidelity/persona NOT VALIDATED',fill='white')
            summary='Task '+report.get('task',{}).get('outcome','NOT_EVALUABLE')+' | designed persona '+report.get('persona',{}).get('outcome','N/A')
            if 'residue_diagnostics' in report:
                diag=report['residue_diagnostics'];summary+=f" | final tray {len(diag['collected_ids'])}/{diag['identity_count']}"
            d.text((12,47),summary+' | time-compressed saved states',fill='white')
            process.stdin.write(np.asarray(image).tobytes())
            if k in chosen:shots.append(image.copy())
        process.stdin.close();assert process.wait(timeout=30)==0;process=None
        sheet=Image.new('RGB',(960,180*((len(shots)+3)//4)),(12,20,28))
        for i,im in enumerate(shots):sheet.paste(im.resize((240,180)),((i%4)*240,(i//4)*180))
        sheet.save(a.out/'contact_sheet.jpg');shots[-1].save(a.out/'final.png')
        digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        (a.out/'render_manifest.json').write_text(json.dumps(dict(status='PASS',scope='Measured-state replay; no scoring or new physics',frames=len(indices),
          camera_mode='overhead' if a.overhead else 'scene_default',renderer_sha256=digest(Path(__file__)),
          source_duration_s=trace[-1]['t']-trace[0]['t'],trace_sha256=digest(a.run/'trace.json'),result_sha256=digest(a.run/'result.json'),video_sha256=digest(a.out/'replay.mp4')),indent=2))
    except BaseException:
        (a.out/'error.txt').write_text(traceback.format_exc());raise
    finally:
        if process and process.poll() is None:process.terminate();process.wait(timeout=10)
        app.close()

if __name__=='__main__':main()
