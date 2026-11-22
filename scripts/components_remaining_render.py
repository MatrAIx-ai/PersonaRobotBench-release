"""Replay recorded rigid/material state; scoring and physics are disabled here."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',type=int,default=72);p.add_argument('--fps',type=int,default=8)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    read=lambda name:json.loads((a.run/name).read_text())
    trace=read('trace.json');spec=read('scene.json');report=read('verification.json')
    particle_path=a.run/'trace_particles.npz'
    particles=np.load(particle_path)['positions'] if particle_path.exists() else None
    from isaacsim import SimulationApp
    gpu=int(os.environ.get('ISAAC_GPU_INDEX','0'))
    app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,limit_cpu_threads=8,create_new_stage=False,
        extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']))
    encoder=None
    try:
        import omni.usd,omni.replicator.core as rep
        from pxr import UsdGeom,UsdPhysics,Gf,Vt,PhysxSchema
        from PIL import Image,ImageDraw
        ctx=omni.usd.get_context();ctx.open_stage(str((a.run/'initial.usda').resolve()))
        for _ in range(8):app.update()
        stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
        if particles is not None:
            PhysxSchema.PhysxParticleSystem(stage.GetPrimAtPath(spec['particle_system_path'])).CreateParticleSystemEnabledAttr(False)
        target=np.array(spec.get('camera_target',[.5,0,.8]));eye=target+np.array([.65,-.75,.55])
        camera=UsdGeom.Camera.Define(stage,'/World/ReviewCamera');camera.CreateFocalLengthAttr(40.)
        camera.CreateHorizontalApertureAttr(36.);camera.CreateClippingRangeAttr(Gf.Vec2f(.01,100.))
        camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse())
        product=rep.create.render_product(str(camera.GetPath()),(960,720))
        rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
        encoder=subprocess.Popen(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','960x720','-r',str(a.fps),'-i','-',
            '-an','-c:v','libx264','-threads','2','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(a.out/'replay.mp4')],stdin=subprocess.PIPE)
        images=[];selected=set(np.linspace(0,a.frames-1,9).astype(int));frames=[]
        available=[i for i,row in enumerate(trace) if particles is None or row.get('particle_frame_fresh')]
        indices=np.array(available)[np.linspace(0,len(available)-1,a.frames).astype(int)]
        for k,index in enumerate(indices):
            row=trace[index]
            for i,path in enumerate(spec['tracked_paths']):
                prim=stage.GetPrimAtPath(path)
                prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*row['positions'][i]))
                w,x,y,z=row['quaternions_wxyz'][i]
                prim.GetAttribute('xformOp:orient').Set(Gf.Quatf(w,Gf.Vec3f(x,y,z)))
            if particles is not None:
                UsdGeom.Points(stage.GetPrimAtPath(spec['particle_path'])).GetPointsAttr().Set(
                    Vt.Vec3fArray.FromNumpy(particles[row['particle_frame_index']]))
            rep.orchestrator.step(rt_subframes=4 if k==0 else 2,delta_time=0.)
            pixels=np.asarray(rgb.get_data(),np.uint8)[:,:,:3]
            if pixels.size==0 or pixels.std()<8:raise RuntimeError('Invalid rendered scene')
            image=Image.fromarray(pixels);draw=ImageDraw.Draw(image);draw.rectangle((0,0,960,76),fill='black')
            draw.text((10,7),f"ID {spec['number']} | {spec['source_sample']['sample_id']} | {spec['task_group']} | PhysX t={row['t']:.2f}s",fill='white')
            draw.text((10,28),'AUTHORED task fixture; source geometry/motion not reconstructed; persona N/A',fill='white')
            draw.text((10,49),f"{row['phase']} | task {report['task_checker']['outcome']} | recorded state visualization",fill='white')
            encoder.stdin.write(np.asarray(image).tobytes())
            if k in selected:
                name=f'frame_{k:03d}.jpg';image.save(a.out/name);images.append(image);frames.append({'t':row['t'],'file':name})
        encoder.stdin.close();code=encoder.wait(timeout=60);encoder=None
        if code:raise RuntimeError('Video encoding failed')
        sheet=Image.new('RGB',(960,720))
        for i,image in enumerate(images):sheet.paste(image.resize((320,240)),((i%3)*320,(i//3)*240))
        sheet.save(a.out/'contact_sheet.jpg');images[-1].save(a.out/'final.png')
        sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
        (a.out/'render_manifest.json').write_text(json.dumps(dict(status='PASS_RENDERED_MEASURED_STATES',frames=frames,
            trace_sha256=sha(a.run/'trace.json'),report_sha256=sha(a.run/'verification.json'),renderer_sha256=sha(Path(__file__)),
            particle_trace_sha256=sha(particle_path) if particles is not None else None,
            source_sim_seconds=trace[-1]['t']-trace[0]['t'],playback_seconds=a.frames/a.fps),indent=2)+'\n')
    finally:
        if encoder:encoder.kill();encoder.wait()
        app.close()


if __name__=='__main__':main()
