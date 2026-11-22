"""Render saved measured G1 link poses of a gait episode; never resimulate or change scores."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--fps',type=float,default=12);p.add_argument('--final-only',action='store_true')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    trace=json.loads((a.run/'trace.json').read_text());verification=json.loads((a.run/'verification.json').read_text())
    from isaacsim import SimulationApp
    gpu=int(os.getenv('ISAAC_GPU_INDEX','0'));app=SimulationApp({'headless':True,'width':960,'height':720,'renderer':'PathTracing','anti_aliasing':2,'active_gpu':gpu,'physics_gpu':gpu,'multi_gpu':False,'limit_cpu_threads':8,'create_new_stage':False,'extra_args':['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']})
    proc=None
    try:
        import omni.usd,omni.replicator.core as rep
        import carb.settings
        from pxr import Usd,UsdGeom,UsdPhysics,Gf
        from PIL import Image,ImageDraw
        ctx=omni.usd.get_context();ctx.open_stage(str((a.run/'initial.usda').resolve()))
        for _ in range(30):app.update()
        stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        settings=carb.settings.get_settings();app.reset_render_settings()
        settings.set('/rtx/rendermode','PathTracing');settings.set_bool('/rtx-transient/post/aa/limitedOps',False)
        settings.set_int('/rtx/post/aa/op',2);settings.set_bool('/rtx-transient/dlssg/enabled',False)
        # The real-time renderer needs the NGX denoiser, which fails on these nodes; the offline
        # path tracer accumulates samples and uses its own OptiX denoiser instead.
        settings.set_int('/rtx/pathtracing/spp',16);settings.set_int('/rtx/pathtracing/totalSpp',64)
        settings.set_bool('/rtx/pathtracing/optixDenoiser/enabled',True)
        # Explicitly exclude collision-guide instances in this render session;
        # original assets, physical trace, and scores stay unchanged.
        hidden_guides=[]
        for prim in Usd.PrimRange(stage.GetPseudoRoot(),Usd.TraverseInstanceProxies()):
            if (str(prim.GetPath()).startswith('/World/G1/') and prim.HasAPI(UsdPhysics.CollisionAPI)
                    and prim.GetAttribute('purpose').Get()=='guide'):
                parent=prim.GetParent()
                if parent.IsInstance():hidden_guides.append(str(parent.GetPath()))
        for path in sorted(set(hidden_guides)):UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeInvisible()
        # Full-body view, authored in this render session only; the episode's scene file is untouched.
        camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'))
        camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.1,-3.3,1.05),Gf.Vec3d(0,0,.72),Gf.Vec3d(0,0,1)).GetInverse())
        camera.GetFocalLengthAttr().Set(26.)
        product=rep.create.render_product('/World/Camera',(960,720));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
        proc=subprocess.Popen([os.environ.get('PRB_FFMPEG','ffmpeg'),'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x720','-r',str(a.fps),'-i','-','-an','-c:v','libx264','-threads','2','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(a.out/'replay.mp4')],stdin=subprocess.PIPE)
        ts=np.array([f['t'] for f in trace]);indices=np.searchsorted(ts,np.arange(ts[0],ts[-1]+.001,1/a.fps)).clip(0,len(ts)-1)
        if a.final_only:indices=np.array([len(trace)-1])
        selected=set(np.linspace(0,len(indices)-1,8).astype(int));shots=[];records=[]
        for seq,index in enumerate(indices):
            f=trace[index];world={}
            for name,pose in f['bodies'].items():
                m=np.eye(4);m[:3,:3]=Rotation.from_quat(np.array(pose['quaternion_wxyz'])[[1,2,3,0]]).as_matrix();m[:3,3]=pose['position'];world[name]=m
            cache=UsdGeom.XformCache();local={}
            for name,m in world.items():
                parent=stage.GetPrimAtPath(name).GetParent();parentname=str(parent.GetPath())
                pm=world.get(parentname,np.asarray(cache.GetLocalToWorldTransform(parent)).T)
                # Preserve collider geometry scale when a primitive itself is a rigid body.
                prim=stage.GetPrimAtPath(name);old=np.asarray(cache.GetLocalToWorldTransform(prim)).T
                scale=np.linalg.norm(old[:3,:3],axis=0)
                scaled=m.copy();scaled[:3,:3]=scaled[:3,:3]@np.diag(scale)
                local[name]=np.linalg.inv(pm)@scaled
            for name,m in local.items():UsdGeom.Xformable(stage.GetPrimAtPath(name)).MakeMatrixXform().Set(Gf.Matrix4d(m.T.tolist()))
            rep.orchestrator.step(rt_subframes=4,delta_time=0.)
            data=np.asarray(rgb.get_data(),dtype=np.uint8)[:,:,:3]
            if data.std()<8:raise RuntimeError('Rendered frame lacks scene content')
            im=Image.fromarray(data);d=ImageDraw.Draw(im);d.rectangle((0,0,960,74),fill='black')
            d.text((12,8),f"Clip {verification['clip_id']} | MEASURED PHYSX REPLAY | t={f['t']:.2f}s | {f['phase']}",fill='white')
            d.text((12,29),f"Task: {verification['task_outcome']} | Persona: {verification.get('persona',{}).get('outcome','N/A')} | {verification['autonomous_status']}",fill='white')
            d.text((12,50),f"Gait3D {verification['source_sample']['sample_id']} (user {verification['source_sample']['user_id']}) | harness stepping scene; source motion is not played",fill='white')
            proc.stdin.write(np.ascontiguousarray(im).tobytes())
            if seq in selected:
                name=f'frame_{seq:04d}.png';im.save(a.out/name);shots.append(im);records.append({'t':f['t'],'trace_index':int(index),'path':name})
        proc.stdin.close();code=proc.wait(timeout=60);proc=None
        if code:raise RuntimeError('ffmpeg encode failed')
        sheet=Image.new('RGB',(960,360),(30,30,30))
        for i,im in enumerate(shots):sheet.paste(im.resize((240,180)),((i%4)*240,(i//4)*180))
        sheet.save(a.out/'contact_sheet.jpg');shots[-1].save(a.out/'final.png')
        (a.out/'render_manifest.json').write_text(json.dumps({'status':'PASS','scope':'saved measured physical poses only; no success override',
            'source_sha256':{n:hashlib.sha256((a.run/n).read_bytes()).hexdigest() for n in ('trace.json','verification.json','initial.usda')},
            'renderer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'video_sha256':hashlib.sha256((a.out/'replay.mp4').read_bytes()).hexdigest(),
            'final_frame_only':a.final_only,'render_settings':{k:settings.get(k) for k in ('/rtx/rendermode','/rtx/post/aa/op','/rtx-transient/dlssg/enabled','/rtx/pathtracing/spp','/rtx/pathtracing/totalSpp','/rtx/pathtracing/optixDenoiser/enabled')},
            'hidden_collision_guide_instances':sorted(set(hidden_guides)),'frames':records,'video_frames':len(indices),'fps':a.fps},indent=2))
    finally:
        if proc:
            proc.stdin.close();proc.wait(timeout=30)
        app.close()


if __name__=='__main__':main()
