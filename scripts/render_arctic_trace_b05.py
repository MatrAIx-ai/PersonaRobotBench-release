#!/usr/bin/env python3
"""Render a saved ARCTIC trace from its measured rigid-body poses; never resimulate or rescore.

B06 ships no renderer for trace.jsonl.gz episodes, so this follows components_hands_render.py
with this fixture's body paths and two cameras: oblique view and side view along the hinge.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation

W,H=640,480
LABEL='Authored, table-supported, one-hand lid free-edge grasp; whole-box grasp and lift not claimed; source shows two hands with the box nearly closed.'
CAMERAS={'oblique':((.42,.40,1.18),(-.03,-.03,.92)),'side':((.62,-.04,.95),(-.02,-.02,.93))}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def local_transforms(world,scales,parents,fixed_parents):
    """Local matrices that put each measured body at its saved pose with its authored scale.

    Scales are read once from the authored stage. Reading them back from a stage this
    function already wrote compounds even roundoff down the nested hand links on every
    frame, and long replays then show hand bodies at scales near 1e13.
    """
    scaled={name:m@np.diag([*scales[name],1.]) for name,m in world.items()}
    return {name:np.linalg.inv(scaled.get(parents[name],fixed_parents.get(parents[name])))@m for name,m in scaled.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fps',type=float,default=10.);p.add_argument('--snapshot-count',type=int,default=12)
    p.add_argument('--start-s',type=float,default=0.,help='Render saved rows from this time on; never alters the trace.')
    p.add_argument('--cameras',type=json.loads,default=CAMERAS,help='JSON map of two views: name to [eye, target].')
    p.add_argument('--clip',type=int,default=401);p.add_argument('--label',default=LABEL)
    p.add_argument('--outcome-note',help='Text for the status line when a stopped run left no verification.json.')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    has_verification=(a.run/'verification.json').is_file()
    verification=json.loads((a.run/'verification.json').read_text()) if has_verification else {}
    with gzip.open(a.run/'trace.jsonl.gz','rt') as stream:trace=[json.loads(line) for line in stream]
    from isaacsim import SimulationApp
    gpu=int(os.getenv('ISAAC_GPU_INDEX','0'))
    app=SimulationApp({'headless':True,'width':W,'height':H,'renderer':'RealTimePathTracing','anti_aliasing':2,'active_gpu':gpu,'physics_gpu':gpu,
                       'multi_gpu':False,'limit_cpu_threads':8,'create_new_stage':False,
                       'extra_args':['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']})
    proc=None
    try:
        import omni.usd,omni.replicator.core as rep
        import carb.settings
        from pxr import Gf,UsdGeom
        from PIL import Image,ImageDraw
        ctx=omni.usd.get_context();ctx.open_stage(str((a.run/'initial.usda').resolve()))
        for _ in range(30):app.update()
        stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        settings=carb.settings.get_settings();app.reset_render_settings()
        settings.set('/rtx/rendermode','RealTimePathTracing');settings.set_int('/rtx/post/aa/op',2);settings.set_bool('/rtx-transient/dlssg/enabled',False)
        annotators=[]
        for name,(eye,target) in a.cameras.items():
            camera=UsdGeom.Camera.Define(stage,'/World/Replay_'+name);camera.CreateFocalLengthAttr(35.);camera.CreateClippingRangeAttr(Gf.Vec2f(.01,100.))
            matrix=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse()
            UsdGeom.Xformable(camera).MakeMatrixXform().Set(matrix)
            product=rep.create.render_product(str(camera.GetPath()),(W,H));annotator=rep.AnnotatorRegistry.get_annotator('rgb');annotator.attach([product]);annotators.append(annotator)
        proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{2*W}x{H}','-r',str(a.fps),'-i','-','-an','-vcodec','libx264','-pix_fmt','yuv420p',str(a.out/'replay.mp4')],stdin=subprocess.PIPE)
        ts=np.array([f['t'] for f in trace]);indices=np.searchsorted(ts,np.arange(max(ts[0],a.start_s),ts[-1]+.001,1/a.fps)).clip(0,len(ts)-1)
        selected=set(np.linspace(0,len(indices)-1,a.snapshot_count).astype(int));shots=[];records=[]
        scales=None
        for seq,index in enumerate(indices):
            f=trace[index];world={}
            for name,pose in f['bodies'].items():
                m=np.eye(4);m[:3,:3]=Rotation.from_quat(pose['quaternion_wxyz'],scalar_first=True).as_matrix();m[:3,3]=pose['position_m'];world[name]=m
            cache=UsdGeom.XformCache()
            if scales is None:scales={name:np.linalg.norm(np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(name))).T[:3,:3],axis=0) for name in world}
            parents={name:str(stage.GetPrimAtPath(name).GetParent().GetPath()) for name in world}
            fixed={path:np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T for path in set(parents.values())-set(world)}
            local=local_transforms(world,scales,parents,fixed)
            for name,m in local.items():UsdGeom.Xformable(stage.GetPrimAtPath(name)).MakeMatrixXform().Set(Gf.Matrix4d(m.T.tolist()))
            rep.orchestrator.step(rt_subframes=6,delta_time=0.)
            frames=[np.asarray(x.get_data(),dtype=np.uint8)[:,:,:3] for x in annotators]
            if max(x.std() for x in frames)<8:raise RuntimeError('Rendered frame lacks scene content')
            im=Image.fromarray(np.concatenate(frames,axis=1));d=ImageDraw.Draw(im);d.rectangle((0,0,2*W,52),fill='black')
            d.text((10,6),f"Clip {a.clip} | MEASURED PHYSX REPLAY | t={f['t']:.2f}s | {f['phase']} | hinge={f['passive_object_joint_positions_rad'][0]:.3f} rad | index-lid={f['selected_contact_patch']['normal_force_N']:.2f} N | thumb-lid={f['thumb_contact_patch']['normal_force_N']:.2f} N",fill='white')
            d.text((10,20),a.outcome_note or f"mode={verification.get('mode')} checker={verification.get('strict_task_outcome')} quality={verification.get('physical_quality',{}).get('status')}",fill='white')
            d.text((10,34),a.label,fill='white')
            proc.stdin.write(np.ascontiguousarray(im).tobytes())
            if seq in selected:
                name=f'frame_{seq:04d}.png';im.save(a.out/name);shots.append(im);records.append({'t':f['t'],'trace_index':int(index),'path':name})
        proc.stdin.close();code=proc.wait(timeout=60);proc=None
        if code:raise RuntimeError('ffmpeg encode failed')
        rows=max(1,(len(shots)+2)//3);sheet=Image.new('RGB',(3*640,rows*240),(30,30,30))
        for i,im in enumerate(shots):sheet.paste(im.resize((640,240)),((i%3)*640,(i//3)*240))
        sheet.save(a.out/'contact_sheet.jpg');shots[-1].save(a.out/'final.png')
        (a.out/'render_manifest.json').write_text(json.dumps({'status':'PASS','scope':'saved measured physical poses only; no success override','label':a.label,
            'source_sha256':{n:sha(a.run/n) for n in ('trace.jsonl.gz','verification.json','initial.usda') if (a.run/n).is_file()},'renderer_sha256':sha(__file__),
            'video_sha256':sha(a.out/'replay.mp4'),'frames':records,'video_frames':len(indices),'fps':a.fps},indent=2))
    finally:
        if proc:
            proc.stdin.close();proc.wait(timeout=30)
        app.close()


if __name__=='__main__':main()
