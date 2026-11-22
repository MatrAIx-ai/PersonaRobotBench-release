"""Exploratory close view of saved states; never semantic acceptance."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--view',choices=['upper','left_hand','right_hand'],default='upper')
    a=p.parse_args();a.run=a.run.resolve();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    report=json.loads((a.run/'verification.json').read_text());trace=json.loads((a.run/'trace.json').read_text());paths=report['link_paths']
    assert trace and len(paths)==len(trace[0]['link_positions_m'])
    times=np.array([f['t'] for f in trace]);assert np.allclose(np.diff(times),1/30,atol=1e-8)
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,width=960,height=720,active_gpu=0,physics_gpu=0,multi_gpu=False,limit_cpu_threads=6,create_new_stage=False,extra_args=['--/app/vulkan=true','--/renderer/asyncInit=false']))
    encoder=None
    try:
        import omni.usd,omni.timeline,omni.replicator.core as rep
        from pxr import Gf,UsdGeom,UsdPhysics
        context=omni.usd.get_context();context.open_stage(str(a.run/'initial.usda'));stage=context.get_stage()
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if prim.IsA(UsdPhysics.Joint):UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
        hidden=[]
        for prim in stage.Traverse():
            if '/Body/' in str(prim.GetPath()) and prim.GetName() in ('left_rubber_hand','right_rubber_hand'):
                # The controlled Sharpa hands replace these non-actuated stock visuals.
                # Display only: their saved physical bodies/states are not changed.
                UsdGeom.Imageable(prim).CreateVisibilityAttr().Set('invisible');hidden.append(str(prim.GetPath()))
        # Frame the whole measured hand path plus torso/head region, without modifying states.
        positions=np.array([f['link_positions_m'] for f in trace])
        selected=[i for i,p in enumerate(paths) if any(k in Path(p).name for k in ('fingertip','hand_C_MC','shoulder_pitch_link','torso_link'))]
        if a.view!='upper':selected=[i for i,p in enumerate(paths) if Path(p).name.startswith(a.view.split('_')[0]+'_') and any(k in Path(p).name for k in ('fingertip','hand_C_MC','_PP','_DP','_MP'))]
        lower=positions[:,selected,:].min(axis=(0,1));upper=positions[:,selected,:].max(axis=(0,1))
        if a.view=='upper':upper[2]+=.30
        center=(lower+upper)/2;distance=max(.55 if a.view!='upper' else 1.5,float(np.linalg.norm(upper-lower))*2.5)
        eye=center+distance*np.array([1.,-.5,.05])/np.linalg.norm([1.,-.5,.05])
        cam=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'))
        cam.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*center),Gf.Vec3d(0,0,1)).GetInverse())
        cam.CreateFocalLengthAttr(35.)
        ops=[]
        for path in paths:
            xf=UsdGeom.Xformable(stage.GetPrimAtPath(path));op=xf.MakeMatrixXform();xf.SetResetXformStack(True);ops.append(op)
        timeline=omni.timeline.get_timeline_interface();timeline.pause()
        product=rep.create.render_product('/World/Camera',(960,720));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
        encoder=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24','-s','960x720','-r','30','-i','-','-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p',str(a.out/'replay.mp4')],stdin=subprocess.PIPE)
        maximum=0.;saved=[]
        from PIL import Image
        for i,frame in enumerate(trace):
            for op,pos,quat in zip(ops,frame['link_positions_m'],frame['link_quaternions_wxyz']):
                m=Gf.Matrix4d(1);m.SetRotate(Gf.Quatd(float(quat[0]),Gf.Vec3d(*map(float,quat[1:]))));m.SetTranslateOnly(Gf.Vec3d(*map(float,pos)));op.Set(m)
            app.update()
            rep.orchestrator.step(rt_subframes=4 if i==0 else 1,delta_time=0.)
            pixels=np.asarray(rgb.get_data(),dtype=np.uint8)[...,:3]
            assert pixels.shape==(720,960,3) and float(pixels.std())>1
            encoder.stdin.write(np.ascontiguousarray(pixels).tobytes())
            if i in {0,len(trace)//4,len(trace)//2,3*len(trace)//4,len(trace)-1}:
                cache=UsdGeom.XformCache()
                for path,pos in zip(paths,frame['link_positions_m']):
                    got=np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)).ExtractTranslation());maximum=max(maximum,float(np.max(abs(got-pos))))
                name=f'frame_{i:06d}.png';Image.fromarray(pixels).save(a.out/name);saved.append(dict(frame=i,simulation_time_s=frame['t'],path=name))
        encoder.stdin.close();assert encoder.wait(timeout=60)==0;encoder=None
        assert maximum<1e-6
        digest=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
        result=dict(status='PASS_SAVED_STATE_RENDER',scope='Saved measured PhysX states only; no new task/persona success',frames=len(trace),fps=30,first_measured_time_s=float(times[0]),last_measured_time_s=float(times[-1]),max_link_translation_readback_error_m=maximum,hidden_redundant_stock_hand_visuals=hidden,physical_states_or_actions_changed=False,snapshots=saved,trace_sha256=digest(a.run/'trace.json'),verification_sha256=digest(a.run/'verification.json'),video_sha256=digest(a.out/'replay.mp4'))
        (a.out/'render_verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    finally:
        if encoder is not None:
            encoder.stdin.close();encoder.wait(timeout=60)
        app.close()


if __name__=='__main__':main()
