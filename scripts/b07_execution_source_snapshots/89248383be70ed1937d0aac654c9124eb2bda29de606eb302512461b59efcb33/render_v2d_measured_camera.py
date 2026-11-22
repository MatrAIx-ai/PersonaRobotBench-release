"""Render an existing measured G1 trace, with no new physical execution.

An explicit camera near/far clipping correction is applied only to the replay.
No simulator policy is invoked and these frames are not live policy episodes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


def video_sample_indices(times, fps=15):
    """Choose measured poses by elapsed seconds, independent of physics rate."""
    import numpy as np
    t=np.asarray(times,float)
    if t.ndim!=1 or len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('Finite strictly increasing measured timestamps required')
    if not np.isfinite(fps) or fps<=0:raise ValueError('Positive video frequency required')
    # Prevent an exact frame boundary losing its final sample through rounding.
    targets=t[0]+np.arange(int(np.floor((t[-1]-t[0])*fps+1e-9))+1)/fps
    upper=np.minimum(np.searchsorted(t,targets),len(t)-1);lower=np.maximum(upper-1,0)
    return np.where(abs(t[upper]-targets)<abs(t[lower]-targets),upper,lower).tolist()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--shared-lock',type=Path,required=True);p.add_argument('--gpu',type=int,default=1)
    p.add_argument('--video',action='store_true',help='Also render an overview movie from actual recorded body poses')
    p.add_argument('--dual-view',action='store_true',help='B07 replay: full-scene view and simultaneous policy-head RGB; display only')
    p.add_argument('--geometry-baseline',type=Path,help='Use the byte-bound clean input scene, avoiding serialized live Kit graphs')
    a=p.parse_args();source=a.input.resolve(strict=True);out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    metadata=source/('episode.json' if (source/'episode.json').exists() else 'probe.json')
    original=json.loads(metadata.read_text())
    trace=source/'measured_state.npz';scene=source/'asset_scene.usdc'
    assert sha(trace)==original['trace_sha256'] and sha(scene)==original['asset_scene_sha256']
    geometry_scene=scene
    if a.geometry_baseline:
        geometry_scene=a.geometry_baseline.resolve(strict=True)
        assert sha(geometry_scene)==original['source_scene_sha256'],'Unbound geometry baseline'
    report={'status':'QUEUED','owner_pid':os.getpid(),'scope':__doc__,'model_calls':0,
            'physics_steps':0,'source_trace_sha256':sha(trace),'source_scene_sha256':sha(scene),
            'geometry_baseline':str(geometry_scene),'geometry_baseline_sha256':sha(geometry_scene),
            'camera':'/World/Robot/torso_link/PolicyCamera','camera_clipping_override_m':[.01,100.]}
    report['renderer_sha256']=sha(Path(__file__))
    (out/'renderer_snapshot.py').write_bytes(Path(__file__).read_bytes())
    save=lambda:(out/'render.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    import fcntl
    with a.shared_lock.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        import subprocess
        if a.gpu not in (0,1,6,7):raise ValueError('B07 GPU allocation requires0/1/6/7')
        free=int(subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if free<20000:raise RuntimeError('GPU busy;no concurrent replay startup')
        from isaacsim import SimulationApp
        app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=a.gpu,physics_gpu=a.gpu,
                               create_new_stage=False,limit_cpu_threads=6))
        try:
            import numpy as np
            from scipy.spatial.transform import Rotation
            from pxr import Usd,UsdGeom,UsdPhysics,Gf
            import omni.usd,omni.replicator.core as rep
            from PIL import Image
            stage=Usd.Stage.Open(str(geometry_scene));assert stage
            if a.dual_view:
                import build_v2d_sports_g1_scene as framing
                if original.get('id') not in (*range(454,501),605,606,607):raise ValueError('Explicit B07 replay framing required')
                report['overview_framing_override']=framing.configure_overview_camera(stage)
                helper=Path(framing.__file__);(out/'framing_helper_snapshot.py').write_bytes(helper.read_bytes())
                report['framing_helper_sha256']=sha(helper)
            # Live episode snapshots can include Kit's transient SDG graphs.
            # Recreate rendering infrastructure, preserving /World geometry.
            for path in ('/Render','/Replicator'):
                if stage.GetPrimAtPath(path):stage.RemovePrim(path)
            for prim in list(stage.Traverse()):
                if prim.IsA(UsdPhysics.Joint) or prim.IsA(UsdPhysics.Scene):prim.SetActive(False)
                if prim.HasAPI(UsdPhysics.ArticulationRootAPI):prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
            camera=UsdGeom.Camera(stage.GetPrimAtPath(report['camera']));assert camera
            report['original_clipping_range']=list(camera.GetClippingRangeAttr().Get())
            camera.CreateClippingRangeAttr(Gf.Vec2f(.01,100.))
            with tempfile.TemporaryDirectory(prefix='b07_camera_',dir='/dev/shm') as directory:
                path=Path(directory)/'replay.usdc';stage.Export(str(path))
                ctx=omni.usd.get_context();ctx.open_stage(str(path))
                for _ in range(5):app.update()
                stage=ctx.get_stage()
                with np.load(trace,allow_pickle=False) as z:x={key:z[key].copy() for key in z.files}
                paths=list(x['body_paths']);ops={}
                for path in paths:
                    xf=UsdGeom.Xformable(stage.GetPrimAtPath(str(path)));xf.ClearXformOpOrder()
                    xf.SetResetXformStack(True);ops[path]=xf.AddTransformOp(opSuffix='measured_camera_replay')
                product=rep.create.render_product(report['camera'],(640,480))
                rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product]);frames=[]
                report['status']='RENDERING';save()
                for label,i in [('initial',0),('terminal',len(x['time_s'])-1)]:
                    for j,path in enumerate(paths):
                        T=np.eye(4);T[:3,:3]=Rotation.from_quat(x['body_quaternion_wxyz'][i,j][[1,2,3,0]]).as_matrix()
                        T[:3,3]=x['body_position_m'][i,j];ops[path].Set(Gf.Matrix4d(T.T.tolist()))
                    rep.orchestrator.step(rt_subframes=4,delta_time=0.,pause_timeline=True)
                    path=out/(label+'.png');Image.fromarray(np.asarray(rgb.get_data(),dtype=np.uint8)[...,:3]).save(path)
                    frames.append({'file':path.name,'sha256':sha(path),'measured_time_s':float(x['time_s'][i])})
                if a.video:
                    import subprocess,imageio_ffmpeg
                    from PIL import ImageDraw,ImageFont
                    overview=rep.create.render_product('/World/Cameras/Overview',(960,720))
                    movie=rep.AnnotatorRegistry.get_annotator('rgb');movie.attach([overview])
                    indices=video_sample_indices(x['time_s'],15);video=out/'measured_replay.mp4';width=1920 if a.dual_view else 960
                    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
                    with (out/'ffmpeg.log').open('w') as log:
                        ff=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-v','error','-f','rawvideo',
                            '-pix_fmt','rgb24','-s',f'{width}x720','-r','15','-i','-','-an','-c:v','libx264','-crf','20','-pix_fmt','yuv420p',str(video)],stdin=subprocess.PIPE,stderr=log)
                        for i in indices:
                            for j,path in enumerate(paths):
                                T=np.eye(4);T[:3,:3]=Rotation.from_quat(x['body_quaternion_wxyz'][i,j][[1,2,3,0]]).as_matrix()
                                T[:3,3]=x['body_position_m'][i,j];ops[path].Set(Gf.Matrix4d(T.T.tolist()))
                            rep.orchestrator.step(rt_subframes=4,delta_time=0.,pause_timeline=True)
                            overview_frame=Image.fromarray(np.asarray(movie.get_data(),dtype=np.uint8)[...,:3])
                            if a.dual_view:
                                frame=Image.new('RGB',(width,720));frame.paste(overview_frame,(0,0))
                                frame.paste(Image.fromarray(np.asarray(rgb.get_data(),dtype=np.uint8)[...,:3]).resize((960,720)),(960,0))
                            else:frame=overview_frame
                            draw=ImageDraw.Draw(frame);draw.rectangle((0,0,width,62),fill=(16,20,27))
                            draw.text((12,6),f"{original.get('id',454)} measured G1 | {original.get('mode','engineering')} | t={x['time_s'][i]:.3f}s | model calls={original.get('model_calls',0)}",font=font,fill='white')
                            diagnostic=original.get('diagnostic_score',{})
                            draw.text((12,34),f"Task={original.get('task_status',diagnostic.get('task_status','NOT_EVALUATED'))} Persona={original.get('persona_status','UNVERIFIED')} Quality={original.get('physical_quality',diagnostic.get('physical_quality','NOT_EVALUATED'))} | NOT source motion",font=font,fill=(255,195,110))
                            if a.dual_view:
                                draw.text((12,66),'Full scene',font=font,fill='black');draw.text((972,66),'Policy head RGB - same measured frame',font=font,fill='black')
                            ff.stdin.write(frame.tobytes())
                        ff.stdin.close();assert ff.wait()==0
                    report.update(video_sha256=sha(video),video_fps=15,video_frames=len(indices),replay_sample_indices=indices,
                                  video_resolution=[width,720],view_layout='overview_plus_policy_head' if a.dual_view else 'overview',
                                  replay_sampling='Nearest measured pose at 15 Hz in elapsed physics time; no pose interpolation',
                                  measured_elapsed_s=float(x['time_s'][-1]-x['time_s'][0]))
                assert sha(scene)==report['source_scene_sha256'] and sha(trace)==report['source_trace_sha256']
                report.update(status='RENDERED_MEASURED_STATE_CAMERA_OVERRIDE',frames=frames,original_artifacts_unchanged=True);save()
        except BaseException:
            import traceback
            report.update(status='RENDER_ERROR',error=traceback.format_exc());save();raise
        finally:app.close()


if __name__=='__main__':main()
