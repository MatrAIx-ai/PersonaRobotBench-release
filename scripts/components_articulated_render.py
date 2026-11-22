"""Render measured furniture/tool states with physics disabled; never rescore."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from components_articulated import ORIGIN


def display_size(value):
    try:
        width, height = map(int, value.lower().split('x'))
        if min(width, height) < 240 or max(width, height) > 4096 or width % 2 or height % 2:
            raise ValueError
        return width, height
    except ValueError:
        raise argparse.ArgumentTypeError('Use even WIDTHxHEIGHT dimensions between240 and4096') from None


def apply_native_measured_pose(stage, row):
    """Visualize saved native bodies/tool; never derive them from fixture DOFs."""
    from pxr import Gf, UsdGeom
    from scipy.spatial.transform import Rotation
    from pxr import Usd, UsdPhysics
    names=row.get('native_body_paths',[])
    required={str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    if len(names)!=len(set(names)) or set(names)!=required:raise ValueError('Incomplete native body pose trace')
    paths=names+['/World/NativeContactTool']
    positions=np.asarray(row.get('native_body_positions_m',[])+[row.get('native_tool_position_m',[])],float)
    quaternions=np.asarray(row.get('native_body_quaternions_wxyz',[])+[row.get('native_tool_quaternion_wxyz',[])],float)
    if (positions.shape!=(len(paths),3) or quaternions.shape!=(len(paths),4)
            or not np.isfinite(np.r_[positions.ravel(),quaternions.ravel()]).all()
            or not np.allclose(np.linalg.norm(quaternions,axis=1),1.,atol=1e-4,rtol=0)):
        raise ValueError('Incomplete or invalid native pose trace')
    for path,position,quaternion in sorted(zip(paths,positions,quaternions),key=lambda row:(row[0].count('/'),row[0])):
        prim=stage.GetPrimAtPath(path)
        if not prim:raise ValueError('Missing measured native body '+path)
        m=np.eye(4);m[:3,:3]=Rotation.from_quat(np.asarray(quaternion)[[1,2,3,0]]).as_matrix();m[:3,3]=position
        parent=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim.GetParent())).T
        UsdGeom.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d((np.linalg.inv(parent)@m).T.tolist()))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',type=int,default=72);p.add_argument('--fps',type=int,default=8)
    p.add_argument('--size',type=display_size,default=(960,720))
    p.add_argument('--crf',type=int,default=20)
    p.add_argument('--rt-subframes',type=int,default=2)
    p.add_argument('--spp',type=int,default=0)
    p.add_argument('--denoise',action='store_true')
    a=p.parse_args()
    if a.frames<2 or a.fps<1 or a.rt_subframes<1 or not 0<=a.crf<=51 or a.spp<0:p.error('Invalid display frame, rate or quality setting')
    W,H=a.size;a.out.mkdir(parents=True,exist_ok=False)
    trace=json.loads((a.run/'trace.json').read_text());report=json.loads((a.run/'verification.json').read_text());spec=json.loads((a.run/'scene.json').read_text())
    from isaacsim import SimulationApp
    gpu=int(os.environ.get('ISAAC_GPU_INDEX','0'));app=SimulationApp(dict(headless=True,width=W,height=H,renderer='RaytracedLighting',multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,limit_cpu_threads=8,create_new_stage=False,
        extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']))
    proc=None
    try:
        import omni.usd,omni.replicator.core as rep
        from pxr import Usd,UsdGeom,UsdPhysics,Gf
        from PIL import Image,ImageDraw,ImageFont
        import carb.settings
        settings=carb.settings.get_settings()
        if a.spp:
            for key in ('/rtx/rtpt/spp','/rtx/pathtracing/spp','/rtx/pathtracing/totalSpp','/rtx/pathtracing/clampSpp'):settings.set_int(key,a.spp)
        if a.denoise:
            settings.set_bool('/rtx/newDenoiser/enabled',True);settings.set_bool('/rtx/pathtracing/optixDenoiser/enabled',True)
        scale=H/720
        try:font=ImageFont.truetype('DejaVuSans.ttf',max(12,round(13*scale)))
        except OSError:font=ImageFont.load_default()
        ctx=omni.usd.get_context();ctx.open_stage(str((a.run/'initial.usda').resolve()))
        for _ in range(8):app.update()
        stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
        native='native_g1' in spec
        if native:
            hidden=set()
            for prim in Usd.PrimRange(stage.GetPseudoRoot(),Usd.TraverseInstanceProxies()):
                if str(prim.GetPath()).startswith('/World/Robot/') and prim.HasAPI(UsdPhysics.CollisionAPI):
                    parent=prim.GetParent();hidden.add(str(parent.GetPath()) if parent.IsInstance() else str(prim.GetPath()))
            for path in hidden:
                prim=stage.GetPrimAtPath(path)
                if prim and not prim.IsInstanceProxy():UsdGeom.Imageable(prim).MakeInvisible()
        center=np.array([.5,0.,.85]);eye=center+np.array([1.1,-1.0,.65])
        camera=UsdGeom.Camera.Define(stage,'/World/ReviewCamera');camera.CreateFocalLengthAttr(36.);camera.CreateHorizontalApertureAttr(36.)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01,100.));camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*center),Gf.Vec3d(0,0,1)).GetInverse())
        product=rep.create.render_product(str(camera.GetPath()),(W,H));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
        proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(a.fps),'-i','-','-an','-c:v','libx264','-threads','2','-crf',str(a.crf),'-pix_fmt','yuv420p','-movflags','+faststart',str(a.out/'replay.mp4')],stdin=subprocess.PIPE)
        images=[];frames=[];chosen=set(np.linspace(0,a.frames-1,9).astype(int))
        time_compression=(trace[-1]['t']-trace[0]['t'])/(a.frames/a.fps)
        for k,index in enumerate(np.linspace(0,len(trace)-1,a.frames).astype(int)):
            row=trace[index];leaf=stage.GetPrimAtPath('/World/Furniture/leaf')
            leaf.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*row['leaf_position']))
            w,x,y,z=row['leaf_quaternion_wxyz'];leaf.GetAttribute('xformOp:orient').Set(Gf.Quatf(w,Gf.Vec3f(x,y,z)))
            if native:apply_native_measured_pose(stage,row)
            else:
                offset=np.zeros(3)
                for i,name in enumerate(['x','y','z']):
                    offset[i]=row['robot_q'][i];stage.GetPrimAtPath('/World/ToolRobot/'+name).GetAttribute('xformOp:translate').Set(Gf.Vec3d(*(ORIGIN+offset)))
            rep.orchestrator.step(rt_subframes=max(4,a.rt_subframes) if k==0 else a.rt_subframes,delta_time=0.)
            arr=np.asarray(rgb.get_data(),np.uint8)[:,:,:3]
            if arr.shape!=(H,W,3) or arr.std()<8:raise RuntimeError('Rendered frame lacks scene content')
            image=Image.fromarray(arr);d=ImageDraw.Draw(image);d.rectangle((0,0,W,round(76*scale)),fill='black')
            def text(y,value):d.text((round(10*scale),round(y*scale)),value,fill='white',font=font)
            text(7,f"ID {spec['number']} | {spec['source_sample']['sample_id']} | {spec['task_group']} | t={row['t']:.2f}s | playback {time_compression:.1f}x")
            text(28,'AUTHORED furniture + '+('fixed-base G1 mounted probe' if native else 'Cartesian contact tool')+'; source motion not reconstructed; persona N/A')
            text(49,f"{row['phase']} | joint {row['joint_position']:.3f} {spec['unit']} | task {report['task_checker']['outcome']}")
            proc.stdin.write(np.asarray(image).tobytes())
            if k in chosen:
                file=f'frame_{k:03d}.jpg';image.save(a.out/file);images.append(image);frames.append(dict(t=row['t'],file=file))
        proc.stdin.close();code=proc.wait(timeout=60);proc=None
        if code:raise RuntimeError('Video encoder failed')
        sheet=Image.new('RGB',(960,240*3),(20,20,20))
        for i,im in enumerate(images):sheet.paste(im.resize((320,240)),((i%3)*320,(i//3)*240))
        sheet.save(a.out/'contact_sheet.jpg');images[-1].save(a.out/'final.png')
        sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        (a.out/'render_manifest.json').write_text(json.dumps(dict(status='PASS_RENDERED_MEASURED_STATES',scope='Measured state visualization, not new physics',
            frames=frames,trace_sha256=sha(a.run/'trace.json'),report_sha256=sha(a.run/'verification.json'),renderer_sha256=sha(Path(__file__)),
            source_sim_seconds=trace[-1]['t']-trace[0]['t'],playback_seconds=a.frames/a.fps,time_compression=time_compression,
            width=W,height=H,crf=a.crf,render_settings={key:settings.get(key) for key in
                ('/rtx/rendermode','/rtx/rtpt/spp','/rtx/pathtracing/spp','/rtx/newDenoiser/enabled','/rtx/pathtracing/optixDenoiser/enabled')}),indent=2)+'\n')
    finally:
        if proc:proc.kill();proc.wait()
        app.close()


if __name__=='__main__':main()
