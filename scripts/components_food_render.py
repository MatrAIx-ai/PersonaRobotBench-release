"""RTX replay of recorded food/board physics, never used to score or resimulate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np


def display_size(value):
    try:
        width, height = map(int, value.lower().split('x'))
        if min(width, height) < 240 or max(width, height) > 4096 or width % 2 or height % 2:
            raise ValueError
        return width, height
    except ValueError:
        raise argparse.ArgumentTypeError('Use even WIDTHxHEIGHT dimensions between 240 and 4096') from None


def apply_native_frame(stage, row):
    """Render measured bodies/tool, never infer a G1 pose from fixture DOFs."""
    from scipy.spatial.transform import Rotation
    from pxr import Gf, UsdGeom
    names = row.get('native_body_paths', [])
    positions = np.asarray(row.get('native_body_positions_m', []), float)
    rotations = np.asarray(row.get('native_body_quaternions_wxyz', []), float)
    if (len(names) < 29 or len(set(names)) != len(names)
            or positions.shape != (len(names), 3) or rotations.shape != (len(names), 4)
            or not np.isfinite(np.r_[positions.ravel(), rotations.ravel()]).all()
            or not np.allclose(np.linalg.norm(rotations, axis=1), 1., atol=1e-4, rtol=0)
            or any(not path.startswith('/World/Robot/') or not stage.GetPrimAtPath(path) for path in names)):
        raise ValueError('Native G1 replay requires complete actual body pose readbacks')
    tool_position = np.asarray(row.get('native_tool_position_m', []), float)
    tool_rotation = np.asarray(row.get('native_tool_quaternion_wxyz', []), float)
    if (tool_position.shape != (3,) or tool_rotation.shape != (4,)
            or not np.isfinite(np.r_[tool_position, tool_rotation]).all()
            or not np.isclose(np.linalg.norm(tool_rotation), 1., atol=1e-4, rtol=0)):
        raise ValueError('Native G1 replay requires the actual full tool pose')
    poses = {}
    for name, position, quaternion in zip([*names, '/World/ToolRobot/wrist'],
            [*positions, tool_position], [*rotations, tool_rotation]):
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat([*quaternion[1:], quaternion[0]]).as_matrix()
        matrix[:3, 3] = position
        poses[name] = matrix
    # Update parents first and recompute their world transform after each write.
    for name in sorted(poses, key=lambda path: (path.count('/'), path)):
        prim = stage.GetPrimAtPath(name)
        parent = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim.GetParent())).T
        local = np.linalg.inv(parent) @ poses[name]
        UsdGeom.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d(local.T.tolist()))


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--report',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--frames',type=int,default=96);p.add_argument('--fps',type=int,default=8)
    p.add_argument('--rt-subframes',type=int,default=2,help='Static render convergence per saved state; does not advance physics')
    p.add_argument('--size',type=display_size,default=(960,720),help='Display resolution only, e.g. 1440x1080')
    p.add_argument('--crf',type=int,default=20,help='H.264 display quality (0..51; lower is sharper)')
    p.add_argument('--spp',type=int,default=0,help='Display-only RTX samples per pixel; 0 preserves the application default')
    p.add_argument('--denoise',action='store_true',help='Enable display-only RTX denoisers')
    a=p.parse_args()
    if a.rt_subframes<1 or a.frames<2 or a.fps<1:p.error('Positive subframes/fps and at least two frames are required')
    if not 0 <= a.crf <= 51:p.error('--crf must be between 0 and 51')
    if a.spp < 0:p.error('--spp must be nonnegative')
    W,H=a.size
    a.out.mkdir(parents=True,exist_ok=False)
    report_path=a.report or a.run/'verification.json'
    trace=json.loads((a.run/'trace.json').read_text());report=json.loads(report_path.read_text())
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,width=W,height=H,renderer='RaytracedLighting',active_gpu=int(os.environ.get('ISAAC_GPU_INDEX','0')),physics_gpu=int(os.environ.get('ISAAC_PHYSICS_GPU_INDEX',os.environ.get('ISAAC_GPU_INDEX','0'))),multi_gpu=False,limit_cpu_threads=8,create_new_stage=False,
        extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']+json.loads(os.environ.get('PRB_ISAAC_EXTRA_ARGS_JSON','[]'))))
    proc=None
    try:
        import omni.usd,omni.replicator.core as rep
        from pxr import Usd,UsdGeom,UsdPhysics,Gf
        from scipy.spatial.transform import Rotation
        from PIL import Image,ImageDraw,ImageFont
        scale=H/720
        try:font=ImageFont.truetype('DejaVuSans.ttf',max(12,round(13*scale)))
        except OSError:font=ImageFont.load_default()
        ctx=omni.usd.get_context();ctx.open_stage(str((a.run/'initial.usda').resolve()))
        for _ in range(8):app.update()
        stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        import carb.settings
        settings=carb.settings.get_settings()
        if a.spp:
            for key in ('/rtx/rtpt/spp','/rtx/pathtracing/spp','/rtx/pathtracing/totalSpp','/rtx/pathtracing/clampSpp'):settings.set_int(key,a.spp)
        if a.denoise:
            settings.set_bool('/rtx/newDenoiser/enabled',True);settings.set_bool('/rtx/pathtracing/optixDenoiser/enabled',True)
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
        board_mode=report['parameters']['clip']==140
        native_g1 = report.get('robot_embodiment') == 'native_43dof_fixed_base_G1'
        hidden=set()
        if native_g1:
            # Converted G1 collision copies overlap its visual meshes. Hide only
            # those copies in the display session; leave the original scene intact.
            for prim in Usd.PrimRange(stage.GetPseudoRoot(),Usd.TraverseInstanceProxies()):
                if str(prim.GetPath()).startswith('/World/Robot/') and prim.HasAPI(UsdPhysics.CollisionAPI):
                    parent=prim.GetParent()
                    hidden.add(str(parent.GetPath()) if parent.IsInstance() else str(prim.GetPath()))
            for path in hidden:
                prim=stage.GetPrimAtPath(path)
                if prim and not prim.IsInstanceProxy():UsdGeom.Imageable(prim).MakeInvisible()
        center=np.array([.84,0.,.84] if board_mode else [.7,.07,1.05 if report['parameters']['clip'] in (113, 121, 123, 126, 128, 131, 133, 161, 168, 171, 173, 181, 183) else .864 if report['parameters']['clip'] in (104, 164, 169) else .871 if report['parameters']['clip'] in (130, 135, 165, 170, 175) else .851])
        robot_origin=(None if native_g1 else np.array(UsdGeom.Xformable(stage.GetPrimAtPath('/World/ToolRobot/base')).GetLocalTransformation().ExtractTranslation()))
        eye=center+([- .40,-.50,.33] if report["parameters"]["clip"] in (113, 121, 123, 126, 128, 131, 133, 161, 168, 171, 173, 181, 183) else [-.60,-.60,.45])
        if native_g1:
            # Stay on the open side of the retained backsplash at x=1.14 m;
            # a camera behind that wall hides the entire manipulation.
            center=np.array([.50,-.10,.85]);eye=center+np.array([.4,-1.6,.9])
        cam=UsdGeom.Camera.Define(stage,'/World/FoodReviewCamera');cam.CreateFocalLengthAttr(36.);cam.CreateHorizontalApertureAttr(36.)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.01,100.))
        cam.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*center),Gf.Vec3d(0,0,1)).GetInverse())
        product=rep.create.render_product(str(cam.GetPath()),(W,H));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
        proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(a.fps),'-i','-','-an','-c:v','libx264','-threads','2','-crf',str(a.crf),'-pix_fmt','yuv420p','-movflags','+faststart',str(a.out/'replay.mp4')],stdin=subprocess.PIPE)
        indices=np.linspace(0,len(trace)-1,a.frames).astype(int);images=[];frames=[]
        time_compression=(trace[-1]['t']-trace[0]['t'])/(a.frames/a.fps)
        for k,index in enumerate(indices):
            row=trace[index]
            for name,obj in row['objects'].items():
                prim=stage.GetPrimAtPath('/World/Objects/'+name);prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*obj['position']))
                w,x,y,z=obj['quaternion_wxyz'];prim.GetAttribute('xformOp:orient').Set(Gf.Quatf(w,Gf.Vec3f(x,y,z)))
            if native_g1:
                apply_native_frame(stage, row)
            else:
                q=row['joint_positions_rad'];origin=robot_origin
                offset=np.zeros(3)
                for name,i in [('x',0),('y',1),('z',2),('wrist',None)]:
                    if i is not None:offset[i]=q[i]
                    prim=stage.GetPrimAtPath('/World/ToolRobot/'+name);prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*(origin+offset)))
                    if name=='wrist':
                        x,y,z,w=Rotation.from_rotvec([0,q[3],0]).as_quat();prim.GetAttribute('xformOp:orient').Set(Gf.Quatf(w,Gf.Vec3f(x,y,z)))
            rep.orchestrator.step(rt_subframes=max(4,a.rt_subframes) if k==0 else a.rt_subframes,delta_time=0.)
            arr=np.asarray(rgb.get_data(),np.uint8)[:,:,:3];assert arr.shape==(H,W,3) and arr.std()>8
            image=Image.fromarray(arr);draw=ImageDraw.Draw(image)
            draw.rectangle((0,0,W,round(92*scale)),fill='black')
            def text(y,value):draw.text((round(10*scale),round(y*scale)),value,fill='white',font=font)
            termination=report.get('termination_reason')
            mode=report['parameters'].get('mode','unknown')
            embodiment='native G1 + mounted tool' if native_g1 else 'mounted Cartesian tool robot'
            title=f"Clip {report['parameters']['clip']} | {mode} | {embodiment} | t={row['t']:.2f}s | playback {time_compression:.1f}x"
            if termination:title+=f' | stop: {termination}'
            text(7,title)
            text(27,'AUTHORED fixed board + rigid slices; no reconstructed human motion; persona N/A' if board_mode else 'AUTHORED coarse material + fixture; not recovered human grasp or continuum cutting')
            state_label=f" | remaining on board: {len(row['board_occupants'])}" if board_mode else f" | broken material bonds: {len(row['broken_joint_paths'])}"
            text(47,row['phase']+state_label)
            retained=row.get('material',{}).get('retained_fraction')
            persona=report.get('persona_checker',{})
            persona_label=('authored preference '+str(persona.get('outcome'))+'; source persona N/A'
                if persona.get('source')=='designed_explicit_preference_not_source_identity'
                else 'reported persona '+str(persona.get('outcome')))
            label=f"Final checker: task {report.get('task_checker',{}).get('outcome')} / {persona_label} | retention {100*retained:.1f}%" if retained is not None else ''
            if board_mode:label=f"Final checker: task {report.get('task_checker',{}).get('outcome')} / persona N/A | board coverage {100*row['residue_fraction']:.1f}%"
            if 'components' in row.get('material',{}):
                label+=f" | current min gap {1000*min(v['gap_m'] for v in row['material']['components'].values()):.2f} mm"
            text(69,label)
            proc.stdin.write(np.asarray(image).tobytes())
            if k in set(np.linspace(0,a.frames-1,12).astype(int)):
                filename=f'frame_{k:03d}.jpg';image.save(a.out/filename);images.append(image);frames.append(dict(t=row['t'],file=filename))
        proc.stdin.close();assert proc.wait(timeout=60)==0;proc=None
        sheet=Image.new('RGB',(960,180*((len(images)+3)//4)),(20,25,30))
        for i,image in enumerate(images):sheet.paste(image.resize((240,180)),((i%4)*240,(i//4)*180))
        sheet.save(a.out/'contact_sheet.jpg');images[-1].save(a.out/'final.png')
        (a.out/'render_manifest.json').write_text(json.dumps(dict(status='PASS_RENDERED_MEASURED_STATES',scope='Visualization only, no score changes',renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),trace_sha256=hashlib.sha256((a.run/'trace.json').read_bytes()).hexdigest(),report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),frames=frames,width=W,height=H,crf=a.crf,source_sim_seconds=trace[-1]['t']-trace[0]['t'],playback_seconds=a.frames/a.fps,time_compression=time_compression,render_settings={key:settings.get(key) for key in ('/rtx/rendermode','/rtx/rtpt/spp','/rtx/pathtracing/spp','/rtx/newDenoiser/enabled','/rtx/pathtracing/optixDenoiser/enabled')}),indent=2)+'\n')
    finally:
        if proc is not None:proc.kill();proc.wait()
        app.close()


if __name__=='__main__':main()
