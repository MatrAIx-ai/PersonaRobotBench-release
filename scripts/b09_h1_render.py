"""Render saved measured H1 rigid-body poses with independent stage readback."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
p.add_argument('--assets',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
trace=json.loads((a.run/'trace.json').read_text());report=json.loads((a.run/'verification.json').read_text())
assert trace and report['body_paths']
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'width':960,'height':720,'renderer':'RaytracedLighting',
    'active_gpu':0,'physics_gpu':0,'multi_gpu':False,'limit_cpu_threads':8,
    'extra_args':['--/renderer/multiGpu/enabled=false']})
writer=None
try:
    import omni.usd
    import omni.replicator.core as rep
    from pxr import UsdGeom,UsdLux,Gf
    from PIL import Image,ImageDraw
    from scipy.spatial.transform import Rotation
    from interaction_geometry import author_pose
    stage=omni.usd.get_context().get_stage()
    robot=stage.DefinePrim('/World/H1','Xform')
    robot.GetReferences().AddReference(str(a.assets/'tree/Isaac/Robots/Unitree/H1/h1.usd'))
    robot.GetVariantSets().GetVariantSet('Physics').SetVariantSelection('Physx')
    ground=UsdGeom.Cube.Define(stage,'/World/Ground');ground.GetSizeAttr().Set(1.)
    ground.AddScaleOp().Set(Gf.Vec3f(30,10,.1));ground.AddTranslateOp().Set(Gf.Vec3f(0,0,-.05))
    ground.GetDisplayColorAttr().Set([Gf.Vec3f(.35,.4,.45)])
    light=UsdLux.DomeLight.Define(stage,'/World/Light');light.GetIntensityAttr().Set(1800.)
    camera=UsdGeom.Camera.Define(stage,'/World/Camera');camera.GetFocalLengthAttr().Set(24.)
    camera.GetHorizontalApertureAttr().Set(36.)
    product=rep.create.render_product('/World/Camera',(960,720));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
    for _ in range(10):app.update()
    indices=np.searchsorted([r['t'] for r in trace],np.arange(trace[0]['t'],trace[-1]['t'],1/6.))
    snapshots=set(np.linspace(0,len(indices)-1,8).astype(int));images=[];manifest=[];max_error=0.
    log=(a.out/'encoder.log').open('w')
    writer=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x720','-r','6','-i','-','-an','-c:v','libx264','-threads','2','-pix_fmt','yuv420p',str(a.out/'replay.mp4')],stdin=subprocess.PIPE,stderr=log)
    for sequence,idx in enumerate(indices):
        row=trace[int(idx)];poses={}
        for path,pos,q in zip(report['body_paths'],row['body_positions'],row['body_quaternions_wxyz']):
            matrix=np.eye(4);matrix[:3,:3]=Rotation.from_quat([*q[1:],q[0]]).as_matrix();matrix[:3,3]=pos;poses[path]=matrix
        author_pose(stage,poses)
        center=np.array(row['root_position'])+[0,0,-.2];eye=center+[-3,-4,1.8]
        camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*center),Gf.Vec3d(0,0,1)).GetInverse())
        rep.orchestrator.step(rt_subframes=4,delta_time=0.)
        cache=UsdGeom.XformCache()
        for path,expected in poses.items():
            actual=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T
            max_error=max(max_error,float(np.max(np.abs(actual-expected))))
        assert max_error<1e-5, 'Saved measured body pose mismatch'
        array=np.asarray(rgb.get_data(),dtype=np.uint8)[:,:,:3]
        if sequence==0:
            for _ in range(15):
                if array.size and array.std()>8:break
                rep.orchestrator.step(rt_subframes=8,delta_time=0.)
                array=np.asarray(rgb.get_data(),dtype=np.uint8)[:,:,:3]
        assert array.size and array.std()>8, 'Blank replay'
        im=Image.fromarray(array);draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,40),fill='black')
        draw.text((10,10),f"B09 ID {report.get('clip','CONTROL')} | saved measured physics t={row['t']:.2f}s | authored H1 fixture",fill='white')
        writer.stdin.write(np.asarray(im).tobytes())
        if sequence in snapshots:
            name=f'frame_{sequence:04d}.png';im.save(a.out/name);images.append(im)
            manifest.append(dict(path=name,simulation_time_s=row['t'],trace_index=int(idx)))
    writer.stdin.close();assert writer.wait(timeout=60)==0;writer=None;log.close()
    sheet=Image.new('RGB',(960,360))
    for i,im in enumerate(images):sheet.paste(im.resize((240,180)),((i%4)*240,(i//4)*180))
    sheet.save(a.out/'contact_sheet.jpg')
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    result=dict(status='PASS_SAVED_STATE_RENDER',trace_sha256=sha(a.run/'trace.json'),verification_sha256=sha(a.run/'verification.json'),
        video_sha256=sha(a.out/'replay.mp4'),frames=len(indices),snapshots=manifest,max_body_matrix_readback_error=max_error,
        scope='Saved measured rigid-body transforms; no source/reference animation or resimulation')
    (a.out/'render_verification.json').write_text(json.dumps(result,indent=2))
finally:
    if writer is not None:
        writer.stdin.close();writer.wait(timeout=60)
    app.close()
