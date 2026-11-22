"""Render saved measured poses of the nested G1 + Sharpa articulation; never resimulate or change scores.

Same outputs as components_hands_render.py. Each body's scale is read once from
the unmodified stage: reading it back from the previous frame, as that script
does, feeds rounding errors through the 10-level G1 link chain and grows them
every frame, which corrupted a replay of this scene after about 10 seconds.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import traceback
import numpy as np
from scipy.spatial.transform import Rotation


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--fps',type=float,default=12);p.add_argument('--final-only',action='store_true')
    p.add_argument('--view',choices=('scene','front','body'),default='scene',
                   help='front: frontal review camera on the head and upper torso, for signs at the face. body: the scene camera '
                        'from a quarter further away and aimed lower, for signs made in front of the abdomen.')
    p.add_argument('--renderer',choices=('RealTimePathTracing','RaytracedLighting','RayTracedLighting','PathTracing'),default='RealTimePathTracing',
                   help='Display renderer only. RayTracedLighting is accepted as a legacy alias for the SDK spelling RaytracedLighting.')
    p.add_argument('--subframes',type=int,default=8,help='Render sub-frames per output frame (more: less noise, less temporal ghosting).')
    p.add_argument('--spp',type=int,default=0,help='Display only: samples per pixel per frame for the path-tracing modes (0 keeps the app default).')
    p.add_argument('--denoise',action='store_true',help='Display only: enable the RTX denoisers (newDenoiser for real-time path tracing, OptiX for path tracing).')
    p.add_argument('--no-key-light',action='store_true',help='Display only: hide the distant key light, leaving the dome light (no hard shadows).')
    p.add_argument('--robot-material',action='store_true',help='Display only: bind a plain grey UsdPreviewSurface to /World/Robot (the converted G1 meshes carry no material).')
    p.add_argument('--size',default='960x720',help='Display only: output width x height in pixels; the caption scales with it.')
    p.add_argument('--crf',type=int,default=20,help='Display only: H.264 quality of replay.mp4 (lower: sharper and larger).')
    p.add_argument('--clean-copy',action='store_true',help='Display only: also write replay_clean.mp4, the same frames without the caption bar.')
    p.add_argument('--label',default='Authored robot test scene; original NTU finger/nail annotations are unavailable.',
                   help='Scope caption only; never changes the saved trace or scores.')
    a=p.parse_args()
    if a.renderer=='RayTracedLighting':a.renderer='RaytracedLighting'
    a.out.mkdir(parents=True,exist_ok=False);W,H=(int(v) for v in a.size.split('x'))
    trace=json.loads((a.run/'trace.json').read_text());verification=json.loads((a.run/'verification.json').read_text())
    import osqp
    from isaacsim import SimulationApp
    gpu=int(os.getenv('ISAAC_GPU_INDEX','0'));app=SimulationApp({'headless':True,'width':W,'height':H,'renderer':a.renderer,'anti_aliasing':2,'active_gpu':gpu,'physics_gpu':gpu,'multi_gpu':False,'limit_cpu_threads':8,'create_new_stage':False,'extra_args':['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']})
    proc=clean=None;failed=None
    try:
        import omni.usd,omni.replicator.core as rep
        import carb.settings
        from pxr import Usd,UsdGeom,UsdPhysics,Gf
        from PIL import Image,ImageDraw,ImageFont
        ctx=omni.usd.get_context();ctx.open_stage(str((a.run/'initial.usda').resolve()))
        for _ in range(30):app.update()
        stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        settings=carb.settings.get_settings();app.reset_render_settings()
        settings.set('/rtx/rendermode',a.renderer);settings.set_bool('/rtx-transient/post/aa/limitedOps',False)
        settings.set_int('/rtx/post/aa/op',2);settings.set_bool('/rtx-transient/dlssg/enabled',False)
        # Explicitly exclude collision-guide instances in this render session;
        # original assets, physical trace, and scores stay unchanged.
        # Display only: the converted G1 asset instances every link twice, as the visual mesh and as its convex-hull
        # collision copy, which z-fight into speckle; collision copies and guide markers are hidden in the session layer.
        hidden=set()
        for prim in Usd.PrimRange(stage.GetPseudoRoot(),Usd.TraverseInstanceProxies()):
            path=str(prim.GetPath());guide=prim.GetAttribute('purpose').Get()=='guide'
            collision=prim.HasAPI(UsdPhysics.CollisionAPI) and (path.startswith('/World/Robot/') or (path.startswith('/World/Hand/') and guide))
            if not (collision or guide):continue
            parent=prim.GetParent()
            hidden.add(str(parent.GetPath()) if parent.IsInstance() else path)
        # Display only: the G1 asset keeps its stock rubber hand under each wrist (a visual mesh with no collider or mass); on a side
        # that carries a mounted Sharpa hand it showed through that hand in every replay (website review, 2026-10-27).
        sides=('right','left') if json.loads((a.run/'scene.json').read_text()).get('two_hands') else ('right',)
        stock=sorted(str(p.GetPath()) for p in stage.Traverse() if p.GetName() in {f'{s}_rubber_hand' for s in sides} and str(p.GetPath()).startswith('/World/Robot/'))
        for path in sorted(hidden)+stock:
            target=stage.GetPrimAtPath(path)
            if target and not target.IsInstanceProxy():UsdGeom.Imageable(target).MakeInvisible()
        if a.spp:
            for key in ('/rtx/rtpt/spp','/rtx/pathtracing/spp','/rtx/pathtracing/totalSpp','/rtx/pathtracing/clampSpp'):settings.set_int(key,a.spp)
        if a.denoise:
            settings.set_bool('/rtx/newDenoiser/enabled',True);settings.set_bool('/rtx/pathtracing/optixDenoiser/enabled',True)
        print('render session: hidden prims',len(hidden),'stock hands hidden',len(stock),'renderer',settings.get('/rtx/rendermode'),'spp',settings.get('/rtx/rtpt/spp'),settings.get('/rtx/pathtracing/spp'),'denoiser',settings.get('/rtx/newDenoiser/enabled'),flush=True)
        if a.no_key_light:
            UsdGeom.Imageable(stage.GetPrimAtPath('/World/KeyLight')).MakeInvisible()
        if a.robot_material:
            from pxr import UsdShade,Sdf
            mat=UsdShade.Material.Define(stage,'/World/Robot/DisplayMaterial');sh=UsdShade.Shader.Define(stage,'/World/Robot/DisplayMaterial/Surface')
            sh.CreateIdAttr('UsdPreviewSurface');sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set((.72,.72,.74))
            sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.45);sh.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(.1)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
            UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath('/World/Robot')).Bind(mat)
        if a.view in ('front','body'):
            # Review camera in the torso frame (session layer only); trace and scores are untouched. front: frontal. body: along
            # the scene camera's line of sight, 1.25 times as far from a point 7 cm lower, so that the frame reaches from the
            # top of the head to 45 cm below the shoulder line (the scene camera ends 30 cm below it).
            links=json.loads((a.run/'scene.json').read_text())['links'];cache=UsdGeom.XformCache()
            pose=lambda path:np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T
            axes=pose(links['torso_link'])[:3,:3];center=np.mean([pose(links[f'{s}_shoulder_pitch_link'])[:3,3] for s in ('left','right')],axis=0)
            look,eye=((center+axes@np.array([.1,0.,.1]),center+axes@np.array([1.1,0.,.22])) if a.view=='front' else
                      (center+axes@np.array([.15,-.06,-.05]),center+axes@np.array([1.2125,-.885,.1])))
            UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera')).MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*look),Gf.Vec3d(0,0,1)).GetInverse())
        product=rep.create.render_product('/World/Camera',(W,H));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
        encode=lambda name:subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(a.fps),'-i','-','-an','-c:v','libx264','-threads','2','-crf',str(a.crf),'-pix_fmt','yuv420p','-movflags','+faststart',str(a.out/name)],stdin=subprocess.PIPE)
        proc=encode('replay.mp4');clean=encode('replay_clean.mp4') if a.clean_copy else None
        # The caption scales with the frame (designed at 960x720); a TrueType face stays sharp at larger sizes.
        k=H/720;font=ImageFont.load_default()
        if Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf').exists():font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',max(11,round(13*k)))
        ts=np.array([f['t'] for f in trace]);indices=np.searchsorted(ts,np.arange(ts[0],ts[-1]+.001,1/a.fps)).clip(0,len(ts)-1)
        if a.final_only:indices=np.array([len(trace)-1])
        selected=set(np.linspace(0,len(indices)-1,8).astype(int));shots=[];records=[]
        initial=UsdGeom.XformCache()
        bodies=list(trace[0]['bodies'])
        scale0={name:np.linalg.norm(np.asarray(initial.GetLocalToWorldTransform(stage.GetPrimAtPath(name))).T[:3,:3],axis=0) for name in bodies}
        static={str(stage.GetPrimAtPath(name).GetParent().GetPath()):np.asarray(initial.GetLocalToWorldTransform(stage.GetPrimAtPath(name).GetParent())).T
                for name in bodies}
        for seq,index in enumerate(indices):
            f=trace[index];world={}
            for name,pose in f['bodies'].items():
                m=np.eye(4);m[:3,:3]=Rotation.from_quat(np.array(pose['quaternion_wxyz'])[[1,2,3,0]]).as_matrix()@np.diag(scale0[name]);m[:3,3]=pose['position'];world[name]=m
            local={}
            for name,m in world.items():
                parentname=str(stage.GetPrimAtPath(name).GetParent().GetPath())
                # Body parents use this frame's measured pose; other parents never move.
                pm=world[parentname] if parentname in world else static[parentname]
                local[name]=np.linalg.inv(pm)@m
            for name,m in local.items():UsdGeom.Xformable(stage.GetPrimAtPath(name)).MakeMatrixXform().Set(Gf.Matrix4d(m.T.tolist()))
            rep.orchestrator.step(rt_subframes=a.subframes,delta_time=0.)
            data=np.asarray(rgb.get_data(),dtype=np.uint8)[:,:,:3]
            if data.std()<8:raise RuntimeError('Rendered frame lacks scene content')
            if clean:clean.stdin.write(np.ascontiguousarray(data).tobytes())
            im=Image.fromarray(data);d=ImageDraw.Draw(im);d.rectangle((0,0,W,round(74*k)),fill='black')
            d.text((round(12*k),round(8*k)),f"Clip {verification['clip_id']} | MEASURED PHYSX REPLAY | t={f['t']:.2f}s | {f['phase']}",fill='white',font=font)
            # A model that never finished leaves termination instead of autonomous_status (decision budget exhausted).
            d.text((round(12*k),round(29*k)),f"Native task: {verification['task_outcome']} | Native persona: {verification.get('persona',{}).get('outcome','N/A')} | {verification.get('autonomous_status') or verification.get('termination','-')}",fill='white',font=font)
            d.text((round(12*k),round(50*k)),a.label,fill='white',font=font)
            proc.stdin.write(np.ascontiguousarray(im).tobytes())
            if seq in selected:
                name=f'frame_{seq:04d}.png';im.save(a.out/name);shots.append(im);records.append({'t':f['t'],'trace_index':int(index),'path':name})
        proc.stdin.close();code=proc.wait(timeout=600);proc=None
        if clean:clean.stdin.close();code=code or clean.wait(timeout=600);clean=None
        if code:raise RuntimeError('ffmpeg encode failed')
        sheet=Image.new('RGB',(960,360),(30,30,30))
        for i,im in enumerate(shots):sheet.paste(im.resize((240,180)),((i%4)*240,(i//4)*180))
        sheet.save(a.out/'contact_sheet.jpg');shots[-1].save(a.out/'final.png')
        (a.out/'render_manifest.json').write_text(json.dumps({'status':'PASS','scope':'saved measured physical poses only; no success override',
            'source_sha256':{n:hashlib.sha256((a.run/n).read_bytes()).hexdigest() for n in ('trace.json','verification.json','initial.usda')},
            'renderer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'view':a.view,'renderer':a.renderer,'subframes':a.subframes,'robot_material':a.robot_material,'no_key_light':a.no_key_light,'spp':a.spp,'denoise':a.denoise,'size':[W,H],'crf':a.crf,'clean_copy':a.clean_copy,
            'video_sha256':hashlib.sha256((a.out/'replay.mp4').read_bytes()).hexdigest(),
            'scope_label':a.label,
            'final_frame_only':a.final_only,'render_settings':{k:settings.get(k) for k in ('/rtx/rendermode','/rtx/post/aa/op','/rtx-transient/dlssg/enabled','/rtx/rtpt/spp','/rtx/pathtracing/spp','/rtx/newDenoiser/enabled','/rtx/pathtracing/optixDenoiser/enabled')},
            'hidden_collision_guide_instances':sorted(hidden),'hidden_stock_hands':stock,'frames':records,'video_frames':len(indices),'fps':a.fps},indent=2))
    except BaseException:
        failed=traceback.format_exc();(a.out/'render_error.txt').write_text(failed);raise
    finally:
        for stream in (proc,clean):
            if stream:stream.stdin.close();stream.wait(timeout=30)
        # Kit's fast shutdown otherwise exits 0 even after an error (an empty 262-byte replay of HELP 343 reported exit 0).
        app.close(exit_code=1 if failed else 0)


if __name__=='__main__':main()
