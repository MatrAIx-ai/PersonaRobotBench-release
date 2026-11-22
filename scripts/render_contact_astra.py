"""RTX replay of measured PhysX states, for visual inspection only (no scoring)."""
import argparse,json,os,hashlib,time
from pathlib import Path
import numpy as np
from interaction_evidence import evidence_directory,read_record,record_bytes
from review_camera import fit_review_camera, review_direction
import osqp
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--frames',type=int,default=16);p.add_argument('--video-fps',type=float,default=0.);p.add_argument('--output-root',default='outputs/contact_transfer');p.add_argument('--render-dir',required=True);p.add_argument('--initial-workspace-view',action='store_true',help='Frame the initial task workspace; lost objects may leave the view.')
p.add_argument('--job-root',type=Path,default=ROOT,help='Resolve scene and recorded outputs in an existing prepared job without editing it.')
p.add_argument('--width',type=int,default=1280);p.add_argument('--height',type=int,default=960)
p.add_argument('--renderer',choices=['PathTracing','RaytracedLighting','RealTimePathTracing'],default='PathTracing')
p.add_argument('--anti-aliasing',type=int,choices=[0,1,2,3,4],default=2,help='0 off, 1 TAA, 2 FXAA, 3 DLSS, 4 RTXAA. Default avoids unavailable NGX/DLSS.')
p.add_argument('--samples-per-pixel',type=int,default=64)
p.add_argument('--denoiser',action=argparse.BooleanOptionalAction,default=True)
p.add_argument('--rt-subframes',type=int,default=4)
p.add_argument('--crf',type=int,default=18)
p.add_argument('--time-start',type=float);p.add_argument('--time-end',type=float)
a=p.parse_args()
if a.frames<1 or a.width<16 or a.height<16 or a.width%2 or a.height%2 or a.samples_per_pixel<1 or a.rt_subframes<1 or a.video_fps<0 or not 0<=a.crf<=51:
    p.error('Use positive frames/samples/subframes, even positive dimensions, nonnegative FPS and CRF 0–51.')
ROOT=a.job_root.resolve()
source=evidence_directory(a.tag,str(ROOT/a.output_root))
folder=Path(a.render_dir);folder.mkdir(parents=True,exist_ok=False)
started=time.time()
report=read_record(source,'verification.json');trace=read_record(source,'trace.json')
selected_trace_indices=[i for i,f in enumerate(trace) if (a.time_start is None or f['t']>=a.time_start) and (a.time_end is None or f['t']<=a.time_end)]
assert selected_trace_indices,'Empty diagnostic replay interval'
scene=ROOT/(report.get('scene') or report['parameters']['scene'])/'initial.usda'
source_hashes={name:hashlib.sha256(record_bytes(source,name)).hexdigest() for name in ['verification.json','trace.json']}
source_hashes['scene_sha256']=hashlib.sha256(scene.read_bytes()).hexdigest()
source_hashes['renderer_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
from isaacsim import SimulationApp
gpu=int(os.environ.get('ISAAC_GPU_INDEX','1'))
app=SimulationApp({'headless':True,'width':a.width,'height':a.height,'renderer':a.renderer,'anti_aliasing':a.anti_aliasing,'samples_per_pixel_per_frame':a.samples_per_pixel,'denoiser':a.denoiser,'active_gpu':gpu,'physics_gpu':gpu,'multi_gpu':False,'limit_cpu_threads':8,'create_new_stage':False,'extra_args':['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']})
try:
    import omni.usd,omni.replicator.core as rep,carb.settings
    from pxr import UsdGeom,Gf
    from PIL import Image,ImageDraw,ImageFont
    from interaction_geometry import joint_graph,forward_kinematics,author_pose
    ctx=omni.usd.get_context();ctx.open_stage(str(scene))
    for _ in range(20):app.update()
    # Opening a stage can replace application render settings; reapply explicitly.
    app.reset_render_settings()
    settings=carb.settings.get_settings()
    settings.set('/rtx-transient/post/aa/limitedOps',False)
    settings.set('/rtx/post/motionblur/enabled',False)
    settings.set('/omni/replicator/captureMotionBlur',False)
    stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer());root,graph=joint_graph(stage)
    if report.get('robot_root_calibration'):root=np.array(report['robot_root_calibration'])@root
    camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'));camera.GetFocalLengthAttr().Set(28.)
    camera.GetHorizontalApertureAttr().Set(36.)
    vertical_aperture=36.*a.height/a.width
    camera.GetVerticalApertureAttr().Set(vertical_aperture)
    camera.GetFStopAttr().Set(0.)
    if report.get('scene'):
        spec=json.loads((scene.parent/'scene.json').read_text())
        camera_frames=[trace[selected_trace_indices[0]]] if a.initial_workspace_view else [trace[i] for i in selected_trace_indices]
        points=np.array([obj['position'] for f in camera_frames for name,obj in f['objects'].items() if not name.startswith('crumb_')])
        if spec.get('headphone'):
            points=np.vstack([points,trace[0]['head']['position']])
        framing=fit_review_camera(points,review_direction(spec,root[:3,:3]),aperture=(36.,vertical_aperture))
        framing['view_basis']='authored_cupboard_opening' if spec.get('storage') else 'robot_diagonal'
        if a.initial_workspace_view:framing['view_basis']='initial_workspace_only; lost objects can leave view; measured heights remain overlaid'
        center=np.array(framing['center']);eye=np.array(framing['eye'])
    else:
        center=np.array(trace[0]['objects']['jar']['position'])+[0,0,.05]
        eye=center+root[:3,:3]@np.array([.65,-.45,.30])
        framing={'method':'legacy_jar_camera','eye':eye.tolist(),'center':center.tolist()}
    camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*center),Gf.Vec3d(0,0,1)).GetInverse())
    product=rep.create.render_product('/World/Camera',(a.width,a.height));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
    settings_paths=['/rtx/rendermode','/rtx/post/aa/op','/rtx/pathtracing/spp','/rtx/pathtracing/totalSpp','/rtx/pathtracing/clampSpp','/rtx/pathtracing/optixDenoiser/enabled','/rtx/post/motionblur/enabled','/omni/replicator/captureMotionBlur']
    effective={key:settings.get(key) for key in settings_paths}
    quality={'requested':{'renderer':a.renderer,'anti_aliasing':a.anti_aliasing,'samples_per_pixel':a.samples_per_pixel,'denoiser':a.denoiser,'rt_subframes':a.rt_subframes,'width':a.width,'height':a.height,'video_fps':a.video_fps,'crf':a.crf},'effective':effective,'source_hashes':source_hashes,'scope':'render-only; recorded scene, trace and success scores unchanged'}
    (folder/'render_settings.json').write_text(json.dumps(quality,indent=2))
    print('RENDER_SETTINGS',json.dumps(quality),flush=True)
    try:font=ImageFont.truetype('DejaVuSans.ttf',max(14,a.height//48))
    except OSError:font=ImageFont.load_default()
    line_height=max(20,a.height//36)
    overlay_height=line_height*(3 if a.initial_workspace_view and 'lid' in trace[0]['objects'] else 2)+12
    images=[];indices=np.linspace(selected_trace_indices[0],selected_trace_indices[-1],a.frames).astype(int);manifest=[];writer=None
    max_object_readback_error=0.; max_link_readback_error=0.
    if a.video_fps:
        import subprocess
        class VideoWriter:
            def __init__(self):
                self.error=(folder/'encoder.log').open('w')
                self.proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{a.width}x{a.height}','-r',str(a.video_fps),'-i','-','-an','-c:v','libx264','-threads','2','-crf',str(a.crf),'-pix_fmt','yuv420p','-movflags','+faststart',str(folder/'replay.mp4')],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=self.error)
                self.closed=False
            def append_data(self,array):
                self.proc.stdin.write(np.ascontiguousarray(array).tobytes())
            def close(self):
                if self.closed:return
                self.closed=True
                self.proc.stdin.close()
                code=self.proc.wait(timeout=60);self.error.close()
                if code:raise RuntimeError('Video encoder failed; see encoder.log')
        writer=VideoWriter()
        indices=np.searchsorted([f['t'] for f in trace],np.arange(trace[selected_trace_indices[0]]['t'],trace[selected_trace_indices[-1]]['t'],1/a.video_fps))
    thread=read_record(source,'thread.json') if (source/'thread.json').exists() or (source/'thread.json.gz').exists() else []
    selected=set(np.linspace(0,len(indices)-1,a.frames).astype(int))
    for sequence,idx in enumerate(indices):
        frame_started=time.time()
        f=trace[idx];q=dict(zip(report['joint_names'],f['joint_positions_rad']));expected_links=forward_kinematics(root,graph,q);author_pose(stage,expected_links)
        for name,obj in f['objects'].items():
            prim=stage.GetPrimAtPath('/World/Objects/'+name)
            prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*obj['position']))
            w,x,y,z=obj['quaternion_wxyz'];prim.GetAttribute('xformOp:orient').Set(Gf.Quatf(w,Gf.Vec3f(x,y,z)))
        if f.get('head'):
            prim=stage.GetPrimAtPath('/World/HeadProxy')
            if prim and prim.GetAttribute('xformOp:translate'):
                prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*f['head']['position']))
        # Freeze each measured pose while all configured render samples complete.
        for _ in range(2 if sequence==0 else 1):rep.orchestrator.step(rt_subframes=a.rt_subframes,delta_time=0.,wait_for_render=True)
        # Read back the rendered stage after updates. Targets are computed from
        # saved measured joints, never from the controller's desired joint targets.
        cache=UsdGeom.XformCache()
        for path,pose in expected_links.items():
            actual=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T
            max_link_readback_error=max(max_link_readback_error,float(np.max(np.abs(actual-pose))))
        for name,obj in f['objects'].items():
            actual=cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Objects/'+name)).ExtractTranslation()
            max_object_readback_error=max(max_object_readback_error,float(np.max(np.abs(np.asarray(actual)-obj['position']))))
        assert max_link_readback_error<1e-5 and max_object_readback_error<1e-5, 'Saved measured state/readback mismatch'
        array=np.asarray(rgb.get_data(),dtype=np.uint8)[:,:,:3]
        if sequence==0:
            for _ in range(20):
                if array.size and array.std()>8:break
                rep.orchestrator.step(rt_subframes=a.rt_subframes,delta_time=0.,wait_for_render=True)
                array=np.asarray(rgb.get_data(),dtype=np.uint8)[:,:,:3]
        if sequence==0:
            print('FRAME_DIAGNOSTIC',array.shape,float(array.std()),int(array.min()),int(array.max()),flush=True)
            Image.fromarray(array).save(folder/'first_capture.png')
        assert array.std()>8, 'Rendered frame lacks visual content'
        assert array.shape==(a.height,a.width,3),f'Unexpected capture dimensions: {array.shape}'
        image=Image.fromarray(array);draw=ImageDraw.Draw(image);draw.rectangle((0,0,a.width,overlay_height),fill='black');draw.text((10,6),f"Measured PhysX state replay | t={f['t']:.2f}s",fill='white',font=font)
        if f.get('phase'):draw.text((10,line_height+6),f['phase'],fill='white',font=font)
        if thread:
            state=min(thread,key=lambda x:abs(x['t']-f['t']));draw.text((10,line_height+6),f"{state['phase']} | turns={state['angle_rad']/(2*np.pi):.3f} | axial travel={state['travel_m']*1000:.1f} mm | thread={state['engaged']}",fill='white',font=font)
        if a.initial_workspace_view and 'lid' in f['objects']:
            lid=f['objects']['lid'];draw.text((10,line_height*2+6),f"Initial workspace camera | lid height={lid['position'][2]:.3f} m | hand contact={lid['hand_contact_N']:.2f} N",fill='white',font=font)
        if writer:writer.append_data(np.array(image))
        if sequence<4 or sequence%24==0:print('RENDER_PROGRESS',sequence+1,len(indices),round(time.time()-started,2),'frame_seconds',round(time.time()-frame_started,3),flush=True)
        if sequence in selected:
            dest=folder/f"frame_{idx:05d}.png";image.save(dest);images.append(image);manifest.append({'t':f['t'],'path':dest.name})
    if writer:writer.close()
    images[0].save(folder/'preview.gif',save_all=True,append_images=images[1:],duration=300,loop=0)
    thumbnail_width=320;thumbnail_height=round(thumbnail_width*a.height/a.width)
    sheet=Image.new('RGB',(thumbnail_width*4,thumbnail_height*((len(images)+3)//4)),(25,25,25))
    for i,im in enumerate(images):sheet.paste(im.resize((thumbnail_width,thumbnail_height),Image.Resampling.LANCZOS),((i%4)*thumbnail_width,(i//4)*thumbnail_height))
    sheet.save(folder/'contact_sheet.jpg')
    quality['effective_after_render']={key:settings.get(key) for key in settings_paths}
    quality['elapsed_seconds']=time.time()-started
    quality['rendered_frames']=len(indices)
    for name,digest in source_hashes.items():
        if name.endswith('.json'):assert hashlib.sha256(record_bytes(source,name)).hexdigest()==digest, f'Source evidence changed: {name}'
    assert hashlib.sha256(scene.read_bytes()).hexdigest()==source_hashes['scene_sha256'],'Source scene changed'
    (folder/'render_settings.json').write_text(json.dumps(quality,indent=2))
    (folder/'render_manifest.json').write_text(json.dumps({'scope':'measured state replay only; no resimulation or score changes','camera':framing,'frames':manifest,'render_settings':quality},indent=2))
    def file_hash(name):
        path=source/name
        if not path.exists():path=source/(name+'.gz')
        return hashlib.sha256(path.read_bytes()).hexdigest()
    (folder/'render_verification.json').write_text(json.dumps(dict(
        status='PASS_SAVED_STATE_RENDER', trace_sha256=file_hash('trace.json'),
        verification_sha256=file_hash('verification.json'), frames=len(indices), requested_time_interval=[a.time_start,a.time_end],
        max_link_matrix_readback_error=max_link_readback_error,
        max_object_translation_readback_error_m=max_object_readback_error,
        video_sha256=hashlib.sha256((folder/'replay.mp4').read_bytes()).hexdigest() if writer else None,
        snapshots=manifest, scope='FK from saved measured joints and measured object poses; source motion excluded'),indent=2))
    print('TRACE_RENDER_PASS',a.tag,len(images),flush=True)
except BaseException:
    import traceback
    (folder/'render_error.txt').write_text(traceback.format_exc())
    print(traceback.format_exc(),flush=True)
    if 'writer' in globals() and writer:writer.close()
    raise
finally:app.close()
