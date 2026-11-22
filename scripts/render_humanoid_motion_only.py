#!/usr/bin/env python3
"""Inspect source-bound humanoid motion on a neutral background, without scenery.

The camera and actor illumination are authored for inspection. No floor, room,
source environment reconstruction, dynamic controller or contact is created.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time
import traceback
import numpy as np
from scipy.spatial.transform import Rotation
from humanoid_source_retarget import load_humanoid_tracks,artifact
from scene_motion_tracks import bind_tracks,sha256
from render_reference_motion import close_render_resources,persist_report_before_app_close,verify_exported_animation
from render_source_scene_motion import look_at


def inspection_camera(tracks,width,height):
    """One fixed whole-sequence view; the actor remains in its original world."""
    if min(width,height)<=0:raise ValueError('Invalid image dimensions')
    points=np.concatenate([x.positions.reshape(-1,3) for x in tracks.actors.values()])
    if not np.isfinite(points).all():raise ValueError('Nonfinite actor bounds')
    low,high=points.min(0),points.max(0);center=(low+high)/2
    radius=float(np.linalg.norm(high-low)/2+.28)
    base=tracks.actors[tracks.metadata.get('humanoid_actor_key','g1')];root=base.link_names.index('pelvis')
    rotation=Rotation.from_quat(base.quaternions_wxyz[:,root],scalar_first=True).mean().as_matrix()
    direction=rotation[:,0]+.23*rotation[:,1]+.10*rotation[:,2];direction/=np.linalg.norm(direction)
    horizontal_aperture=20.955;focal=18.;vertical_aperture=horizontal_aperture*height/width
    half_fov=np.arctan(min(horizontal_aperture,vertical_aperture)/(2*focal))
    distance=radius/np.sin(half_fov)*1.15
    pose=look_at(center+distance*direction,center,rotation[:,2])
    return pose,{'kind':'authored_full_body_inspection_camera','source_camera_recovered':False,
        'pose_xyzw':pose.tolist(),'target_world_m':center.tolist(),'whole_sequence_link_bounds_m':[low.tolist(),high.tolist()],
        'visual_margin_m':.28,'focal_length_mm':focal,'horizontal_aperture_mm':horizontal_aperture,
        'vertical_aperture_mm':vertical_aperture,'world_motion_modified':False}


def hide_replaced_stock_visuals(stage,tracks,roots,animator):
    """Only replace the two original rubber palms, retaining wrist body links."""
    from pxr import Usd,UsdGeom
    hidden=[]
    for name,actor in tracks.actors.items():
        tokens=actor.provenance.get('hidden_visual_prim_name_tokens',[])
        if not isinstance(tokens,list) or len(tokens)!=len(set(tokens)) or any(x not in {'left_rubber_hand','right_rubber_hand'} for x in tokens):
            raise ValueError('Only explicitly replaced G1 stock palms may be hidden')
        for token in tokens:
            matches=[p for p in Usd.PrimRange(stage.GetPrimAtPath(roots[name])) if p.GetName()==token and UsdGeom.Imageable(p)]
            outer=[p for p in matches if not any(p!=q and p.GetPath().HasPrefix(q.GetPath()) for q in matches)]
            if len(outer)!=1 or str(outer[0].GetPath()) in animator.prim_paths[name].values():
                raise ValueError('Stock palm replacement must identify one non-body visual subtree')
            UsdGeom.Imageable(outer[0]).MakeInvisible();hidden.append(str(outer[0].GetPath()))
    return hidden


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--humanoid-evidence',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--camera-distance-scale',type=float,default=1.,
                        help='Authored inspection camera distance only, in [0.7,1]; source motion is unchanged')
    parser.add_argument('--width',type=int,default=960);parser.add_argument('--height',type=int,default=720)
    args=parser.parse_args()
    if min(args.width,args.height)<240 or args.width%2 or args.height%2 or not shutil.which('ffmpeg'):
        parser.error('Require ffmpeg and even image dimensions >=240')
    if not np.isfinite(args.camera_distance_scale) or not .7<=args.camera_distance_scale<=1:
        parser.error('Camera distance scale must be in [0.7,1]')
    tracks=load_humanoid_tracks(args.humanoid_evidence)
    pose,camera_spec=inspection_camera(tracks,args.width,args.height)
    center=np.asarray(camera_spec['target_world_m'])
    pose[:3]=center+args.camera_distance_scale*(pose[:3]-center)
    points=np.concatenate([actor.positions.reshape(-1,3) for actor in tracks.actors.values()])
    local=(points-pose[:3])@Rotation.from_quat(pose[3:]).as_matrix()
    tangent=np.array([camera_spec['horizontal_aperture_mm'],camera_spec['vertical_aperture_mm']])/(2*camera_spec['focal_length_mm'])
    extent=np.abs(local[:,:2]/(-local[:,2,None]))/tangent
    if np.any(local[:,2]>=0) or np.max(extent)>=.98:
        parser.error('Requested inspection zoom clips a source link origin; use a larger camera distance')
    camera_spec.update(pose_xyzw=pose.tolist(),distance_scale=args.camera_distance_scale,
                       all_frame_link_origin_frustum_max=float(extent.max()),
                       framing_check_scope='All source link origins; selected rendered frames must still be reviewed for mesh clipping')
    frames=sorted({0,tracks.frame_count//2,tracks.frame_count-1}) if args.preview else list(range(tracks.frame_count))
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    report_path=output/'render_evidence.json';report={'status':'RUNNING',
        **{k:tracks.metadata[k] for k in ('dataset','sample_id','user_id','semantic_action')},
        'humanoid_retarget_evidence':artifact(args.humanoid_evidence),'humanoid_metadata':tracks.metadata,
        'environment_kind':'none_neutral_renderer_background','floor_present':False,'room_present':False,
        'source_environment_reconstructed':False,'unrelated_reference_room_used':False,
        'camera':camera_spec,'source_frames':tracks.frame_count,'source_fps':tracks.fps,'frames_written':0,
        'rendered_source_offsets':frames,'source_frame_indices':tracks.source_frame_indices[frames].tolist(),
        'source_timestamps_seconds':None if tracks.source_timestamps_seconds is None else tracks.source_timestamps_seconds[frames].tolist(),
        'world_motion_placement':np.eye(4).tolist(),'physics_evaluated':False,'physical_interaction_success':None,
        'primary_metric':{'name':'personalized_goal_state_task_success','status':'NOT_EVALUATED','value':None},
        'authored_actor_light_intensity':300.,'rendered_motion_is_new_retarget':True,'original_source_files_modified':False,
        'limitations':tracks.metadata['limitations']+['Inspection camera and illumination are authored; no source background or room is reconstructed.',
        'Where source lower-body joints are unavailable, robot neutral posture is for inspection and not observed motion.',
        'Joint speed checks do not prove acceleration, balance, collision or real robot execution.']}
    report_path.write_text(json.dumps(report,indent=2)+'\n')
    app=cap=encoder=None;started=time.monotonic()
    try:
        from isaacsim import SimulationApp
        app=SimulationApp({'headless':True,'width':args.width,'height':args.height,'renderer':'RealTimePathTracing','multi_gpu':False,
            'extra_args':['--enable','isaacsim.replicator.nurec_utils','--/renderer/multiGpu/enabled=false']})
        import carb
        import omni.replicator.core as rep
        from pxr import Gf,Usd,UsdGeom,UsdLux
        from PIL import Image
        from isaacsim.replicator.nurec_utils.usd_utils import open_stage
        from isaacsim.replicator.nurec_utils.render import RenderTargetFactory,CameraRenderer
        scene_path=output/'humanoid_motion.usda';stage=Usd.Stage.CreateNew(str(scene_path))
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage,'/World').GetPrim())
        UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z);UsdGeom.SetStageMetersPerUnit(stage,1.)
        stage.SetTimeCodesPerSecond(tracks.fps);stage.SetFramesPerSecond(tracks.fps);stage.SetStartTimeCode(0);stage.SetEndTimeCode(tracks.frame_count-1)
        camera=UsdGeom.Camera.Define(stage,'/World/Camera')
        camera.CreateHorizontalApertureAttr(camera_spec['horizontal_aperture_mm']);camera.CreateVerticalApertureAttr(camera_spec['vertical_aperture_mm'])
        camera.CreateFocalLengthAttr(camera_spec['focal_length_mm']);camera.CreateClippingRangeAttr(Gf.Vec2f(.01,100))
        camera.CreateShutterOpenAttr(0.);camera.CreateShutterCloseAttr(0.)
        light=UsdLux.DomeLight.Define(stage,'/World/ActorDisplayLight');light.CreateIntensityAttr(300.);light.CreateColorAttr(Gf.Vec3f(1.,1.,1.))
        UsdGeom.Xform.Define(stage,'/World/Actors');roots={}
        for name,a in tracks.actors.items():
            path='/World/Actors/'+name;p=UsdGeom.Xform.Define(stage,path).GetPrim();p.GetReferences().AddReference(a.converted_usd)
            variants=p.GetVariantSet('Physics')
            if variants.GetVariantNames():
                choice=next((x for x in ('physx','physics') if x in variants.GetVariantNames()),None)
                if choice is None:raise ValueError('Unsupported actor physics variant')
                variants.SetVariantSelection(choice)
            roots[name]=path
        stage.GetRootLayer().Save();stage=open_stage(str(scene_path));stage.SetEditTarget(stage.GetRootLayer())
        animator=bind_tracks(stage,tracks,actor_roots=roots,scene_transform_4x4=np.eye(4))
        report['stock_palm_visuals_hidden']=hide_replaced_stock_visuals(stage,tracks,roots,animator)
        settings=carb.settings.get_settings();settings.set('/rtx/post/dlss/execMode',2);settings.set('/rtx/dlss/frameGeneration',False)
        target=RenderTargetFactory(False,resolution=(args.width,args.height)).create(stage,'humanoid_motion_only',camera_path='/World/Camera')
        animator.apply_frame(0);cap=CameraRenderer.open(stage,'humanoid_motion_only',app,target,warmup_steps=64,force_identity_exposure=False)
        def render(f):
            settings.set('/rtx-transient/post/dlss/forceParamReset',True);rep.orchestrator.set_next_rt_subframes(16)
            rgb=cap.render_at_pose(pose.tolist(),time_code=float(f))
            if rgb is None or rgb.shape!=(args.height,args.width,3):raise RuntimeError('Invalid render RGB')
            return np.ascontiguousarray(rgb,dtype=np.uint8)
        for _ in range(3):render(0)
        UsdGeom.Imageable(stage.GetPrimAtPath('/World/Actors')).MakeInvisible();empty=render(0)
        Image.fromarray(empty).save(output/'neutral_background_without_actors.png')
        UsdGeom.Imageable(stage.GetPrimAtPath('/World/Actors')).MakeVisible();first=render(0)
        changed=int((np.abs(first.astype(float)-empty.astype(float)).max(-1)>20).sum())
        report['negative_control']={'actor_pixels_changed_gt20':changed,'scope':'actor visibility only, not success'}
        if changed<100:raise RuntimeError('Robot not visibly rendered')
        video=output/'replay.mp4'
        encoder=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24','-s',f'{args.width}x{args.height}','-r',str(tracks.fps),'-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
        with (output/'frame_evidence.jsonl').open('w') as stream:
            for f in frames:
                errors=animator.apply_frame(f,bake_time_sample=True);rgb=render(f);encoder.stdin.write(rgb.tobytes())
                if f in {0,tracks.frame_count//2,tracks.frame_count-1}:Image.fromarray(rgb).save(output/f'frame_{f:06d}.png')
                if f==tracks.frame_count//2:Image.fromarray(rgb).save(output/'preview.png')
                stream.write(json.dumps({'source_frame':f,'usd_time_code':f,'errors':errors})+'\n');report['frames_written']+=1
                if report['frames_written']%30==0:print(f"FRAME {report['frames_written']}/{len(frames)}",flush=True)
        encoder.stdin.close()
        if encoder.wait(timeout=45):raise RuntimeError('Video encoder failed')
        encoder=None
        if not stage.GetRootLayer().Save():raise RuntimeError('Animated USD save failed')
        verification=verify_exported_animation(scene_path,tracks,animator.prim_paths,np.eye(4),frames)
        if sha256(args.humanoid_evidence)!=report['humanoid_retarget_evidence']['sha256']:raise RuntimeError('Humanoid evidence changed during render')
        # Revalidate the complete actual source + derived motion chain at exit.
        load_humanoid_tracks(args.humanoid_evidence)
        report.update(status='PREVIEW_RENDERED' if args.preview else 'PASS_PENDING_VISUAL_INSPECTION',
            full_source_sequence_rendered=not args.preview,animated_usd=str(scene_path),animated_usd_sha256=sha256(scene_path),
            video=str(video),video_sha256=sha256(video),usd_export_verification=verification,original_inputs_unchanged=True,
            render_frame_policy={'paused_subframes':16,'dlss_quality':True,'reset_history_per_capture':True,'source_poses_resampled':False})
    except Exception as exc:
        report.update(status='FAIL',error=str(exc),traceback=traceback.format_exc())
    finally:
        report['shutdown_errors']=close_render_resources(encoder,cap,None);report['wall_seconds_before_app_shutdown']=time.monotonic()-started
        if report['shutdown_errors']:report['status']='FAIL'
        persist_report_before_app_close(report,report_path,app)
    return 1 if report['status']=='FAIL' else 0

if __name__=='__main__':raise SystemExit(main())
