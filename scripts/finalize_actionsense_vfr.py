#!/usr/bin/env python3
"""Finalize source-clock MP4 and every-link USD animation after actual raster replay.

The existing raster video and state evidence are preserved as intermediates.
Only source epochs provide timing; no pose interpolation, dropping or duplication.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from actionsense_repair_motion import artifact,verified

SCHEMA='actionsense_native_vfr_accepted_v1'
STATUS='PASS_SOURCE_EPOCH_VIDEO_USD_AND_KINEMATIC_REPLAY'


def actual_time_codes(epochs,time_codes_per_second):
    ns=np.asarray(epochs)
    if ns.ndim!=1 or len(ns)<2 or ns.dtype.kind not in 'iu' or np.any(np.diff(ns)<=0):
        raise ValueError('Need strictly increasing original integer capture epochs')
    rate=float(time_codes_per_second)
    if not np.isfinite(rate) or rate<=0:raise ValueError('Positive USD time-code scale required')
    return (ns-ns[0])/1e9*rate


def source_epochs(tracks):
    source=json.loads(verified(tracks.metadata['direct_native_evidence']).read_text())
    with np.load(verified(source['motion']),allow_pickle=False) as z:
        ns=z['source_camera_epoch_ns'].copy();ids=z['source_frame_indices'].copy()
    if (len(ns)!=tracks.frame_count or not np.array_equal(ids,tracks.source_frame_indices)
            or not np.array_equal((ns-ns[0])/1e9,tracks.source_timestamps_seconds)):
        raise ValueError('Accepted source frame/epoch identity differs')
    return ns


def verify_retime(evidence_path,raster_video,epochs):
    evidence_path=Path(evidence_path).resolve();r=json.loads(evidence_path.read_text())
    if (r.get('schema')!='integer_epoch_video_retime_v1' or r.get('status')!='PASS_CAPTURE_PTS_AND_LOSSLESS_DECODE_ORDER'
            or r.get('frames')!=len(epochs) or r.get('decoded_frame_count')!=len(epochs)
            or r.get('decoded_frame_md5_all_equal') is not True or r.get('exact_prescribed_pts_verified') is not True
            or r.get('frames_interpolated_dropped_or_duplicated') is not False
            or r.get('maximum_pts_error_ns',501)>500):
        raise ValueError('Need full verified lossless source-epoch video, not raster-order CFR')
    for ref in r['source_artifacts']:verified(ref)
    raster_ref=r['source_artifacts'][0];actual_ref=artifact(raster_video)
    if (str(verified(raster_ref))!=actual_ref['path'] or raster_ref['sha256']!=actual_ref['sha256']):
        raise ValueError('Retimed video comes from another raster sequence')
    clock=json.loads(verified(r['frame_clock']).read_text());verified(r['output_probe']);verified(r['video'])
    if clock['source_epoch_ns']!=epochs.tolist():raise ValueError('Video PTS bound to another source capture clock')
    expected=((epochs-epochs[0]+500)//1000).tolist()
    if clock['relative_pts_us']!=expected:raise ValueError('Video rounded PTS differ from exact integer source clock')
    return r


def verify_animation(path,tracks,paths,epochs):
    from pxr import Usd,UsdGeom
    stage=Usd.Stage.Open(str(path));codes=actual_time_codes(epochs,tracks.fps)
    if stage is None or not stage.GetDefaultPrim():raise ValueError('Missing VFR animation stage/default prim')
    if (UsdGeom.GetStageUpAxis(stage)!=UsdGeom.Tokens.z or UsdGeom.GetStageMetersPerUnit(stage)!=1.
            or stage.GetTimeCodesPerSecond()!=tracks.fps or stage.GetStartTimeCode()!=0.
            or stage.GetEndTimeCode()!=float(codes[-1])):
        raise ValueError('VFR USD source time scale/extent or world units changed')
    if set(paths)!=set(tracks.actors):raise ValueError('VFR actor set changed')
    for name,actor in tracks.actors.items():
        if set(paths[name])!=set(actor.link_names):raise ValueError('VFR physical link set changed')
        for link in actor.link_names:
            attr=stage.GetPrimAtPath(paths[name][link]).GetAttribute('xformOp:transform')
            if not attr or not np.array_equal(attr.GetTimeSamples(),codes):
                raise ValueError('USD samples are not the actual source epoch time codes')
    max_position=max_rotation=0.
    for f,code in enumerate(codes):
        cache=UsdGeom.XformCache(Usd.TimeCode(float(code)))
        for name,actor in tracks.actors.items():
            rotation=Rotation.from_quat(actor.quaternions_wxyz[f],scalar_first=True).as_matrix()
            for i,link in enumerate(actor.link_names):
                actual=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(paths[name][link]))).T
                wanted=np.eye(4);wanted[:3,:3]=rotation[i];wanted[:3,3]=actor.positions[f,i]
                if not np.allclose(actual,wanted,rtol=0,atol=1e-6):raise ValueError('Actual-epoch USD FK differs from the original source pose')
                max_position=max(max_position,float(np.linalg.norm(actual[:3,3]-wanted[:3,3])))
                max_rotation=max(max_rotation,float(Rotation.from_matrix(actual[:3,:3].T@rotation[i]).magnitude()))
    return {'status':'PASS_EVERY_SOURCE_EPOCH_AND_LINK_FK','source_frames_verified':tracks.frame_count,
        'links_per_frame':sum(len(a.link_names) for a in tracks.actors.values()),
        'actual_time_codes':codes.tolist(),'time_codes_per_second':tracks.fps,
        'maximum_position_error_m':max_position,'maximum_rotation_error_rad':max_rotation,
        'interpolation':'Only exact source sample instants are validated; viewer interpolation between samples is not a released observation',
        'world_transform':'identity','scale':1.}


def export_animation(path,tracks,epochs):
    from pxr import Usd,UsdGeom
    from scene_motion_tracks import bind_tracks
    path=Path(path);stage=Usd.Stage.CreateNew(str(path));stage.SetDefaultPrim(UsdGeom.Xform.Define(stage,'/World').GetPrim())
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z);UsdGeom.SetStageMetersPerUnit(stage,1.)
    stage.SetTimeCodesPerSecond(tracks.fps);stage.SetFramesPerSecond(tracks.fps);stage.SetInterpolationType(Usd.InterpolationTypeHeld)
    roots={}
    for name,actor in tracks.actors.items():
        roots[name]='/World/Actors/'+name
        UsdGeom.Xform.Define(stage,roots[name]).GetPrim().GetReferences().AddReference(actor.converted_usd)
    bound=bind_tracks(stage,tracks,roots,np.eye(4));bound.apply_frame(0)
    for f,code in enumerate(actual_time_codes(epochs,tracks.fps)):
        bound.apply_frame(f,time_code=float(code))
    if tracks.metadata.get('humanoid_actor_key'):
        from render_humanoid_motion_only import hide_replaced_stock_visuals
        hide_replaced_stock_visuals(stage,tracks,roots,bound)
    stage.SetStartTimeCode(0.);stage.SetEndTimeCode(float(actual_time_codes(epochs,tracks.fps)[-1]));stage.GetRootLayer().Save()
    return bound.prim_paths,verify_animation(path,tracks,bound.prim_paths,epochs)


def raster_tracks(path,kind):
    r=json.loads(Path(path).read_text())
    if kind=='hands':
        from replay_actionsense_native_vfr import load_raster_tracks
        tracks=load_raster_tracks(path)
    elif kind=='humanoid':
        from actionsense_native_vfr_humanoid import load_humanoid_tracks
        if r.get('status')!='PASS_PENDING_VISUAL_INSPECTION' or not r.get('full_source_sequence_rendered'):
            raise ValueError('Require full actual humanoid raster render')
        tracks=load_humanoid_tracks(verified(r['humanoid_retarget_evidence']))
        if r['frames_written']!=tracks.frame_count:raise ValueError('Incomplete humanoid raster')
        for key in ('sample_id','user_id','semantic_action'):
            if r[key]!=tracks.metadata[key]:raise ValueError('Humanoid render identity changed')
    else:raise ValueError('Unknown VFR actor route')
    verified({'path':r['video'],'sha256':r['video_sha256']})
    return r,tracks


def finalize(raster_path,retime_path,output,kind):
    raster_path,retime_path,output=map(lambda x:Path(x).resolve(),(raster_path,retime_path,output))
    if output.exists():raise FileExistsError('Keep previous VFR finalization')
    raster,tracks=raster_tracks(raster_path,kind);epochs=source_epochs(tracks)
    video=verify_retime(retime_path,raster['video'],epochs)
    output.mkdir(parents=True);usd=output/'source_epoch_motion.usda'
    paths,validation=export_animation(usd,tracks,epochs)
    snapshot=output/'finalizer_snapshot.py';snapshot.write_bytes(Path(__file__).read_bytes())
    report={'schema':SCHEMA,'status':STATUS,'kind':kind,
        **{k:tracks.metadata[k] for k in ('dataset','sample_id','user_id','semantic_action')},
        'raster_evidence':artifact(raster_path),'video_retime_evidence':artifact(retime_path),
        'source_motion_sha256':tracks.metadata['source_motion_sha256'],'source_manifest_sha256':tracks.metadata['source_manifest_sha256'],
        'source_frames':tracks.frame_count,'source_frame_indices':tracks.source_frame_indices.tolist(),
        'source_relative_seconds':tracks.source_timestamps_seconds.tolist(),'nominal_source_fps':tracks.fps,
        'actual_video':video['video'],'animated_usd':artifact(usd),'usd_prim_paths':paths,'usd_validation':validation,
        'video_timing_error_ns':video['maximum_pts_error_ns'],'terminal_frame_duration':video['terminal_frame_duration'],
        'original_cfr_gate':'NOT_PASSED_REQUIRES_EXPLICIT_VFR','poses_interpolated_dropped_or_duplicated':False,
        'source_motion_or_epochs_modified':False,'source_world_coordinates_changed':False,
        'explicit_persona':tracks.metadata['explicit_persona'],'temporary_condition':tracks.metadata['temporary_condition'],
        'finalizer':artifact(snapshot),'source_environment_reconstructed':False,'physical_interaction_success':'NOT_EVALUATED',
        'primary_metric':'NOT_EVALUATED','visual_review':'PENDING',
        'limitations':tracks.metadata['limitations']+[
            'Only the source capture frame instants are known; final-frame exposure/end duration remains unmeasured.',
            'VFR PTS use nearest microsecond; USD samples use exact integer epoch differences converted to float seconds times the declared time-code scale.',
            'Intermediate CFR raster files are preserved for pixel-order audit and are not accepted source-timing movies.',
            'This separate USD contains kinematic actors with collisions disabled; source environment, task objects and physical success remain absent.']}
    (output/'vfr_evidence.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def load_accepted_tracks(path):
    path=Path(path).resolve();r=json.loads(path.read_text())
    if r.get('schema')!=SCHEMA or r.get('status')!=STATUS:raise ValueError('Require finalized VFR source video and USD evidence')
    raster,tracks=raster_tracks(verified(r['raster_evidence']),r['kind']);epochs=source_epochs(tracks)
    video=verify_retime(verified(r['video_retime_evidence']),raster['video'],epochs)
    if r['actual_video']!=video['video']:raise ValueError('Final VFR video binding changed')
    verified(r['animated_usd']);verified(r['finalizer'])
    for key in ('sample_id','user_id','semantic_action','source_motion_sha256','source_manifest_sha256','explicit_persona','temporary_condition'):
        if r[key]!=tracks.metadata[key]:raise ValueError('VFR identity/motion/persona binding changed: '+key)
    if r['source_relative_seconds']!=tracks.source_timestamps_seconds.tolist() or r['source_frame_indices']!=tracks.source_frame_indices.tolist():
        raise ValueError('VFR source timing changed')
    # USD has already been inspected in the separate USD-enabled finalization
    # process. Its current immutable file hash binds that every-frame evidence;
    # the loader may run in a CPU environment without pxr.
    v=r['usd_validation']
    if (v.get('status')!='PASS_EVERY_SOURCE_EPOCH_AND_LINK_FK' or v.get('source_frames_verified')!=tracks.frame_count
            or v['actual_time_codes']!=actual_time_codes(epochs,tracks.fps).tolist()):raise ValueError('Incomplete actual-time USD validation')
    tracks.metadata.update(source_replay_evidence=artifact(path),source_replay_evidence_sha256=artifact(path)['sha256'],
        source_timing_validation=STATUS,vfr_evidence=artifact(path),video=video['video'],
        accepted_source_replay_limitations=tracks.metadata.get('limitations',[]))
    return tracks


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--raster-evidence',type=Path,required=True)
    p.add_argument('--retime-evidence',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--kind',choices=['hands','humanoid'],required=True);a=p.parse_args()
    r=finalize(a.raster_evidence,a.retime_evidence,a.output,a.kind);print(json.dumps({'status':r['status'],'frames':r['source_frames'],'usd_validation':r['usd_validation']}))
