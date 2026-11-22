#!/usr/bin/env python3
"""Native ActionSense segment origins -> source-bound humanoid fitting inputs.

Released fused-sensor segment origins are approximate robot/anatomical landmark
correspondences, not measured anatomical joint ground truth. The independent
estimated sensor-to-camera transform and every original camera epoch are kept.
No task object, source room, gravity calibration or interaction is supplied.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE_ROUTE='actionsense_native_camera'
# Sparse compatibility slots consumed by the existing humanoid direction solver.
# All remaining slots are unavailable placeholders, never anatomical observations.
SEGMENT_SLOTS={5:'Left Upper Arm',6:'Right Upper Arm',7:'Left Forearm',8:'Right Forearm',
    9:'Left Upper Leg',10:'Right Upper Leg',11:'Left Lower Leg',12:'Right Lower Leg',
    13:'Left Foot',14:'Right Foot',62:'Left Hand',41:'Right Hand'}

def map_native_targets(positions,names,rotation):
    from humanoid_source_retarget import proper_rotation
    p=np.asarray(positions,float);names=list(names);rotation=proper_rotation(rotation)
    if p.ndim!=3 or p.shape[1:]!=(63,3) or len(names)!=63 or len(set(names))!=63 or not np.isfinite(p).all():
        raise ValueError('Require finite released 63-segment origins with unique names')
    if not set(SEGMENT_SLOTS.values())<=set(names):raise ValueError('Missing released body segment')
    world=np.zeros((len(p),70,3));available=np.zeros((len(p),70),bool)
    for slot,name in SEGMENT_SLOTS.items():
        world[:,slot]=p[:,names.index(name)]@rotation.T;available[:,slot]=True
    return world,available

def transform_tracks_to_native(tracks,native_to_camera_R,native_to_camera_t,camera_to_display_R):
    """One inverse SE3 for every actor; preserve source files, time and scale."""
    from copy import deepcopy
    from scipy.spatial.transform import Rotation
    from scene_motion_tracks import ActorTrack,MotionTracks
    from humanoid_source_retarget import proper_rotation
    N=proper_rotation(native_to_camera_R);D=proper_rotation(camera_to_display_R)
    t=np.asarray(native_to_camera_t,float)
    if t.shape!=(3,) or not np.isfinite(t).all():raise ValueError('Invalid registered camera translation')
    W=N.T@D.T;v=-N.T@t;rotation=Rotation.from_matrix(W)
    actors={};error=0.
    for key,actor in tracks.actors.items():
        positions=actor.positions@W.T+v
        q=(rotation*Rotation.from_quat(actor.quaternions_wxyz.reshape(-1,4),scalar_first=True)).as_quat(scalar_first=True).reshape(actor.quaternions_wxyz.shape)
        reconstructed=(positions-v)@W
        error=max(error,float(np.max(np.abs(reconstructed-actor.positions))))
        actors[key]=ActorTrack(actor.converted_usd,list(actor.link_names),positions,q,
            {**actor.provenance,'coordinate_expression':'native released sensor world via one inverse registered SE3, no scaling or per-actor correction'})
    if error>1e-12:raise ValueError('Native actor coordinate transform failed inverse check')
    metadata=deepcopy(tracks.metadata)
    metadata.update(retarget_coordinate_change_only=True,source_camera_accepted_motion_preserved=True,
        retarget_world_frame='released native Xsens Z-up right-handed frame; fused sensor convention, not floor calibration',
        camera_to_replay_rotation=N.T.tolist(),camera_to_replay_translation_m=(-N.T@t).tolist(),
        accepted_display_to_native_transform={'rotation':W.tolist(),'translation_m':v.tolist(),'scale':1.,'inverse_reconstruction_error_max_m':error,
            'composition':'inverse(native_to_camera) composed with inverse(camera_to_accepted_display); identical for body and every actor'})
    return MotionTracks(tracks.fps,tracks.frame_count,actors,metadata,tracks.source_frame_indices,tracks.source_timestamps_seconds)

def validate_native_clock(motion,tracks):
    ns=motion['source_camera_epoch_ns'];times=motion['timestamps_seconds'];indices=motion['source_frame_indices']
    if (ns.shape!=(tracks.frame_count,) or ns.dtype.kind not in 'iu' or np.any(np.diff(ns)<=0)
            or not np.array_equal(times,(ns-ns[0])/1e9)
            or not np.array_equal(times,tracks.source_timestamps_seconds)
            or not np.array_equal(indices,tracks.source_frame_indices)):
        raise ValueError('Native body and accepted hand source frame/epoch clocks differ')

def load_native_inputs(config):
    from humanoid_source_retarget import verified,artifact,robot_artifact_paths,proper_rotation,check_identity
    from replay_actionsense_native_isaac6 import load_native_camera_replay
    from actionsense_native_camera import REGISTRATION_GATES
    paths={k:verified(config[k]) for k in ('accepted_replay','native_camera_source')}
    paths.update(robot_artifact_paths(config))
    if 'velocity_limit_urdf' in config:paths['velocity_limit_urdf']=verified(config['velocity_limit_urdf'])
    tracks=load_native_camera_replay(paths['accepted_replay']);source=json.loads(paths['native_camera_source'].read_text())
    if tracks.metadata['native_camera_evidence']!=artifact(paths['native_camera_source']):raise ValueError('Native evidence differs from accepted hand replay')
    check_identity(source,tracks.metadata)
    if source['status']!='PARTIAL_ESTIMATED_CAMERA_AND_OBJECT_FREE_HANDS':raise ValueError('Require explicit partial native camera source')
    if set(tracks.actors)!= {'left','right'}:raise ValueError('Native humanoid adapter is object-free')
    reg=source['native_registration']
    if reg['gates']!=REGISTRATION_GATES or reg['status']!='PASS_ESTIMATED_REGISTRATION_DIAGNOSTIC' or reg['scale']!=1.:raise ValueError('Source registration gates/scale changed')
    for ref in source['source_artifacts']+source['body_prediction_frames']:verified(ref)
    descriptor_refs=[r for r in source['source_artifacts'] if Path(r['path']).name=='selected_cameras_1.json']
    if len(descriptor_refs)!=1:raise ValueError('Need unambiguous original C01 descriptor')
    descriptor_path=verified(descriptor_refs[0]);descriptor=json.loads(descriptor_path.read_text());check_identity(descriptor,tracks.metadata)
    manifest=verified({'path':descriptor['source_manifest'],'sha256':descriptor['source_manifest_sha256']})
    selected=[s for s in json.loads(manifest.read_text())['samples'] if s['sample_id']==source['sample_id']]
    if len(selected)!=1 or selected[0]!=descriptor['source_sample']:raise ValueError('Released source row/identity changed')
    sample=selected[0]
    if source['explicit_persona']!=sample.get('explicit_persona',{}) or source['temporary_condition']!=sample.get('condition',{}):raise ValueError('Released persona/temporary condition changed')
    view=descriptor['views'][0];video=verified({'path':view['video_file'],'sha256':view['video_sha256']})
    with np.load(verified(source['motion']),allow_pickle=False) as z:motion={k:z[k].copy() for k in z.files}
    validate_native_clock(motion,tracks)
    rotation=proper_rotation(tracks.metadata['camera_to_replay_rotation'])
    if tracks.metadata['camera_to_replay_translation_m']!=[0.,0.,0.]:raise ValueError('No new camera translation permitted')
    R=proper_rotation(reg['rotation_native_to_camera']);t=np.asarray(reg['translation_native_to_camera_m'])
    if not np.allclose(motion['native_sampled_positions_m']@R.T+t,motion['native_segment_positions_camera_m'],rtol=0,atol=1e-12):raise ValueError('Native registered body transform mismatch')
    camera_targets,_=map_native_targets(motion['native_segment_positions_camera_m'],motion['segment_names'].tolist(),np.eye(3))
    tracks=transform_tracks_to_native(tracks,R,t,rotation)
    recovered_native=(motion['native_segment_positions_camera_m']-t)@R
    if not np.allclose(recovered_native,motion['native_sampled_positions_m'],rtol=0,atol=1e-12):raise ValueError('Native body inverse SE3 changed source segment positions')
    world,available=map_native_targets(recovered_native,motion['segment_names'].tolist(),np.eye(3))
    # Preserve actual pixel-bound data separately: it does not gate native sensor availability.
    if motion['target_inside_image'].shape!=(tracks.frame_count,70):raise ValueError('Missing separate SAM image-bounds diagnostic')
    tracks.metadata.update(source_manifest=str(manifest),source_manifest_sha256=artifact(manifest)['sha256'],
        timing_kind='exact released C01 camera epochs; nominal22fps movie, poses not resampled',
        source_timing_note='Native sensor samples were interpolated once to exact C01 epochs in the bound native adapter; no additional humanoid resampling.',
        source_overall_status='PARTIAL_ESTIMATED_NATIVE_CAMERA_AND_HANDS',
        body_target_source_kind='released fused-sensor segment origins, approximate anatomical/robot correspondence',
        native_segment_slot_mapping={str(k):v for k,v in SEGMENT_SLOTS.items()},
        primary_metric='NOT_EVALUATED',source_environment_reconstructed=False)
    assets=json.loads(paths['robot_asset_report'].read_text())['assets']
    mjcf=verified({'path':assets['prepared_mjcf'],'sha256':assets['prepared_mjcf_sha256']})
    for mesh in assets['meshes']:verified({'path':mesh['file'],'sha256':mesh['sha256']})
    snapshot=verified(config['native_source_loader_snapshot'])
    inputs={'paths':paths,'rotation':R.T,'world_translation_m':(-R.T@t).tolist(),'assets':assets,'mjcf':mjcf,'source_video':artifact(video),
        'predictions':source['body_prediction_frames'],'source_route':SOURCE_ROUTE,
        'source_camera_keypoints_m':camera_targets,
        'sam_predicted_image_keypoints_px':motion['source_keypoints_image_px'],
        'source_timestamps_ns':motion['source_camera_epoch_ns'],'original_source_frame_indices':motion['source_frame_indices'],
        'target_times_seconds':motion['timestamps_seconds'],
        'native_sensor_target_eligibility':available,'sam_predicted_inside_image_diagnostic':motion['target_inside_image'],
        'additional_source_artifacts':[artifact(descriptor_path),artifact(manifest),artifact(snapshot),source['motion']]+source['source_artifacts'],
        'target_observability':'Released fused-sensor segment availability, NOT RGB visibility/confidence or measured anatomical joint ground truth.',
        'source_limitations':source['limitations']+[
            'The 12 named Xsens segment origins only approximate shoulder/elbow/wrist/hip/knee/ankle locations; morphology and origin definitions differ.',
            'All other sparse compatibility slots are unavailable placeholders. No invisible anatomy is synthesized by this mapping.',
            'Native fused-sensor readings are not exact anatomical ground truth; known constant/jumpy finger streams remain disclosed in source evidence.',
            'A single inverse of the registered camera/display SE3 expresses body and both hands in the original native Z-up sensor frame, scale1. The native axis convention does not establish any floor/support surface or dynamic balance.',
            'SAM3D pixels are retained only as registration/image-bounds diagnostics; they are not the source of this humanoid body trajectory.',
            'No peeler, cucumber or other manipulation object has been reconstructed or introduced.']}
    return tracks,world,available,inputs

def make_config(accepted_replay,native_evidence,output):
    from humanoid_source_retarget import artifact,verified
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve existing native humanoid config')
    template=json.loads((ROOT/'outputs/humanoid_source_pilot/wlasl_config.json').read_text())
    result={k:template[k] for k in ('g1_asset_report','g1_converted_usd','velocity_limit_urdf')}
    for ref in result.values():verified(ref)
    output.parent.mkdir(parents=True,exist_ok=True);snapshot=output.with_suffix('.native_loader_snapshot.py')
    with snapshot.open('xb') as f:f.write(Path(__file__).read_bytes())
    result.update(accepted_replay=artifact(accepted_replay),native_camera_source=artifact(native_evidence),
        native_source_loader_snapshot=artifact(snapshot),source_route=SOURCE_ROUTE,max_nfev=120,
        wrist_position_gate_m=.02,wrist_rotation_gate_rad=.2)
    with output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--accepted-replay',type=Path,required=True)
    p.add_argument('--native-evidence',type=Path,required=True);p.add_argument('--config-output',type=Path,required=True)
    a=p.parse_args();make_config(a.accepted_replay,a.native_evidence,a.config_output);print(a.config_output)
if __name__=='__main__':main()
