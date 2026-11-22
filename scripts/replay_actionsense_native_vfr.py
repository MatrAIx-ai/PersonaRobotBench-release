#!/usr/bin/env python3
"""Prepare/render intermediate rasters for source-bound ActionSense VFR motion.

The C01 epochs select synchronized sensor poses; they do not supply a camera
calibration. No scene, task object, registration, or hidden human pose is added.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from actionsense_repair_motion import artifact, verified, hand_fk, continuity
from actionsense_native_camera import ASSETS

SOURCE_SCHEMA = 'actionsense_direct_native_hands_v1'
SOURCE_STATUS = 'PARTIAL_NATIVE_SENSOR_DERIVED_ROBOT_HANDS'
SCHEMA = 'actionsense_native_vfr_prepared_v1'
FRAME = 'released_native_sensor_world'


def validate_source(source):
    if (source.get('schema') != SOURCE_SCHEMA or source.get('status') != SOURCE_STATUS
            or source.get('dataset') != 'ActionSense'):
        raise ValueError('Require explicit direct native-world hand schema')
    if any(k in source for k in ('native_registration', 'body_prediction_frames',
                                 'camera_to_replay_rotation', 'predicted_intrinsics')):
        raise ValueError('Direct native source cannot claim estimated camera registration')
    if source.get('coordinate_frame') != FRAME:
        raise ValueError('Need the released native sensor world, with no camera transform')
    for ref in source['source_artifacts']:
        verified(ref)
    manifest = json.loads(verified(source['source_manifest']).read_text())
    selected = [s for s in manifest['samples'] if s['sample_id'] == source['sample_id']]
    if len(selected) != 1:
        raise ValueError('Require one original manifest identity')
    sample = selected[0]
    for key, released in [('user_id','user_id'), ('action','action'),
                           ('explicit_persona','explicit_persona'), ('temporary_condition','condition')]:
        expected = sample.get(released,{}) if released in ('explicit_persona','condition') else sample[released]
        if source[key] != expected:
            raise ValueError('Released source identity/persona changed: '+key)
    return source


def validate_clock(motion, count):
    ns = motion['source_camera_epoch_ns']
    times, indices = motion['timestamps_seconds'], motion['source_frame_indices']
    if (type(count) is not int or count < 2 or ns.shape != (count,)
            or ns.dtype.kind not in 'iu' or np.any(np.diff(ns) <= 0)
            or times.shape != (count,) or not np.isfinite(times).all()
            or not np.array_equal(times, (ns-ns[0])/1e9)
            or indices.shape != (count,) or indices.dtype.kind not in 'iu'
            or np.any(np.diff(indices) != 1)):
        raise ValueError('Need every increasing original C01 frame and exact capture epoch')
    jitter = float(np.max(abs(times - np.arange(count)/22.)))
    if jitter <= .001:
        raise ValueError('Use the existing CFR-compatible route; this explicit VFR extension targets rejected clocks')
    return jitter


def validated_hand(motion, source, side):
    if source['hands'][side]['status'] != 'DERIVED_ROBOT_DIAGNOSTIC':
        raise ValueError('Missing successful derived native hand fit')
    urdf = verified(source['urdfs'][side])
    q = motion[side+'_qpos_xyzw']
    names = motion[side+'_finger_joint_names'].tolist()
    if q.shape != (source['frames'], 29) or not np.isfinite(q).all() or len(names) != 22:
        raise ValueError('Malformed finite native hand states')
    links, positions, quaternions = hand_fk(urdf, q, names)
    if (links != motion[side+'_link_names'].tolist()
            or not np.allclose(positions, motion[side+'_positions_m'], atol=1e-12, rtol=0)
            or not np.allclose(quaternions, motion[side+'_quaternions_wxyz'], atol=1e-12, rtol=0)):
        raise ValueError('Native hand FK does not match the bound source states')
    diag = continuity(q, motion['timestamps_seconds'])
    if diag['palm_step_deg_max'] > 15+1e-4 or diag['finger_step_deg_max'] > 8+1e-4:
        raise ValueError('Original native hand continuity gate failed')
    tree = ET.parse(urdf).getroot()
    fixed = {j.find('child').attrib['link'] for j in tree.findall('joint') if j.attrib['type']=='fixed'}
    moving = [name for name in links if name not in fixed]
    if len(moving) != 23:
        raise ValueError('Require palm and all 22 articulated physical links')
    return urdf, links, positions, quaternions, moving, diag


def prepare(evidence_path, output):
    evidence_path, output = Path(evidence_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a fresh prepared output')
    source = validate_source(json.loads(evidence_path.read_text()))
    with np.load(verified(source['motion']), allow_pickle=False) as z:
        original = {k:z[k].copy() for k in z.files}
    jitter = validate_clock(original, source['frames'])
    if any(k.startswith('object_') for k in original):
        raise ValueError('This direct-native route has no manipulation objects')
    arrays = {k:original[k] for k in ('source_camera_epoch_ns', 'source_frame_indices', 'timestamps_seconds')}
    hands = {}
    for side in ('left', 'right'):
        _, links, pos, quat, moving, diag = validated_hand(original, source, side)
        for key in ('qpos_xyzw', 'finger_joint_names', 'link_names', 'positions_m', 'quaternions_wxyz'):
            arrays[side+'_'+key] = original[side+'_'+key]
        arrays[side+'_isaac_fk_link_names'] = np.asarray(moving)
        hands[side] = {'urdf':source['urdfs'][side], 'all_link_count':len(links),
                       'isaac_articulated_link_count':len(moving), 'continuity':diag}
    output.mkdir(parents=True)
    motion = output/'prepared_hands.npz'
    np.savez_compressed(motion, **arrays)
    snapshot = output/'prepare_script_snapshot.py'
    snapshot.write_bytes(Path(__file__).read_bytes())
    report = {'schema':SCHEMA, 'status':'PASS_CPU_NATIVE_VFR_PREPARATION',
        'sample_id':source['sample_id'], 'user_id':source['user_id'], 'semantic_action':source['action'],
        'source_dataset':'ActionSense', 'source_evidence':artifact(evidence_path), 'motion':artifact(motion),
        'source_manifest':source['source_manifest'],
        'source_motion':source['motion'], 'urdfs':source['urdfs'], 'hands':hands,
        'source_files':[artifact(evidence_path), source['motion'], artifact(motion), artifact(snapshot)],
        'explicit_persona':source['explicit_persona'], 'persona_evidence':source['persona_evidence'],
        'temporary_condition':source['temporary_condition'], 'source_frames':source['frames'],
        'source_fps':22., 'timestamp_clock':'unix_epoch', 'coordinate_frame':FRAME,
        'world_coordinates_changed':False, 'camera_registration_performed':False,
        'source_rgb_inference_performed':False,
        'timing_validation':{'source_query_clock':'exact released C01 capture epoch',
            'movie_clock':'PENDING_VFR_FINALIZATION; engine output is raster-order intermediate only',
            'original_cfr_compatibility':'FAIL_CAPTURE_TO_CFR_TOLERANCE',
            'original_cfr_maximum_allowed_s':.001, 'capture_to_nominal_cfr_error_s':jitter,
            'required_final_pts':'integer source epoch differences; preserve each pose and source order',
            'one_source_camera_frame_per_movie_frame':True,
            'poses_resampled_to_movie_grid':False},
        'assets_path':str(ASSETS), 'script':artifact(snapshot),
        'limitations':source['limitations']+[
            'Robot hands are derived estimates from released fused sensors, not measured robot motion.',
            'No original source room, calibrated camera or task objects are supplied.',
            'Neutral inspection view only; actor collisions and gravity are disabled.',
            'Kinematic readback is not contact, physical execution or personalized task success.',
            'Intermediate raster video/scene is not a source-clock movie; final VFR video and actual-epoch USD must pass separate checks.']}
    path = output/'preparation.json'
    path.write_text(json.dumps(report, indent=2)+'\n')
    return path, report


def load_prepared(path, end_frame=None):
    path = Path(path).resolve()
    prepared = json.loads(path.read_text())
    if (prepared.get('schema') != SCHEMA
            or prepared.get('status') != 'PASS_CPU_NATIVE_VFR_PREPARATION'
            or prepared.get('coordinate_frame') != FRAME
            or prepared.get('world_coordinates_changed') is not False
            or prepared.get('camera_registration_performed') is not False):
        raise ValueError('Unexpected direct native preparation schema or coordinate change')
    for ref in prepared['source_files']:
        verified(ref)
    source = validate_source(json.loads(verified(prepared['source_evidence']).read_text()))
    for key, original_key in [('sample_id','sample_id'), ('user_id','user_id'),
            ('semantic_action','action'), ('explicit_persona','explicit_persona'),
            ('temporary_condition','temporary_condition'), ('source_frames','frames'), ('source_motion','motion'),
            ('source_manifest','source_manifest'), ('urdfs','urdfs'), ('persona_evidence','persona_evidence')]:
        if prepared[key] != source[original_key]:
            raise ValueError('Direct native source binding changed: '+key)
    with np.load(verified(prepared['motion']), allow_pickle=False) as z:
        motion = {k:z[k].copy() for k in z.files}
    with np.load(verified(source['motion']), allow_pickle=False) as z:
        if any(not np.array_equal(motion[k], z[k]) for k in motion if not k.endswith('_isaac_fk_link_names')):
            raise ValueError('Prepared states differ from untransformed native source')
    n = prepared['source_frames']
    validate_clock(motion, n)
    arrays, urdfs = {}, {}
    for side in ('left', 'right'):
        urdf, links, positions, quaternions, moving, _ = validated_hand(motion, source, side)
        if moving != motion[side+'_isaac_fk_link_names'].tolist():
            raise ValueError('Changed articulated link validation scope')
        q = motion[side+'_qpos_xyzw']
        inds = [links.index(name) for name in moving]
        urdfs[side] = urdf
        arrays[side] = {'position':q[:,:3].astype(np.float32), 'quaternion':q[:,[6,3,4,5]].astype(np.float32),
            'joints':q[:,7:].astype(np.float32), 'joint_names':motion[side+'_finger_joint_names'].tolist(),
            'link_names':moving, 'link_positions':positions[:,inds], 'link_wxyz':quaternions[:,inds]}
    end = n if end_frame is None else min(end_frame,n)
    if end < 2:
        raise ValueError('At least two frames required')
    report = deepcopy(prepared)
    report.update(status='RUNNING', engine='Isaac Sim 6', replay_kind='VFR_RASTER_INTERMEDIATE_NOT_TEMPORALLY_ACCEPTED',
        robot_embodiment='dual Sharpa Wave floating hands', native_preparation=artifact(path),
        requested_frames=end, frames_written=0, objects=None, object_name=None,
        object_stage='NOT_RECONSTRUCTED_MANIPULATION_OBJECTS', articulated_object=False,
        physics_feasibility_evaluated=False, reconstruction_evaluated=False,
        personalized_task_success='NOT_EVALUATED', source_files=prepared['source_files']+[artifact(path)],
        resampling_applied=False)
    return arrays, urdfs, report, Path(prepared['assets_path'])


def load_raster_tracks(path):
    from scene_motion_tracks import ActorTrack, MotionTracks
    path = Path(path).resolve()
    report = json.loads(path.read_text())
    if (report.get('schema') != SCHEMA or report.get('status') != 'PASS'
            or not report.get('full_sequence_replayed') or report.get('frames_written') != report.get('source_frames')
            or sorted(report.get('expected_actors',[])) != ['left','right']):
        raise ValueError('Require a complete actual Isaac raster replay; VFR timing still needs finalization')
    preparation = verified(report['native_preparation'])
    _, _, bound, _ = load_prepared(preparation)
    for key in ('sample_id','user_id','semantic_action','explicit_persona','temporary_condition',
                'source_frames','source_fps','source_motion','motion','coordinate_frame',
                'source_evidence','source_manifest','urdfs','persona_evidence'):
        if report[key] != bound[key]:
            raise ValueError('Accepted replay source binding changed: '+key)
    verified({'path':report['video'],'sha256':report['video_sha256']})
    with np.load(verified(report['motion']), allow_pickle=False) as z:
        motion = {k:z[k].copy() for k in z.files}
    actors = {}
    for side in ('left','right'):
        usd = Path(report['converted_assets'][side]).resolve()
        urdf = verified(report['urdfs'][side])
        actors[side] = ActorTrack(str(usd), motion[side+'_link_names'].tolist(),
            motion[side+'_positions_m'], motion[side+'_quaternions_wxyz'],
            {'urdf':str(urdf),'urdf_sha256':report['urdfs'][side]['sha256'],
             'converted_usd_sha256_at_load':artifact(usd)['sha256'],'direct_native_preparation':artifact(preparation)})
    metadata = {'dataset':'actionsense', 'sample_id':report['sample_id'], 'user_id':report['user_id'],
        'semantic_action':report['semantic_action'], 'source_replay_evidence':artifact(path),
        'source_replay_evidence_sha256':artifact(path)['sha256'], 'source_motion_sha256':report['source_motion']['sha256'],
        'source_artifacts':report['source_files'], 'explicit_persona':report['explicit_persona'],
        'persona_evidence':report['persona_evidence'], 'temporary_condition':report['temporary_condition'],
        'direct_native_evidence':report['source_evidence'], 'vfr_preparation':report['native_preparation'],
        'source_timing_validation':'PENDING_VFR_VIDEO_AND_USD_FINALIZATION', 'source_format':SCHEMA, 'coordinate_frame':FRAME,
        'source_manifest':report['source_manifest']['path'], 'source_manifest_sha256':report['source_manifest']['sha256'],
        'accepted_replay':{'path':str(path),'scope':'actual Isaac frame/FK validation only; intermediate raster, source PTS not accepted','limitations':report['limitations']},
        'limitations':report['limitations'], 'object_stage':report['object_stage']}
    return MotionTracks(report['source_fps'],report['source_frames'],actors,metadata,
        motion['source_frame_indices'],motion['timestamps_seconds'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument('--native-evidence',type=Path)
    choice.add_argument('--prepared',type=Path)
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--end-frame',type=int)
    p.add_argument('--width',type=int,default=960)
    p.add_argument('--height',type=int,default=720)
    args = p.parse_args()
    if args.native_evidence:
        if not args.prepare_only:
            p.error('--native-evidence requires --prepare-only')
        path, report = prepare(args.native_evidence,args.output)
        print(json.dumps({'status':report['status'],'preparation':str(path),'frames':report['source_frames']}))
    else:
        if args.prepare_only or (args.output.exists() and any(args.output.iterdir())):
            p.error('Use a fresh Isaac output and --prepared for actual replay')
        if min(args.width,args.height)<16 or args.width%2 or args.height%2:
            p.error('Even dimensions >=16 required')
        from replay_v2d_isaac6 import replay_prepared
        replay_prepared(args,*load_prepared(args.prepared,args.end_frame))


if __name__ == '__main__':
    main()
