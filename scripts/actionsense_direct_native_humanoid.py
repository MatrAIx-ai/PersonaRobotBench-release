#!/usr/bin/env python3
"""Source-bound native-world ActionSense -> humanoid, without video reconstruction.

Uses process-local hooks around the frozen shared solver. Existing signing,
camera and ARCTIC pipelines/files are unaffected. No camera/frame is fabricated.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import humanoid_source_retarget as generic
from actionsense_native_humanoid import map_native_targets, validate_native_clock, SEGMENT_SLOTS
from actionsense_native_humanoid_continuity import engineering_limits, CAP_RAD_S

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROUTE = 'actionsense_direct_native'


def validate_config(config):
    if (config.get('source_route') != SOURCE_ROUTE or config.get('wrist_position_gate_m') != .02
            or config.get('wrist_rotation_gate_rad') != .2 or config.get('engineering_joint_speed_cap_rad_s') != CAP_RAD_S):
        raise ValueError('Require explicit direct-native source, unchanged 20mm/0.2rad fit and 6rad/s engineering limit')
    snapshot = generic.verified(config['direct_native_wrapper_snapshot'])
    if snapshot.read_bytes() != Path(__file__).read_bytes():
        raise ValueError('Direct-native wrapper differs from pinned snapshot')
    return snapshot


def load_inputs(config):
    from replay_actionsense_direct_native_isaac6 import load_direct_native_replay, validate_source
    snapshot = validate_config(config)
    paths = {k: generic.verified(config[k]) for k in ('accepted_replay', 'direct_native_source')}
    paths.update(generic.robot_artifact_paths(config))
    paths['velocity_limit_urdf'] = generic.verified(config['velocity_limit_urdf'])
    tracks = load_direct_native_replay(paths['accepted_replay'])
    source = validate_source(json.loads(paths['direct_native_source'].read_text()))
    if tracks.metadata['direct_native_evidence'] != generic.artifact(paths['direct_native_source']):
        raise ValueError('Direct-native source differs from accepted replay')
    generic.check_identity(source, tracks.metadata)
    if set(tracks.actors) != {'left', 'right'}:
        raise ValueError('Direct-native humanoid has no observed manipulation objects')
    with np.load(generic.verified(source['motion']), allow_pickle=False) as z:
        motion = {k: z[k].copy() for k in z.files}
    validate_native_clock(motion, tracks)
    world, available = map_native_targets(motion['native_sampled_positions_m'], motion['segment_names'].tolist(), np.eye(3))
    tracks.metadata.update(timing_kind='exact released C01 capture epochs; nominal22fps movie; poses not retimed',
        source_timing_note='Native sensors interpolated once to exact source epochs; no further robot target resampling',
        source_overall_status='PARTIAL_NATIVE_SENSOR_DERIVED_ROBOT_HANDS',
        retarget_world_frame='released native Xsens Z-up right-handed world; no camera transform or floor calibration',
        native_segment_slot_mapping={str(k):v for k,v in SEGMENT_SLOTS.items()},
        body_target_source_kind='released fused-sensor segment origins, approximate anatomical/robot correspondence',
        camera_registration_performed=False, source_rgb_inference_performed=False,
        source_environment_reconstructed=False, primary_metric='NOT_EVALUATED',
        engineering_continuity_constraint={'joint_speed_cap_rad_s':CAP_RAD_S,
            'scope':'extra engineering finite-difference joint bound; unchanged source targets/times; not vendor certification'})
    assets = json.loads(paths['robot_asset_report'].read_text())['assets']
    mjcf = generic.verified({'path':assets['prepared_mjcf'],'sha256':assets['prepared_mjcf_sha256']})
    for mesh in assets['meshes']:
        generic.verified({'path':mesh['file'],'sha256':mesh['sha256']})
    return tracks, world, available, {'paths':paths, 'rotation':np.eye(3), 'assets':assets, 'mjcf':mjcf,
        'source_video':None, 'predictions':[], 'source_route':SOURCE_ROUTE,
        'source_timestamps_ns':motion['source_camera_epoch_ns'], 'original_source_frame_indices':motion['source_frame_indices'],
        'target_times_seconds':motion['timestamps_seconds'],
        'additional_source_artifacts':[generic.artifact(snapshot), source['motion']]+source['source_artifacts'],
        'target_observability':'Released fused-sensor segment availability, not image visibility/confidence or measured anatomical joint truth',
        'source_limitations':source['limitations']+[
            'Twelve named sensor segment origins approximate the robot shoulder/elbow/wrist/hip/knee/ankle targets; source and robot morphology/origin definitions differ.',
            'The sparse compatibility array contains unavailable zero placeholders outside the twelve mapped slots; these are not fabricated observations.',
            'Hands and body targets remain in the same released native world, with no scale, rigid scene fitting or cross-user transform.',
            'No camera inference, source room, floor, support object or task object is needed or supplied by this neutral motion route.']}


def normalize_native_output(report, output):
    """Finish only this newly generated output before exposing/freeze; no old edits."""
    motion_path = generic.verified(report['motion'])
    with np.load(motion_path, allow_pickle=False) as z:
        arrays = {k:z[k].copy() for k in z.files}
    arrays['native_sensor_target_eligibility'] = arrays.pop('target_inside_image')
    np.savez_compressed(motion_path, **arrays)
    report['motion'] = generic.artifact(motion_path)
    report['metadata']['new_humanoid_motion_sha256'] = report['motion']['sha256']
    diag = report['diagnostics']
    diag['lower_body_targets_available_all_frames'] = diag.pop('lower_body_in_image_all_frames')
    diag['upper_limb_frames_with_unavailable_targets'] = diag.pop('upper_limb_frames_with_offscreen_inference')
    diag.pop('offscreen_upper_policy')
    diag['target_availability_policy'] = 'released fused-sensor segment availability; approximate anatomical correspondence, not RGB visibility/confidence'
    diag['root_rule'] = 'released native left/right Upper Leg segment-origin midpoint minus rotated original robot neutral midhip offset; no source scale or translation'
    report.update(camera_to_replay_rotation=None, camera_to_replay_translation_m=None,
        source_to_replay_rotation=np.eye(3).tolist(), source_timing_resampling='none in humanoid solver; exact accepted sensor query epochs and targets retained')
    report['metadata']['target_motion_input_scope'] = 'Hash-bound accepted native-world derived hand articulation and released segment-origin body targets; no task objects present'
    report['metadata']['limitations'] = [
        'Accepted derived finger-relative articulation is retained; no manipulation objects are present. Arm IK target residuals remain reported.'
        if s == 'Finger-relative articulation and original object motion are retained; arm IK can change hand-object alignment.' else s
        for s in report['metadata']['limitations']]
    path = Path(output)/'retarget_evidence.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)
    return report


def load_humanoid_tracks(path):
    from replay_actionsense_direct_native_isaac6 import load_direct_native_replay
    report = json.loads(Path(path).read_text())
    if report.get('source_route') != SOURCE_ROUTE:
        raise ValueError('Require direct-native humanoid source route')
    config = json.loads(generic.verified(report['config']).read_text())
    validate_config(config)
    original, world, available, _ = load_inputs(config)
    with patch.object(generic, 'load_motion_tracks', load_direct_native_replay):
        tracks = generic.load_humanoid_tracks(path)
    with np.load(generic.verified(report['motion']), allow_pickle=False) as z:
        if (not np.array_equal(z['source_keypoints_replay_world_m'],world)
                or not np.array_equal(z['native_sensor_target_eligibility'],available)
                or 'target_inside_image' in z or 'source_camera_keypoints_m' in z):
            raise ValueError('Native body targets or availability changed')
        speed = abs(np.diff(z['joint_positions_rad'],axis=0))/np.diff(original.source_timestamps_seconds)[:,None]
        if np.any(speed > CAP_RAD_S+1e-7):
            raise ValueError('Direct-native humanoid violates engineering speed limit')
    if report['camera_to_replay_rotation'] is not None or report['camera_to_replay_translation_m'] is not None:
        raise ValueError('Direct native humanoid cannot claim camera registration')
    return tracks


def run(config_path, output):
    config = json.loads(Path(config_path).read_text())
    validate_config(config)
    original_fit = generic.fit_body
    def bounded(world, available, tracks, mjcf, **kwargs):
        documented = np.asarray(kwargs['velocity_limits'],float).copy()
        limits = engineering_limits(documented)
        kwargs['velocity_limits'] = limits
        arrays, diag, mounts = original_fit(world,available,tracks,mjcf,**kwargs)
        speeds = abs(np.diff(arrays['joint_positions_rad'],axis=0))/np.diff(tracks.source_timestamps_seconds)[:,None]
        if np.any(speeds>limits+1e-7):
            raise ValueError('Solver violated predeclared direct-native engineering bound')
        diag['engineering_joint_speed_constraints'] = {'enforced':True, 'predeclared_cap_rad_s':CAP_RAD_S,
            'effective_limits_rad_s':limits.tolist(), 'maximum_observed_rad_s':float(speeds.max()),
            'violating_interval_joint_count':int(np.count_nonzero(speeds>limits+1e-7)),
            'clock':'unchanged exact source capture epochs', 'scope':'extra engineering bound; not physical execution or hardware certification'}
        diag['joint_speed_constraints']['limits_rad_s'] = documented.tolist()
        diag['joint_speed_constraints']['violating_interval_joint_count'] = int(np.count_nonzero(speeds>documented+1e-7))
        return arrays,diag,mounts
    with patch.object(generic,'load_inputs',load_inputs), patch.object(generic,'fit_body',bounded):
        report = generic.retarget(config_path,output)
    report = normalize_native_output(report,output)
    load_humanoid_tracks(Path(output)/'retarget_evidence.json')
    return report


def make_config(accepted, source, output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Keep previous direct-native config')
    template = json.loads((ROOT/'outputs/humanoid_source_pilot/wlasl_config.json').read_text())
    config = {k:template[k] for k in ('g1_asset_report','g1_converted_usd','velocity_limit_urdf')}
    for ref in config.values():generic.verified(ref)
    output.parent.mkdir(parents=True,exist_ok=True)
    snapshot = output.with_suffix('.direct_native_snapshot.py')
    with snapshot.open('xb') as f:f.write(Path(__file__).read_bytes())
    config.update(source_route=SOURCE_ROUTE, accepted_replay=generic.artifact(accepted),
        direct_native_source=generic.artifact(source), direct_native_wrapper_snapshot=generic.artifact(snapshot),
        engineering_joint_speed_cap_rad_s=CAP_RAD_S, max_nfev=120, wrist_position_gate_m=.02,wrist_rotation_gate_rad=.2)
    with output.open('x') as f:json.dump(config,f,indent=2);f.write('\n')
    return config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path);p.add_argument('--accepted-replay',type=Path)
    p.add_argument('--native-evidence',type=Path);p.add_argument('--config-output',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.config:
        if not a.output:p.error('--config requires --output')
        r=run(a.config,a.output);print(json.dumps({'status':r['status'],'frames':r['source_frames'],'gate':r['target_fit_gate']}))
    else:
        if not all((a.accepted_replay,a.native_evidence,a.config_output)):p.error('Config creation requires replay, native evidence and config output')
        make_config(a.accepted_replay,a.native_evidence,a.config_output);print(a.config_output)


if __name__=='__main__':main()
