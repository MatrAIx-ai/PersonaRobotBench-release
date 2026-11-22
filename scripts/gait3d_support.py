"""Independent same-user support for Gait3D source-persona checks.

For a query video ID, the support is the same anonymous user's OTHER selected
recording. Its camera/video recording group and per-frame trajectory hashes must
be disjoint from the query's, and the query's own motion is never read. Only the
released SMPL24 joints enter the measurement: step extrema of the sagittal ankle
separation divided by the median hip-knee-ankle chain length. Capture FPS is not
released, so no cadence is derived.
"""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'success_check'))
from preprocessing.shared.gait import qualifies, step_events  # noqa: E402

B10 = range(49, 99)
# Frozen with the task thresholds on 2026-10-19, before any model evaluation.
HYSTERESIS_LEG_RATIO = .15
BAND_FLOOR = .08
BAND_ROBUST_SD = 2.
MIN_SUPPORT_STEPS = 2
NORMALIZATION = 'qualifying step extrema (leading ankle ahead of pelvis) of SMPL24 left-minus-right ankle separation along the anatomical forward axis / median hip-knee-ankle length'


def _index():
    return {s['number']: s for s in json.loads((ROOT/'motion_player/index.json').read_text())['samples']}


def _manifest():
    return {s['sample_id']: s for s in json.loads((ROOT/'manifests/gait3d.json').read_text())['samples']}


def source_sample(number):
    sample = _index().get(number)
    if sample is None or sample['dataset'] != 'gait3d':
        raise ValueError(f'Video ID {number} is not a Gait3D sample')
    record = _manifest()[sample['sample_id']]
    return {**sample, 'protocol_role': record['condition']['protocol_role'],
            'recording_group': record['metadata']['source_context']['recording_groups'],
            'explicit_persona': record['explicit_persona'], 'available_user_metadata': record['available_user_metadata']}


def support_sample(number):
    """The same user's other recording; raises unless recordings are disjoint."""
    query = _index()[number]
    manifest = _manifest()
    candidates = [s for n, s in _index().items() if s['dataset'] == 'gait3d' and s['user_id'] == query['user_id'] and n != number]
    if len(candidates) != 1:
        raise ValueError(f'Expected exactly one other recording for user {query["user_id"]}')
    support = candidates[0]
    q, s = manifest[query['sample_id']], manifest[support['sample_id']]
    qc, sc = q['metadata']['source_context'], s['metadata']['source_context']
    if set(qc['recording_groups']) & set(sc['recording_groups']):
        raise ValueError('Support shares a recording group with the query')
    if set(qc['trajectory_hashes']) & set(sc['trajectory_hashes']):
        raise ValueError('Support shares source frames with the query')
    return support, s


def data_root(root=None):
    return Path(root or os.environ.get('PRB_GAIT3D_ROOT') or ROOT).resolve()


def step_ratios(joints):
    """Measured step-length/leg-length ratios from SMPL24 joints [T,24,3]."""
    import numpy as np
    from gait3d_g1_retarget import display_coordinates
    world, _ = display_coordinates(joints)
    norm = lambda v: np.linalg.norm(v, axis=-1)
    leg = float(np.median((norm(world[:, 1]-world[:, 4])+norm(world[:, 4]-world[:, 7])
                           + norm(world[:, 2]-world[:, 5])+norm(world[:, 5]-world[:, 8]))/2))
    # Same step definition as the robot checker (pelvis-relative, leading foot ahead).
    step_min = 2*HYSTERESIS_LEG_RATIO*leg
    events = step_events(world[:, 7, 0].tolist(), world[:, 8, 0].tolist(), list(range(len(world))), step_min)
    return [abs(v)/leg for e in events if qualifies(e, step_min) for v in [e[1]]], leg


def band(ratios):
    import numpy as np
    center = float(np.median(ratios))
    spread = BAND_ROBUST_SD*1.4826*float(np.median(np.abs(np.asarray(ratios)-center)))
    half = max(BAND_FLOOR, spread)
    return [center-half, center+half]


def support_profile(number, root=None):
    support, record = support_sample(number)
    result = {'support_sample_id': support['sample_id'], 'support_video_id': support['number'],
              'support_recording_group': record['metadata']['source_context']['recording_groups'],
              'query_motion_read': False, 'normalization': NORMALIZATION,
              'frozen_constants': {'hysteresis_leg_ratio': HYSTERESIS_LEG_RATIO, 'band_floor': BAND_FLOOR,
                                   'band_robust_sd': BAND_ROBUST_SD, 'min_support_steps': MIN_SUPPORT_STEPS}}
    path = data_root(root)/record['files']['smpl_sequence_index']
    if not path.is_file():
        return {**result, 'available': False, 'reason': f'Licensed support sequence not present locally: {record["files"]["smpl_sequence_index"]}'}
    from persona_robot_bench.datasets.gait3d import Gait3DDataset
    sequence = Gait3DDataset.read_smpl_sequence(path)
    ratios, leg = step_ratios(sequence['joints'])
    result.update(source_frames=len(sequence['frame_indices']), step_length_leg_ratios=ratios, smpl_leg_length=leg)
    if len(ratios) < MIN_SUPPORT_STEPS:
        return {**result, 'available': False, 'reason': f'Support recording shows {len(ratios)} step extrema (< {MIN_SUPPORT_STEPS})'}
    return {**result, 'available': True, 'band': band(ratios)}
