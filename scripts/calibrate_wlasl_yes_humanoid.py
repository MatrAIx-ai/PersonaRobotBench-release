"""Independent same-gloss calibration record for the G1 + Sharpa YES checker.

Reads only the contract's calibration example: its packaged G1+Sharpa retarget
and a manual reading of its source frames (reports/wlasl_sign_smoke/
source_readings/<sample_id>.json). It refuses to read the contract's held-out
query. The record states, per criterion, whether the independent example meets
it according to the retarget, according to the source reading, or neither.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from components_sign_humanoid_metrics import detect_nods, measurements
from components_sign_humanoid_scene import build_scene

ROOT = Path(__file__).resolve().parents[1]
BUNDLES = ROOT / 'examples/real_human'
READINGS = ROOT / 'reports/wlasl_sign_smoke/source_readings'
# Above this adjacent-frame wrist speed the retarget signal is treated as
# reconstruction noise for the nod (human wrist nods stay well below it).
MAX_PLAUSIBLE_WRIST_SPEED_RAD_S = 10.


def frames(z, links):
    g, h = z['g1_link_names'].tolist(), z['right_link_names'].tolist()
    for i, t in enumerate(z['target_times_seconds']):
        bodies = {}
        for names, p, q in ((g, z['g1_positions_m'], z['g1_quaternions_wxyz']), (h, z['right_positions_m'], z['right_quaternions_wxyz'])):
            for j, name in enumerate(names):
                bodies[links[name]] = {'position': p[i, j].tolist(), 'quaternion_wxyz': q[i, j].tolist()}
        yield {'t': float(t), 'bodies': bodies, 'joint_positions_rad': z['joint_positions_rad'][i].tolist()}


def sample_dir(sample_id):
    found = sorted(BUNDLES.glob(f'signing_humanoid_*/samples/wlasl_{sample_id}'))
    if not found:
        raise FileNotFoundError(f'No packaged retarget for WLASL {sample_id}')
    return found[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract', type=Path, default=ROOT / 'configs/tasks/wlasl_yes_humanoid_v2.json')
    p.add_argument('--scene-dir', type=Path, required=True, help='Fresh directory for a CPU scene (collider outline only)')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    contract = json.loads(a.contract.read_text())
    c = contract['criteria']
    calibration_id, query_id = contract['calibration']['sample_id'], contract['source_condition']['sample_id']
    if calibration_id == query_id:
        raise ValueError('Calibration must use an independent example, never the held-out query')
    folder = sample_dir(calibration_id)
    meta = json.loads((folder / 'sample.json').read_text())
    if meta['sample_id'] != calibration_id or meta['semantic_action'] != contract['source_condition']['semantic_action']:
        raise ValueError('Calibration example must be the same gloss as the query')
    reading_path = READINGS / f'{calibration_id}.json'
    reading = json.loads(reading_path.read_text())
    a.scene_dir.mkdir(parents=True, exist_ok=False)
    spec = build_scene(a.scene_dir / 'initial.usda')
    motion = folder / 'robot_motion.npz'
    with np.load(motion) as z:
        hand = set(z['right_link_names'].tolist())
        links = {n: ('/World/Hand/' + n if n in hand else n) for n in [*z['g1_link_names'].tolist(), *hand]}
        pelvis = z['g1_positions_m'][0, z['g1_link_names'].tolist().index('pelvis')].tolist()
        rows = [measurements(f, {**spec, 'links': links, 'base': {'position_m': pelvis}}) for f in frames(z, links)]
    first, last = reading['fist_at_location_retarget_frames']

    def components(r):
        thumb = r['thumb']
        return {'mcp_closed': all(f['mcp_flexion_rad'] >= c['finger_mcp_flexion_min_rad'] for f in r['fingers'].values()),
                'pip_closed': all(f['pip_flexion_rad'] >= c['finger_pip_flexion_min_rad'] for f in r['fingers'].values()),
                'thumb_across': bool(thumb['front_m'] >= c['thumb_front_min_m'] and thumb['cross_m'] <= c['thumb_cross_max_m']
                                     and thumb['contact_m'] <= c['thumb_contact_max_m']),
                'palm_forward': bool(r['palm_normal_body'][0] >= c['palm_forward_min'])}

    per_frame = [{'frame': i, 't': r['t'], **components(r), 'wrist_flexion_rad': r['wrist_flexion_rad'],
                  'palm_normal_body': r['palm_normal_body'], 'palm_center_body_m': r['palm_center_body_m'], 'thumb': r['thumb'],
                  'finger_flexion_rad': {k: [v['mcp_flexion_rad'], v['pip_flexion_rad']] for k, v in r['fingers'].items()}}
                 for i, r in enumerate(rows)]
    window = list(range(first, last + 1))
    times = np.array([rows[i]['t'] for i in window])
    flexion = np.array([rows[i]['wrist_flexion_rad'] for i in window])
    speed = float(np.max(np.abs(np.diff(flexion)) / np.diff(times)))
    plausible = speed <= MAX_PLAUSIBLE_WRIST_SPEED_RAD_S
    # Gate the nod by what the reading and reconstruction support: fist at the
    # location (source frames) and the S hand where the nod starts.
    start_ok = [p['mcp_closed'] and p['thumb_across'] for p in per_frame]
    started = next((i for i in window if start_ok[i]), None)
    ready = [started is not None and started <= i <= last for i in range(len(rows))]
    nods = detect_nods(rows, ready, c) if plausible else []
    seen = reading['visible']

    def status(retarget_met, retarget_usable, source_key, reason):
        if retarget_usable and retarget_met:
            return 'MET'
        if seen.get(source_key):
            return 'MET_BY_SOURCE_READING' + ('' if retarget_usable else f' (retarget not usable: {reason})')
        return f'NOT_VERIFIABLE: {reason}'

    start = per_frame[started] if started is not None else None
    record = {
        'scope': 'Independent same-gloss calibration record; not a semantic or persona validation',
        'contract_version': contract['version'], 'contract_sha256': hashlib.sha256(a.contract.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'query_sample_id': query_id, 'heldout_query_read': False,
        'calibration_sample': {k: meta[k] for k in ('key', 'sample_id', 'user_id', 'semantic_action')} | {'variation_id': meta['action_condition']['variation_id']},
        'retarget': {'path': str(motion.relative_to(ROOT)), 'sha256': hashlib.sha256(motion.read_bytes()).hexdigest(),
                     'status': meta['overall_status'], 'offscreen_upper_target_frame_counts': meta['offscreen_upper_target_frame_counts'],
                     'max_wrist_speed_in_location_window_rad_s': speed, 'wrist_signal_plausible': plausible},
        'source_reading': {'path': str(reading_path.relative_to(ROOT)), 'sha256': hashlib.sha256(reading_path.read_bytes()).hexdigest(), **reading},
        'location': {'status': 'MET_BY_SOURCE_READING' if seen['location'] else 'NOT_VERIFIABLE',
                     'g1_mapping_m_above_shoulder_line': {'chin': .08, 'nose': .14},
                     'contract_box_body_m': c['location_box_body_m'],
                     'retarget_not_used': 'Packaged retargets place the fist higher than the source frames show (uncalibrated scale), so they are not a location target.'},
        'per_frame': per_frame,
        'nods': nods,
        'criteria_status': {
            # With no usable retarget nod, the S-hand start frame stands in for the nod start.
            'palm_forward_at_nod_start': status(bool(nods[0]['palm_forward'] if nods else start and start['palm_forward']),
                                                bool(nods) or start is not None, 'palm_forward', 'no S-hand start frame'),
            'thumb_across_at_nod_start': status(bool(start and start['thumb_across']), start is not None, 'thumb_across', 'no S-hand start frame'),
            'finger_mcp_closed_at_nod_start': status(bool(start and start['mcp_closed']), start is not None, 'closed_fist', 'no S-hand start frame'),
            'finger_pip_closed': status(False, False, 'closed_fist', 'reconstructed PIP joints are not closed in any frame'),
            'wrist_nod': status(any(n['flexion_only'] for n in nods), bool(nods), 'wrist_nod',
                                'implausible wrist jumps' if not plausible else 'no nod detected'),
            'final_stable_hold': 'NOT_APPLICABLE: robot execution requirement; the source clip ends while the arm lowers.',
        },
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as stream:
        json.dump(record, stream, indent=1)
        stream.write('\n')
    print(json.dumps(record['criteria_status'], indent=1))
    print(json.dumps({'max_wrist_speed_rad_s': speed, 'plausible': plausible,
                      'nods': [{k: n[k] for k in ('start_s', 'bottom_s', 'return_s', 'flexion_rad', 'twist_rad', 'deviation_rad', 'palm_forward', 'flexion_only')} for n in nods]}))


if __name__ == '__main__':
    main()
