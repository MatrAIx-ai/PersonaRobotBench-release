#!/usr/bin/env python3
"""Explicit, isolated B01 sensor-gap estimates; never rewrite released data.

The original unit-quaternion gate remains unchanged. A derived file carries a
per-sample inference mask and cannot masquerade as an original native interval.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = 'S02_split2_label016'
KEY = 'segment_orientations_wxyz'
GATES = {
    'max_gap_samples': 1, 'max_bracket_seconds': .05,
    'max_neighbor_rotation_deg': 5.,
    'holdout_stride': 7, 'holdout_min_count_per_segment': 20,
    'holdout_p95_deg': 1., 'holdout_max_deg': 5.,
    'scope': 'Predeclared isolated-gap consistency checks, not ground truth or source acceptance',
}


def artifact(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def angle(a, b):
    return np.degrees((Rotation.from_quat(a, scalar_first=True).inv()
                       * Rotation.from_quat(b, scalar_first=True)).magnitude())


def estimate_one(q, times, frame, segment, valid):
    if frame == 0 or frame == len(q)-1 or not valid[frame-1, segment] or not valid[frame+1, segment]:
        raise ValueError('Only isolated interior gaps with valid immediate neighbors are supported')
    dt = times[frame+1]-times[frame-1]
    if dt > GATES['max_bracket_seconds'] or dt <= 0:
        raise ValueError('Gap time bracket exceeds frozen limit')
    before, after = q[frame-1, segment], q[frame+1, segment]
    if angle(before, after) > GATES['max_neighbor_rotation_deg']:
        raise ValueError('Neighbor rotation exceeds frozen limit')
    fraction = (times[frame]-times[frame-1])/dt
    estimate = Slerp([0., 1.], Rotation.from_quat([before, after], scalar_first=True))([fraction])
    return estimate.as_quat(scalar_first=True)[0]


def recover_arrays(raw):
    q, times = raw[KEY], raw[KEY+'_epoch_s']
    if q.ndim != 3 or q.shape[2] != 4 or times.shape != (len(q),) or len(q) < 4:
        raise ValueError('Malformed orientation arrays')
    if not np.isfinite(q).all() or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Require finite source and strictly increasing original clock')
    valid = np.isclose(np.linalg.norm(q, axis=-1), 1., atol=1e-4)
    if valid.all():
        raise ValueError('No invalid orientations; do not rerun or change valid samples')
    recovered = q.copy()
    changes, holdout = [], []
    for frame, segment in np.argwhere(~valid):
        recovered[frame, segment] = estimate_one(q, times, frame, segment, valid)
        changes.append({'frame': int(frame), 'segment': int(segment),
                        'segment_name': str(raw['segment_names'][segment]),
                        'native_row': int(raw[KEY+'_native_row_indices'][frame]),
                        'epoch_s': float(times[frame]), 'raw': q[frame, segment].tolist(),
                        'estimated': recovered[frame, segment].tolist(),
                        'raw_norm': float(np.linalg.norm(q[frame, segment])),
                        'neighbor_dot': float(q[frame-1, segment] @ q[frame+1, segment]),
                        'neighbor_rotation_deg': float(angle(q[frame-1, segment],q[frame+1, segment]))})
    # The deterministic holdout set is fixed by index, before observing errors.
    # Ineligible high-motion holdouts are reported, not silently removed.
    passed = True
    for segment in np.unique(np.argwhere(~valid)[:, 1]):
        errors, skipped = [], []
        for frame in range(1, len(q)-1, GATES['holdout_stride']):
            if not valid[frame-1:frame+2, segment].all():
                skipped.append({'frame': frame, 'reason': 'original gap in neighborhood'})
                continue
            try:
                value = estimate_one(q, times, frame, segment, valid)
            except ValueError as exc:
                skipped.append({'frame': frame, 'reason': str(exc)})
                continue
            errors.append({'frame': frame, 'error_deg': float(angle(value, q[frame, segment]))})
        values = [v['error_deg'] for v in errors]
        ok = (len(values) >= GATES['holdout_min_count_per_segment'] and
              np.percentile(values, 95) <= GATES['holdout_p95_deg'] and
              max(values) <= GATES['holdout_max_deg'])
        passed &= bool(ok)
        holdout.append({'segment': int(segment), 'segment_name': str(raw['segment_names'][segment]),
                        'count': len(values), 'p95_deg': float(np.percentile(values,95)) if values else None,
                        'max_deg': max(values) if values else None, 'passed': bool(ok),
                        'errors': errors, 'skipped': skipped})
    if not np.array_equal(recovered[valid], q[valid]):
        raise AssertionError('Valid measurements changed')
    if not np.allclose(np.linalg.norm(recovered, axis=-1), 1., atol=1e-4):
        raise AssertionError('Original orientation gate still fails')
    result = {k: v.copy() for k,v in raw.items()}
    result[KEY] = recovered
    result['orientation_inferred_mask'] = ~valid
    return result, {'changes': changes, 'holdout': holdout, 'holdout_passed': passed,
                    'original_nonunit_count': int((~valid).sum()),
                    'original_gate_passed_by_derivative': True}


def recover(base, out):
    from actionsense_native_camera import resample_native
    base, out = Path(base).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError('Use a fresh derivative directory')
    original = ROOT/'data/pilot/actionsense/native100'/SAMPLE/'attempt01/native_hand_body.npz'
    extraction = original.with_name('extraction.json')
    ref = json.loads(extraction.read_text())['output']
    before = artifact(original)
    if before['sha256'] != ref['sha256']:
        raise ValueError('Original native hash differs from extraction')
    audit = json.loads((base/'remote_source_audit.json').read_text())
    if (audit.get('status')!='REMOTE_SOURCE_COMPARED' or audit.get('sample_id')!=SAMPLE
            or set(audit['streams'])!={KEY,'segment_positions_cm'}
            or audit['source_npz_sha256'] != before['sha256'] or not all(
            r['exact_values_match'] and r['exact_timestamps_match'] for r in audit['streams'].values())):
        raise ValueError('Require successful exact comparison to remote source')
    with np.load(original, allow_pickle=False) as z:
        raw = {k:z[k].copy() for k in z.files}
    # Bind the retained remote arrays too, rather than trust boolean audit fields.
    with np.load(base/'remote_native_values.npz',allow_pickle=False) as z:
        if set(z.files)!={KEY,KEY+'_epoch_s','segment_positions_cm','segment_positions_cm_epoch_s'}:
            raise ValueError('Remote comparison artifact has incomplete streams')
        for k in z.files:
            if not np.array_equal(z[k],raw[k]): raise ValueError('Remote comparison artifact differs')
    values, detail = recover_arrays(raw)
    camera_ns = np.rint(raw['target_native_epoch_s']*1e9).astype(np.int64)
    try:
        resample_native(raw, camera_ns)
    except ValueError as e:
        original_failure = str(e)
    else:
        raise AssertionError('Original gate unexpectedly passed')
    resample_native(values, camera_ns)
    out.mkdir(parents=True)
    motion = out/'derived_native_hand_body.npz'
    np.savez_compressed(motion, **values)
    shutil.copy2(__file__, out/'recovery_snapshot.py')
    report = {'schema':'b01_explicit_orientation_estimate_v1', 'sample_id':SAMPLE,
              'created_utc':datetime.now(timezone.utc).isoformat(),
              'status':'PASS_ISOLATED_GAP_CONSISTENCY' if detail['holdout_passed'] else 'FAIL_HOLDOUT',
              'gates':GATES, 'original':before, 'original_extraction':artifact(extraction),
              'remote_audit':artifact(base/'remote_source_audit.json'),
              'remote_arrays':artifact(base/'remote_native_values.npz'),
              'derivative':artifact(motion), 'script':artifact(out/'recovery_snapshot.py'),
              'original_gate_failure':original_failure,
              'original_unchanged':artifact(original)==before,
              'valid_orientation_values_unchanged':True,
              'all_other_original_arrays_unchanged':all(np.array_equal(raw[k],values[k]) for k in raw if k!=KEY),
              'method':'Shortest-path SLERP between immediate valid measured neighbors at original timestamp',
              'source_acceptance':'REVIEW_REQUIRED', 'task_success':'NOT_EVALUATED',
              'limitations':['Six orientations are interpolated estimates, not recovered raw measurements.',
                             'Withheld valid samples assess local consistency, not unknown values at corrupt samples.',
                             'Opposite neighbor quaternion signs are consistent with sign-unsafe interpolation; upstream cause is not established.',
                             'No object, camera calibration, physical contact or persona validation is supplied.'], **detail}
    write_json(out/'recovery.json',report)
    print(json.dumps({k:report[k] for k in ('status','original_nonunit_count','original_unchanged')}),flush=True)
    return report


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    r=recover(a.base,a.out)
    raise SystemExit(0 if r['status']=='PASS_ISOLATED_GAP_CONSISTENCY' else 2)
