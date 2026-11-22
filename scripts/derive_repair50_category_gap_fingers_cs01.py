"""Explicit offline finger completion between observed categorical endpoints.

All right-finger angles are inferred from categorical endpoints; this can also
change numeric angles at observed endpoints relative to the carry adapter.
Only transition timing is independent of object state and task scores. The
closed-angle template is an object-fitted derived adapter, not source data.
Future source categories are used offline; this is not a causal controller or
an observation of robot/human finger joint angles. The carry-forward baseline
and all original source data remain separate and unchanged.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from pxr import Usd, UsdPhysics
from fit_sports_initial_contact import source_for
from inferred_finger_adapter import load_adapter


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--number', type=int, choices=[605,606,607], required=True)
    parser.add_argument('--initial-adapter', type=Path, required=True)
    parser.add_argument('--preserve-other-fingers', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    (args.output / 'deriver_snapshot.py').write_bytes(Path(__file__).read_bytes())
    root = Path(__file__).resolve().parents[1]
    source, path, source_sha = source_for(args.number)
    initial, initial_record = load_adapter(args.initial_adapter, source, source_sha, args.number)
    assert initial_record['schema'] == 'inferred-dex3-constant-v1'
    baseline, record = load_adapter(args.preserve_other_fingers, source, source_sha, args.number)
    audit_path = root / 'outputs/repair50_20261019/ntu3_source_hand_states_v1/report.json'
    audit = json.loads(audit_path.read_text())
    binding = next(row for row in audit['samples'] if row['id'] == args.number)
    assert binding['baseline_motion_sha256'] == source_sha
    state_path = audit_path.parent / (str(args.number) + '_private_source_hand_states.npz')
    with np.load(state_path, allow_pickle=False) as archive:
        states = {key: archive[key].copy() for key in archive.files}
    times = source['target_times_seconds']
    assert np.array_equal(times, states['target_times_seconds'])
    mask = states['right_usable_categorical_observation'] & np.isin(states['right_state'], [2,3])
    observed = np.flatnonzero(mask)
    assert len(observed) > 0
    row = next(row for row in json.loads((root / 'motion_player/task_models/index.json').read_text())['samples']
               if row['number'] == args.number)
    stage = Usd.Stage.Open(str(root / row['scene'] / 'initial.usda'))
    joints = {prim.GetName(): UsdPhysics.RevoluteJoint(prim) for prim in stage.Traverse()
              if prim.IsA(UsdPhysics.RevoluteJoint)}
    values = {name: [float(ref[name]) for ref in baseline] for name in baseline[0]}
    for name in initial[0]:
        if not name.startswith('right_hand_'):
            continue
        closed = initial[0][name]
        endpoints = np.where(states['right_state'][observed] == 2, 0., closed)
        # Before the first observation the explicitly supplied initial grasp is
        # retained. Inside observed endpoints only missing samples are filled.
        series = np.interp(times, times[observed], endpoints, left=closed, right=float(endpoints[-1]))
        series[observed] = endpoints
        lo, hi = np.deg2rad([joints[name].GetLowerLimitAttr().Get(), joints[name].GetUpperLimitAttr().Get()])
        assert np.all(series >= lo-1e-10) and np.all(series <= hi+1e-10)
        assert np.max(abs(np.diff(series) / np.diff(times))) <= 6.+1e-8, 'No rate relaxation or retiming permitted'
        values[name] = series.tolist()
    assert all(values[name] == [float(ref[name]) for ref in baseline]
               for name in baseline[0] if not name.startswith('right_hand_'))
    record.update(schema='inferred-dex3-native-times-v1', times_seconds=times.tolist(),
                  finger_positions_rad=values, observed=False,
                  provenance='Offline interpolation only between known right open/closed categories; all angles inferred; other fingers preserved exactly',
                  offline_category_completion=dict(
                      uses_future_source_categories=True,
                      interpolation_timing_uses_object_states_or_task_goals=False,
                      closed_template_is_object_fitted=True,
                      observed_category_labels_preserved=True,
                      numeric_angles_are_inferred_at_observed_and_missing_frames=True,
                      source_categorical_audit_sha256=sha(audit_path), source_states_sha256=sha(state_path),
                      raw_skeleton_sha256=binding['raw_skeleton_sha256'],
                      right_observed_category_mask=mask.tolist(),
                      closed_template_sha256=sha(args.initial_adapter),
                      preserved_other_fingers_sha256=sha(args.preserve_other_fingers),
                      source_frame_order_and_clock_unchanged=True,
                      max_inferred_finger_rate_rad_s=6.,
                      policy_or_causal_controller_claim=False),
                  source_archive_modified=False, physical_success='NOT_VALIDATED')
    assert sha(path) == source_sha
    destination = args.output / 'finger_adapter.json'
    destination.write_text(json.dumps(record, indent=2))
    load_adapter(destination, source, source_sha, args.number)
    (args.output / 'report.json').write_text(json.dumps(dict(
        status='DERIVED_OFFLINE_CATEGORY_GAP_COMPLETION_NOT_TASK_ACCEPTANCE', number=args.number,
        source_motion_sha256=source_sha, source_arrays_or_timestamps_modified=False,
        right_observed_frames=observed.tolist(), other_fingers_unchanged=True,
        adapter_sha256=sha(destination), task_success='NOT_VALIDATED'), indent=2))


if __name__ == '__main__':
    main()
