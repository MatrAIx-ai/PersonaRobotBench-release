"""Frozen-criterion source coverage diagnostic, never a task-success label.

Read raw ARCTIC object arrays without changing them. Exclude target sequences,
exact duplicates and object-array crop overlap from independent coverage counts.
Object-only disjointness does not establish independent persona histories.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--raw', type=Path, required=True)
p.add_argument('--contracts', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
assert not a.output.exists()
sha = lambda b: hashlib.sha256(b).hexdigest()
contracts_bytes = a.contracts.read_bytes()
contracts = json.loads(contracts_bytes)
targets = {r['sample_id'] for r in contracts['samples']}
files = sorted(a.raw.glob('*/*.object.npy'))
records = []
for file in files:
    content = file.read_bytes()
    array = np.load(file, allow_pickle=False)
    assert array.ndim == 2 and array.shape[1] == 7
    assert array.dtype == np.float32 and np.isfinite(array).all()
    sample = file.parent.name + '/' + file.name.removesuffix('.object.npy')
    match = re.fullmatch(r'(.+)_(use|grab)_(\d+)(.*)', file.name.removesuffix('.object.npy'))
    assert match, sample
    obj, action, take, suffix = match.groups()
    key = obj + '_' + action
    group = contracts['groups'].get(key)
    angle = array[:, 0].astype(float)
    excursion = float(np.max(np.abs(angle-angle[0])))
    threshold = (group['minimum_articulation_excursion_rad'] if action == 'use'
                 else group['restore_tolerance_rad']) if group else None
    covered = (excursion >= threshold if action == 'use' else excursion <= threshold) if group else None
    records.append(dict(sample_id=sample, subject=file.parent.name, object_class=obj,
        action=action, take=take, suffix=suffix, frames=len(array), sha256=sha(content),
        array_sha256=sha(array.tobytes()), source_hinge_initial_rad=float(angle[0]),
        source_hinge_excursion_from_initial_rad=excursion,
        frozen_threshold_rad=threshold, frozen_hinge_proxy_covered=covered,
        is_target=sample in targets, _bytes=array.tobytes(), _length=len(array)))
assert targets <= {r['sample_id'] for r in records}, 'Missing target source arrays'
target_records = [r for r in records if r['is_target']]
for row in records:
    overlaps = []
    if not row['is_target']:
        for target in target_records:
            if row['object_class'] != target['object_class']:
                continue
            shorter, longer = sorted((row, target), key=lambda r:r['_length'])
            if shorter['_length'] >= 30 and longer['_bytes'].find(shorter['_bytes']) >= 0:
                overlaps.append(target['sample_id'])
    row['target_object_array_containment_matches'] = overlaps
    row['independent_hinge_diagnostic_eligible'] = not row['is_target'] and not overlaps
for row in records:
    del row['_bytes'], row['_length']
summary = {}
for row in records:
    if not row['independent_hinge_diagnostic_eligible'] or row['frozen_hinge_proxy_covered'] is None:
        continue
    group = row['object_class']+'_'+row['action']
    count = summary.setdefault(group, dict(sequences=0, covered=0, below_or_above_proxy=0))
    count['sequences'] += 1
    count['covered' if row['frozen_hinge_proxy_covered'] else 'below_or_above_proxy'] += 1
report = dict(schema='arctic_independent_hinge_proxy_audit_v1',
    scope='Source-angle coverage of frozen authored criteria, not physical/persona success or calibrated success labels',
    source_arrays_or_timestamps_modified=False, thresholds_changed=False,
    source_angle_column=0, source_angle_unit='rad',
    contract_sha256=sha(contracts_bytes), script_sha256=sha(Path(__file__).read_bytes()),
    targets=len(targets), raw_sequences=len(records),
    independent_hinge_proxy_coverage=summary,
    limitations=['Raw use/grab labels do not supply successful-task labels',
                'Object-array containment excludes exact full-sequence and crop copies only',
                'No claim of independent persona support from object-only disjointness',
                'Coverage ignores hand contact, timing, object support and causal articulation'],
    samples=records)
with a.output.open('x') as stream:
    json.dump(report, stream, indent=2)
print(json.dumps(dict(raw_sequences=len(records),targets=len(targets),coverage=summary)))
