"""Reverse search direction only; preserve original source/order and wrist bounds."""
from pathlib import Path
import ast,difflib,hashlib,json
root=Path(__file__).resolve().parents[1]
baseline=root/'scripts/fit_repair50_bimanual_wrist_clearance_vector_v9_cs01.py'
target=root/'scripts/fit_repair50_bimanual_wrist_clearance_reverse_v10_cs01.py'
assert not target.exists();before=baseline.read_text(encoding='utf-8');after=before
changes=[("values={n:[] for n in NAMES}","values={n:[None]*len(times) for n in NAMES}"),
    ('for k,t in enumerate(times):','for k in reversed(range(len(times))):\n    t=times[k]'),
    ('6*(t-times[k-1])','6*(times[k+1]-t)'),
    ('values[n].append(float(previous[j]))','values[n][k]=float(previous[j])'),
    ('record.update(wrist_positions_rad=values,',"audit.sort(key=lambda row:row['frame'])\nassert all(v is not None for series in values.values() for v in series)\nrecord.update(wrist_positions_rad=values,optimization_direction='REVERSE_GEOMETRY_SEARCH_ORIGINAL_OUTPUT_ORDER',")]
for old,new in changes:
    assert old in after,old
    after=after.replace(old,new)
ast.parse(after);target.write_text(after,encoding='utf-8')
out=root/'reports/repair50_20261019';diff=out/'bimanual_reverse_v10.patch'
diff.write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile=baseline.name,tofile=target.name)),encoding='utf-8')
(out/'bimanual_reverse_v10_generation.json').write_text(json.dumps(dict(baseline_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),variant_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),source_arrays_or_timestamps_modified=False,original_23_body_joints_modified=False,adapter_output_native_order_preserved=True,wrist_rate_and_prior_bounds_unchanged=True,object_or_task_goals_used=False,reason='Forward greedy clearance reaches collision dead end at frames39/40; reverse source-geometry search tests path dependence without changing acceptance criteria',diff=str(diff)),indent=2),encoding='utf-8')
print(target.name)
