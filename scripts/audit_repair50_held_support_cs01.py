"""Inspect measured no-action support without interpreting missing forces as success."""
from pathlib import Path
import hashlib,json
import numpy as np

root=Path(__file__).resolve().parents[1];base=root/'outputs/repair50_20261019'
checkpoint=json.loads((base/'arctic47_contact_evidence_checkpoint_v1.json').read_text())
rows=[]
for sample in checkpoint['samples']:
    if sample['control']!='HELD_INITIAL_HANDS':continue
    path=Path(sample['measurement_report']);report=json.loads(path.read_text())
    trace=path.parent/'private_measured_trace.npz'
    assert hashlib.sha256(trace.read_bytes()).hexdigest()==report['measured_trace_sha256']
    assert report['control']=='HELD_INITIAL_HANDS'
    with np.load(trace,allow_pickle=False) as arrays:
        times=arrays['time'];position=arrays['position'];assert len(times)==len(position)
        drift=np.linalg.norm(position-position[0],axis=-1).max(axis=-1)
        floor=arrays['floor_force'].sum(axis=-1);hits=np.flatnonzero(floor>1.)
        row=dict(id=sample['id'],evidence_link=sample['evidence_link'],
            measured_report=str(path),trace_sha256=report['measured_trace_sha256'],
            maximum_part_translation_at_time_m={str(t):float(drift[np.argmin(abs(times-t))]) for t in [.25,1.,2.]},
            floor_force_above_1N_first_time_s=float(times[hits[0]]) if len(hits) else None,
            final_second_support_force_max_N=float(arrays['support_force'][times>=times[-1]-1].max()),
            support_force_zero_does_not_prove_no_support=True,
            control_original_reference_modified=report['original_source_motion_or_timestamps_modified'])
    rows.append(row)
assert {r['id'] for r in rows}==set(range(454,501))
out=dict(scope='Measured no-action initial-support diagnostic only, not task or persona acceptance',
    method='Actual object displacement, actual floor/support contact forces; no inferred sleeping state',
    diagnostic_floor_contact_force_N=1.,diagnostic_displacement_m=.01,
    diagnostic_thresholds_are_not_acceptance_criteria=True,
    samples_count=len(rows),objects_with_floor_force_above_1N=sum(r['floor_force_above_1N_first_time_s'] is not None for r in rows),
    objects_with_1s_translation_above_1cm=sum(r['maximum_part_translation_at_time_m']['1.0']>.01 for r in rows),
    quiet_support_force_needs_continuous_measurement=True,samples=rows)
(base/'held_initial_support_diagnostic47_v2.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k!='samples'},indent=2))
