"""Read-only phase/contact evidence; hand contact alone is not causality."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation

p = argparse.ArgumentParser()
p.add_argument('--measurement', type=Path, nargs='+', required=True)
p.add_argument('--packages', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
assert not a.output.exists()
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
rows = []
for folder in a.measurement:
    report_file = folder/'report.json'
    report = json.loads(report_file.read_text())
    assert report['status'] == 'MEASURED_PHYSICAL_CONTACT_REPLAY'
    trace = folder/'private_measured_trace.npz'
    assert sha(trace) == report['measured_trace_sha256']
    package, = a.packages.glob('shard_*/'+str(report['id'])+'/input')
    bundle, = (package/'motion_player/bundles').iterdir()
    source_file = bundle/'motion.npz'
    assert sha(source_file) == report['input_motion_sha256']
    with np.load(source_file, allow_pickle=False) as z:
        names = z['object_link_names'].tolist()
        quat = z['object_quaternions_wxyz']
        source_t = z['target_times_seconds']
        rb = Rotation.from_quat(quat[:, names.index('bottom')][:, [1,2,3,0]])
        rt = Rotation.from_quat(quat[:, names.index('top')][:, [1,2,3,0]])
        relative_vector = (rb.inv()*rt).as_rotvec()
        assert np.max(np.linalg.norm(relative_vector[:, :2], axis=1)) < 1e-4, 'Unsupported source hinge frame'
        source_angle = np.unwrap(-relative_vector[:, 2])
    with np.load(trace, allow_pickle=False) as z:
        t = z['time'].copy()
        angle = np.unwrap(z['hinge_angle_rad'].copy())
        measured_names = z['object_names'].tolist()
        forces = z['hand_force'][:, measured_names.index('top')].copy()
    assert np.all(np.diff(t) > 0) and forces.shape == (len(t), 2)
    reference = np.interp(t, source_t, source_angle)
    source_speed = np.gradient(reference, t)
    actual_speed = np.gradient(angle, t)
    # A diagnostic phase selector, not a revised task threshold or success gate.
    active = np.abs(source_speed) > .1
    actual_active = np.abs(actual_speed) > .1
    step = np.diff(np.r_[source_t[0], t])
    contact = np.any(forces > .05, axis=1)
    def fraction(mask, condition):
        return float(np.sum(step[mask & condition])/np.sum(step[mask])) if np.any(mask) else None
    error = np.abs(angle-reference)
    rows.append(dict(id=report['id'], measurement_report_sha256=sha(report_file),
        trace_sha256=sha(trace), source_motion_sha256=sha(source_file),
        evidence_link=f"https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-{report['id']}",
        source_active_duration_s=float(np.sum(step[active])),
        source_active_child_hand_contact_fraction=fraction(active, contact),
        source_active_child_contact_by_hand=[fraction(active, forces[:, i]>.05) for i in range(2)],
        source_active_angle_direction_agreement_fraction=fraction(active, source_speed*actual_speed>0),
        source_active_actual_moving_fraction=fraction(active, actual_active),
        both_active_angle_direction_agreement_fraction=fraction(active & actual_active, source_speed*actual_speed>0),
        direction_metric_warning='All-source-active sign agreement includes near-stationary measured jitter; use actual-moving fraction and both-active metric together, never as a success or causality score',
        actual_articulation_without_child_hand_contact_duration_s=float(np.sum(step[(np.abs(actual_speed)>.1)&~contact])),
        native_source_angle_range_rad=[float(source_angle.min()),float(source_angle.max())],
        measured_angle_range_rad=[float(angle.min()),float(angle.max())],
        angle_error_rmse_rad=float(np.sqrt(np.mean(error**2))),
        angle_error_p95_rad=float(np.percentile(error,95)),
        task_success='NOT_DETERMINED_BY_THIS_DIAGNOSTIC',
        causal_actuation='NOT_ESTABLISHED_BY_FORCE_MAGNITUDE_AND_PHASE_ONLY'))
with a.output.open('x') as stream:
    json.dump(dict(schema='arctic_articulation_phase_diagnostic_v1',
        source_motion_or_timestamps_modified=False, task_thresholds_changed=False,
        diagnostic_source_speed_selector_rad_s=.1, contact_selector_N=.05,
        script_sha256=sha(Path(__file__)), samples=rows),stream,indent=2)
print(json.dumps(rows))
