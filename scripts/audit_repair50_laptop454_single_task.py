"""454-only semantic/physics audit, stricter than existing draft; no source edits."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pyarrow.parquet as pq
from arctic_object_state_scoring import sustained
p=argparse.ArgumentParser();p.add_argument('--trial',type=Path,required=True);p.add_argument('--package',type=Path,required=True);p.add_argument('--source-phase',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();read=lambda p:json.loads(p.read_text())
m=read(a.trial/'report.json');phase=read(a.source_phase);assert m['status']=='MEASURED_PHYSICAL_CONTACT_REPLAY' and m['id']==454 and phase['source_motion_sha256']==m['input_motion_sha256'];assert sha(a.trial/'private_measured_trace.npz')==m['measured_trace_sha256']
with np.load(a.trial/'private_measured_trace.npz',allow_pickle=False) as z:x={k:z[k].copy() for k in z.files}
bundle=next((a.package/'input/motion_player/bundles').iterdir());assert sha(bundle/'motion.npz')==m['input_motion_sha256']
with np.load(bundle/'motion.npz',allow_pickle=False) as z:clock=z['target_times_seconds'].copy()
row=pq.ParquetFile(a.package/'source_inputs/processed.parquet').read().to_pylist()[0];qsource={}
for side in ('left','right'):
 values=np.asarray(row['robot_'+side+'_finger_joints']);qsource.update({name:values[:,i] for i,name in enumerate(row[side+'_robot_finger_joint_names'])})
q=np.stack([qsource[n] for n in x['finger_joint_names'].tolist()],axis=1);expected=np.broadcast_to(q[0],q[1:].shape) if m['control']=='HELD_INITIAL_HANDS' else q[1:]
assert np.array_equal(x['source_finger_joint_references_rad_native'],expected) and np.array_equal(x['finger_readback_times_seconds'],clock[1:])
t=x['time'];angle=np.unwrap(x['hinge_angle_rad']);top=x['object_names'].tolist().index('top');contact=x['hand_force'][:,top].sum(1)>=.05;window=(t>=phase['first_source_opening_cycle_window_s'][0])&(t<=phase['first_source_opening_cycle_window_s'][1]);episodes=sustained(contact&window,t,.1);events=[]
for start,end in episodes:
 # Maximum positive rise after an earlier minimum: a spring's closing excursion
 # cannot satisfy this directional opening check.
 values=angle[start:end];rises=values-np.minimum.accumulate(values);peak=int(np.argmax(rises));low=int(np.argmin(values[:peak+1]));events.append(dict(start_s=float(t[start]),end_s=float(t[end-1]),maximum_positive_opening_rad=float(rises[peak]),opening_start_s=float(t[start+low]),opening_end_s=float(t[start+peak])))
joint=read(a.trial/'joint_constraint_audit.json');limits={};sdk=x['runtime_hand_dof_position_rad'];runtime_names=x['finger_joint_names'].tolist()
for side,data in m['runtime_hand_dof_model'].items():limits.update(zip(data['names'],data['limits_rad']))
lo=np.array([limits[n][0] for n in runtime_names]);hi=np.array([limits[n][1] for n in runtime_names]);violation=np.maximum(np.maximum(lo-sdk,sdk-hi),0);err=np.abs(x['executed_finger_joint_positions_rad_native']-expected)
score_path=a.trial/('draft_score.json' if (a.trial/'draft_score.json').exists() else 'authored_draft_score_v2.json');draft=read(score_path)
checks=dict(source_references_and_times_bit_identical=True,full_original_clock_covered=bool(abs(t[-1]-clock[-1])<1e-10),all_colliders_enabled=m['collision_disabled_count']==0,no_object_runtime_commands=all(m[k]==0 for k in ('object_runtime_pose_commands','object_runtime_velocity_commands','external_object_forces','hand_object_constraints')),frozen_v2_task_conditions_pass=draft['task_outcome']=='PASS',positive_lid_opening_during_lid_contact_in_original_first_cycle=any(e['maximum_positive_opening_rad']>=np.pi/3 for e in events),hand_joint_limit_overshoot_within_0p02rad=float(violation.max())<=.02)
out=dict(schema='laptop454_single_task_semantic_physics_audit_v1',id=454,control=m['control'],report_sha256=sha(a.trial/'report.json'),trace_sha256=m['measured_trace_sha256'],phase_sha256=sha(a.source_phase),source_phase=phase['first_source_opening_cycle_window_s'],source_references_and_times_bit_identical=True,checks=checks,failed_checks=[k for k,v in checks.items() if not v],positive_component_outcome='PASS' if all(checks.values()) else 'FAIL',opening_contact_episodes=events,tracking=dict(rmse_rad=float(np.sqrt((err**2).mean())),p95_absolute_error_rad=float(np.percentile(err,95)),p99_absolute_error_rad=float(np.percentile(err,99)),maximum_error_rad=float(err.max()),maximum_runtime_joint_limit_overshoot_rad=float(violation.max()),maximum_source_phase_limit_overshoot_rad=float(violation[window].max())),scope='Authored passive laptop physical component only. Matched held, actual contact-ablation state comparison, wrong-action and independent review still required. No persona or full benchmark acceptance.',criterion_provenance=dict(original_v2_thresholds_unchanged=True,lid_contact_direction_addendum='Requires direct lid contact and positive opening, not passive closure or base-only contact; same existing60deg/.05N/.1s',source_window='Deterministic first open cycle from original object reference, never aligned to simulation outcome',hand_limit_quality_guard='0.02rad residual screen reused from existing object-joint limit tolerance; not a physical hardware accuracy or source-target tracking tolerance; added quality screen, not threshold relaxation'),source_arrays_or_timestamps_modified=False,full_task_acceptance=False)
a.output.write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k not in ('opening_contact_episodes','criterion_provenance')}))
