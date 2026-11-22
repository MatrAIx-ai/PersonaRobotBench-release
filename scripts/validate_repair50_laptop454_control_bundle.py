"""Bind one functional scene interaction to matched physical counterfactuals.

Does not certify hardware limits, exact tracking, wrong-action or persona success.
"""
from pathlib import Path
import argparse,json,hashlib,subprocess,sys
import numpy as np
from pxr import Usd
p=argparse.ArgumentParser();p.add_argument('--controls',type=Path,required=True);p.add_argument('--package',type=Path,required=True);p.add_argument('--phase',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--audit-output-dir',type=Path);a=p.parse_args();assert not a.output.exists();sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();rows={};traces={};stages={};checks={}
audit_directory=a.audit_output_dir or a.controls
if a.audit_output_dir:a.audit_output_dir.mkdir(parents=True,exist_ok=False)
contracts=a.package/'contracts.json';assert sha(contracts)=='511678577ab2802e584dadcb92e67a327bcdd5834faba127789345e66cbd8c59'
for mode in ('source','held','ablation'):
 trial=a.controls/mode;report=json.loads((trial/'report.json').read_text());audit=audit_directory/f'single_task_audit_v3_{mode}.json';assert not audit.exists()
 subprocess.run([sys.executable,str(Path(__file__).with_name('audit_repair50_laptop454_single_task_v3.py')),'--trial',str(trial),'--package',str(a.package),'--source-phase',str(a.phase),'--output',str(audit)],check=True,capture_output=True,text=True)
 result=json.loads(audit.read_text());rows[mode]=dict(report=report,audit=result,audit_sha256=sha(audit),report_sha256=sha(trial/'report.json'))
 with np.load(trial/'private_measured_trace.npz',allow_pickle=False) as z:traces[mode]={k:z[k].copy() for k in z.files}
 stages[mode]=Usd.Stage.Open(str(trial/'private_physical_initial.usdc'))
checks['source_functional_component']=rows['source']['audit']['positive_component_outcome']=='PASS'
matched=['input_motion_sha256','native_clock_sha256','source_frames','initial_twist','initial_measured_object_state','numerical_solver_probe','author_object_dynamics','authored_passive_return_hinge','source_hand_collider_filters','runtime_hand_dof_model']
checks['matched_source_initial_object_and_mechanics']=all(rows[mode]['report'][key]==rows['source']['report'][key] for mode in ('held','ablation') for key in matched)
def attrs(stage):return {(str(p.GetPath()),a.GetName()):str(a.Get()) for p in stage.Traverse() for a in p.GetAttributes() if a.GetName()!='viewPickingId'}
attrs_source=attrs(stages['source']);diffs={}
for mode in ('held','ablation'):
 candidate=attrs(stages[mode]);diffs[mode]=[str(k) for k in attrs_source.keys()|candidate.keys() if attrs_source.get(k)!=candidate.get(k)]
checks['initial_usd_attributes_identical']=not any(diffs.values())
negative_states={}
for mode in ('held','ablation'):
 x=traces[mode];angle=np.unwrap(x['hinge_angle_rad']);rise=angle-np.minimum.accumulate(angle)
 negative_states[mode]=dict(maximum_positive_opening_rad=float(rise.max()),hinge_range_rad=[float(angle.min()),float(angle.max())],maximum_measured_hand_contact_N=float(x['hand_force'].sum((1,2)).max()),source_draft_outcome=rows[mode]['audit']['checks']['frozen_v2_task_conditions_pass'])
 checks[mode+'_rejected_by_actual_opening_state']=float(rise.max())<np.pi/3
 checks[mode+'_task_criterion_rejected']=rows[mode]['audit']['checks']['frozen_v2_task_conditions_pass'] is False
checks['same_original_motion_in_contact_ablation']=np.array_equal(traces['source']['source_finger_joint_references_rad_native'],traces['ablation']['source_finger_joint_references_rad_native'])
checks['same_full_clock_all_controls']=all(np.array_equal(traces['source']['time'],traces[mode]['time']) for mode in ('held','ablation'))
source=rows['source']['report'];x=traces['source'];limits={}
for data in source['runtime_hand_dof_model'].values():limits.update(zip(data['names'],data['maximum_velocity_rad_s']))
ratio=abs(x['runtime_hand_dof_velocity_rad_s'])/np.array([limits[n] for n in x['finger_joint_names'].tolist()]);idx=np.unravel_index(np.argmax(ratio),ratio.shape)
out=dict(schema='single_laptop454_functional_scene_control_bundle_v1',validator_script_sha256=sha(Path(__file__)),id=454,sample_id=source['sample_id'],variant='AUTHORED_PASSIVE_RETURN_HINGE_NATIVE_SHARPA',checks=checks,failed_checks=[k for k,v in checks.items() if not v],functional_scene_interaction='PASS' if all(checks.values()) else 'FAIL',source_positive=rows['source']['audit'],negative_actual_states=negative_states,initial_usd_attribute_differences=diffs,bindings={mode:{k:v for k,v in row.items() if k!='report'} for mode,row in rows.items()},velocity_diagnostic=dict(maximum_actual_sdk_speed_to_authored_limit_ratio=float(ratio[idx]),worst_joint=x['finger_joint_names'].tolist()[idx[1]],worst_time_s=float(x['time'][idx[0]]),declared_joint_speed_limit_conformance='FAIL_MEASURED_SPEED_LIMIT_EXCEEDED',hardware_speed_feasibility='NOT_ACCEPTED; actual transient velocities exceed declared actuator speed limits; functional scene interaction PASS does not certify motor velocity feasibility'),remaining=['Source tracking fidelity and full hardware velocity feasibility','Strong effective wrong-action control','Source-persona behavioral validation'],source_motion_or_timestamps_modified=False,full_benchmark_or_persona_acceptance=False,scope='One functional scene interaction under declared reference replay dynamics with measured object state and matched no-action/contact ablations. Not a hardware-feasible robot demonstration or full persona-task acceptance.')
a.output.write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k not in ('source_positive','bindings')}))
