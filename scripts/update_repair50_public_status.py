"""Export scalar public progress and per-ID evidence links; no licensed arrays."""
from pathlib import Path
from datetime import datetime, timezone
import json

root=Path(__file__).resolve().parents[1]
source=root/'outputs/repair50_20261019/source_progress'
status=json.loads((root/'reports/repair50_20261019/current_status.json').read_text())
contact=json.loads((root/'reports/repair50_resume_20261020/contact_progress_v53.json').read_text())
assert status['end_to_end_completed']==contact['end_to_end_completed']==0
report=dict(schema='repair50-public-progress-v2',updated_utc=datetime.now(timezone.utc).isoformat(),
            status='ACTIVE_CS01_REPAIR',total=50,end_to_end_accepted=0,
            arctic_native_hand_object_kinematic_replays_verified=47,
            arctic_full_body_G1_verified=0,
            arctic_source_full_body_SMPLX_FK_verified=47,
            arctic_source_full_body_frames_verified=33000,
            licensed_SMPLX_model_dependency='Resolved privately; no model weights or source trajectories published',
            astra_reviewed=50,astra_accepted=0,astra_first_review_outcomes=status['astra_review_outcomes'],
            source_persona_behavioral_successes_validated=0,
            scope='Source identity, source FK, morphology, replay, geometry, physical task and persona success are separate gates',
            original_source_arrays_or_timestamps_modified=False,
            inferred_wrist_and_finger_adapters_are_separate=True,
            licensed_models_or_source_trajectories_included=False,
            latest_contact_geometry=contact['latest_geometry'],
            latest606_physical_controls=contact['latest_physical_controls'],
            samples=[])
report['latest606_physical_controls'].pop('private_evidence',None)
if 'source_wrist_calibration_and_tracking' in contact:
    report['source_wrist_calibration_and_tracking']=contact['source_wrist_calibration_and_tracking']
coordinate_path=source/'body_hand_coordinates47_v58.json'
if coordinate_path.exists():
    coordinate=json.loads(coordinate_path.read_text())
    assert {r['id'] for r in coordinate['samples']}==set(range(454,501))
    report['source_body_hand_coordinate_check']=dict(ids=47,frames=sum(r['frames'] for r in coordinate['samples']),
        raw_MANO_loaded_wrist_max_error_m=max(r['hands'][s]['raw_MANO_to_loaded_wrist_error_m']['max'] for r in coordinate['samples'] for s in ('left','right')),
        SMPLX_MANO_wrist_max_difference_m=max(r['hands'][s]['source_SMPLX_to_loaded_wrist_error_m']['max'] for r in coordinate['samples'] for s in ('left','right')),
        separate_source_fits_not_automatically_corrected=True)
for row in status['samples']:
    n=row['id']
    public=dict(id=n,evidence_link=row['evidence_link'],overall_complete=False,
                astra_reviewed=row['astra_review_completed'],astra_accepted=False,
                astra_review_scope='Initial per-ID review; later experiments have separate component reviews')
    prototype=source/f'arctic{n}_body_adapter_v63.json'
    if prototype.exists():
        body=json.loads(prototype.read_text())
        public['source_position_morphology_prototype']=dict(frames=body['frames'],
            human_wrist_position_error_m=body['human_wrist_position_error_m'],
            maximum_derived_joint_speed_rad_s=body['maximum_derived_body_joint_speed_rad_s'],
            torso_direction_error_degrees=body['torso_direction_error_degrees'],
            source_target='SMPL-X wrists/elbows; not substituted MANO targets',
            existing_NTU_body23_or_Sharpa_baseline_changed=False,
            scope='New explicit ARCTIC morphology experiment; no G1 hand attachment, physics or task acceptance',
            limitations=body['mapping_limitations'])
    report['samples'].append(public)
assert {r['id'] for r in report['samples']}==set(range(454,501))|{605,606,607}
grip_path=root/'reports/repair50_resume_20261020/grip_dynamics_v147.json'
if grip_path.exists():
    grip=json.loads(grip_path.read_text(encoding='utf-8'))
    assert grip['end_to_end_accepted']==0
    report['sports_grip_component_evidence']=grip
    report['historical606_physical_controls_v47']=report['latest606_physical_controls']
    current=next(v for v in grip['experiments'] if v['id']==606 and v['variant']=='canonical_zero_preload_pair_material')
    positive=next(t for t in current['trials'] if t['mode']=='source')
    negative=next(t for t in current['trials'] if t['mode']=='held')
    report['latest606_physical_controls']=dict(id=606,experiment=current['variant'],
        positive_trials=1,positive_passes=int(positive['physical_task_success']),
        matched_held_trials=1,matched_held_rejects=int(not negative['physical_task_success']),
        initial_twist='Both actually read back as zero',
        no_object_runtime_pose_commands=True,no_object_external_forces=True,no_object_constraints=True,
        report_sha256=current['report_sha256'],full_task_accepted=False)
followup_path=root/'reports/repair50_resume_20261020/initial_twist_material_v168.json'
if followup_path.exists():
    followup=json.loads(followup_path.read_text(encoding='utf-8'))
    assert followup['full_accepted']==0
    report['sports_followup_components']=followup
(root/'reports/repair50_20261019/public_status.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(dict(status=report['status'],ids=len(report['samples']),end_to_end_accepted=0)))
