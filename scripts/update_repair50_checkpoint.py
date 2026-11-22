"""Bind per-ID progress to actual reports without conflating replay and success."""
from pathlib import Path
import json
from datetime import datetime, timezone

root=Path(__file__).resolve().parents[1]
out=root/'reports/repair50_20261019'
baseline=json.loads((out/'baseline.json').read_text())
audit=json.loads((root/'outputs/repair50_20261019/arctic_acquisition/arctic47_source_audit.json').read_text())
sources={r['id']:r for r in audit['samples']}
progress=root/'outputs/repair50_20261019/source_progress'
lower_controls_path=progress/'lower_bench_physical_controls_v1.json'
lower_controls=json.loads(lower_controls_path.read_text()) if lower_controls_path.exists() else None
lower_control_rows={r['id']:r for r in lower_controls['samples']} if lower_controls else {}
rim_controls_path=progress/'retention_rim_physical_controls_v1.json'
rim_controls=json.loads(rim_controls_path.read_text()) if rim_controls_path.exists() else None
rim_control_rows={r['id']:r for r in rim_controls['samples']} if rim_controls else {}
cohort_path=progress/'lower_bench_shard0_completed_controls_v1.json'
cohort=json.loads(cohort_path.read_text()) if cohort_path.exists() else None
cohort_rows={r['id']:r for r in cohort['samples']} if cohort else {}
latest_evidence={}
for label,filename in [('observer_v4','observer_v4_controls_checkpoint_v1.json'),
                       ('broad_workbench15','broad_workbench15_controls_checkpoint_v1.json'),
                       ('table_mounted_broad_workbench_v5','table_mounted_broad_workbench_controls_v5.json'),
                       ('table_mounted_rim_observer_v5','table_mounted_rim_observer_controls_v5.json'),
                       ('local_private_native_relocation','local_private_native47_relocation_v1.json')]:
    path=progress/filename
    if path.exists():
        data=json.loads(path.read_text(encoding='utf-8'))
        latest_evidence[label]=(path,{x['id']:x for x in data['samples']})
fidelity_path=progress/'positive_component_source_object_fidelity9_v1.json'
fidelity=json.loads(fidelity_path.read_text(encoding='utf-8')) if fidelity_path.exists() else None
fidelity_rows={x['id']:x for x in fidelity['samples']} if fidelity else {}
astra_path=out/'astra_independent_review_v1.json'
astra=json.loads(astra_path.read_text(encoding='utf-8')) if astra_path.exists() else None
astra_rows={x['id']:x for x in astra['samples']} if astra else {}
if astra:
    assert set(astra_rows)==set(range(454,501))|{605,606,607}
    assert all(x['review_completed'] and x['dispatcher_selected_astra_review_completed'] for x in astra_rows.values())
    assert astra['dispatcher_selected_model']=='gpt-6-astra' and astra['review_invocations']==1
lower_geometry_path=progress/'arctic47_secondary_workbench_survey_v1/report.json'
lower_geometry=json.loads(lower_geometry_path.read_text()) if lower_geometry_path.exists() else None
raw_body_path=progress/'raw_full_body_parameters47_v1.json'
raw_body=json.loads(raw_body_path.read_text()) if raw_body_path.exists() else None
raw_body_rows={r['id']:r for r in raw_body['samples']} if raw_body else {}
smplx_path=progress/'smplx_source47_v3.json'
if not smplx_path.exists():smplx_path=progress/'smplx_source47_v2.json'
smplx_decode=json.loads(smplx_path.read_text()) if smplx_path.exists() else None
smplx_rows={}
if smplx_decode:
    assert smplx_decode['status']=='PASS_SELECTED_SOURCE_SMPLX_FK_ONLY'
    assert not smplx_decode['source_arrays_or_timestamps_modified']
    assert not smplx_decode['G1_retarget_or_replay_validated']
    smplx_rows={r['id']:r for r in smplx_decode['samples']}
    assert set(smplx_rows)==set(range(454,501))
    assert all(r['status']=='PASS_SOURCE_SMPLX_FK' and
               r['model_full_pose_equals_released_parameters_after_float32_conversion'] and
               not r['frame_order_or_clock_modified'] for r in smplx_rows.values())
decode=json.loads((progress/'mano_decode47.json').read_text()) if (progress/'mano_decode47.json').exists() else None
objects=json.loads((progress/'object_library47.json').read_text()) if (progress/'object_library47.json').exists() else None
decoded={r['id']:r for r in decode['samples']} if decode else {}
modeled={r['id']:r for r in objects['samples']} if objects else {}
loaded={}
mapped={};replayed={}
acceptance_path=progress/'arctic47_replay_acceptance_v1.json'
accepted={}
if acceptance_path.exists():
    acceptance=json.loads(acceptance_path.read_text());assert acceptance['status']=='PASS_ALL_47_ORIGINAL_FRAME_PACKAGES_AND_NATIVE_REPLAYS'
    accepted={r['id']:r for r in acceptance['samples']};assert set(accepted)==set(range(454,501))
persona_path=progress/'source_persona_audit_v2.json'
personas={}
if persona_path.exists():
    persona=json.loads(persona_path.read_text());assert persona['status']=='PASS_SOURCE_IDENTITY_AND_SUPPORT_AUDIT' and not persona['failures']
    personas={r['id']:r for r in persona['samples']}
for glob,table,status in [('native_ik_shard_*.json',mapped,'PASS_SOURCE_PRESERVATION_AND_MORPHOLOGY_FK'),
                          ('native_replay_shard_*.json',replayed,'PASS_ALL_FRAME_NATIVE_KINEMATIC_REPLAY')]:
    for path in sorted(progress.glob(glob)):
        record=json.loads(path.read_text())
        for sample in record['samples']:
            if sample['status']!=status:continue
            assert sample['id'] not in table
            table[sample['id']]={**sample,'local_report':path.relative_to(root).as_posix()}
for path in sorted(progress.glob('native_load_shard_*.json')):
    record=json.loads(path.read_text());assert record['status']=='PASS_ALL_SELECTED_ORIGINAL_SOURCE_AUDITS'
    assert set(record['expected_ids'])=={r['id'] for r in record['samples']}
    for sample in record['samples']:
        assert sample['id'] not in loaded and sample['status']=='PASS_ORIGINAL_SOURCE_TO_NATIVE_LOADED'
        loaded[sample['id']]={**sample,'local_report':path.relative_to(root).as_posix()}
contact_checkpoint_path=progress/'arctic47_contact_evidence_checkpoint_v1.json'
contact_trials={}
if contact_checkpoint_path.exists():
    checkpoint=json.loads(contact_checkpoint_path.read_text())
    assert checkpoint['measured_trials']==94 and not checkpoint['source_arrays_or_timestamps_modified']
    for item in checkpoint['samples']:
        contact_trials.setdefault(item['id'],[]).append(item)
mobile_fixture_path=progress/'native_mobile_g1_fixture_v1.json'
mobile_fixtures={}
if mobile_fixture_path.exists():
    item=json.loads(mobile_fixture_path.read_text())
    assert item['scope']=='MOBILITY_AND_INIT_FIXTURE_ONLY'
    mobile_fixtures={r['id']:r for r in item['samples']}
mapping_diagnostic_path=progress/'source_contact_mapping47_v2.json'
mapping_diagnostics={}
if mapping_diagnostic_path.exists():
    item=json.loads(mapping_diagnostic_path.read_text())
    assert item['status']=='READ_ONLY_SOURCE_CONTACT_MAPPING_DIAGNOSTIC'
    assert not item['source_arrays_or_timestamps_changed'] and not item['task_success_claim']
    mapping_diagnostics={r['id']:r for r in item['samples']}
    assert set(mapping_diagnostics)==set(range(454,501))
rows=[]
ntu_persona_path=progress/'ntu3_source_persona_audit_v1.json'
ntu_personas={}
if ntu_persona_path.exists():
    record=json.loads(ntu_persona_path.read_text())
    assert record['status']=='PASS_3_IDENTITY_RAW_SOURCE_AND_CAMERA_LEAKAGE_AUDITS'
    assert not record['source_persona_success_claim']
    ntu_personas={item['id']:item for item in record['samples']}
compatibility_path=progress/'arctic47_source_contract_compatibility_v2.json'
compatibility={}
if compatibility_path.exists():
    record=json.loads(compatibility_path.read_text());assert not record['source_motion_or_timestamps_changed']
    compatibility={item['id']:item for item in record['samples']}
support_path=progress/'arctic47_support_survey_v1.json'
support_survey={}
if support_path.exists():
    record=json.loads(support_path.read_text());assert record['status']=='COMPLETED_SCENE_GEOMETRY_SURVEY'
    support_survey={item['id']:item for item in record['samples']}
    assert set(support_survey)==set(range(454,501))
for original in baseline['samples']:
    n=original['id']
    row={'id':n,'evidence_link':original['evidence_link'],'owner':'current Codex task 01a0f426-f5da-7f01-95c0-3c322cbe6f02',
         'physical_interaction':'NOT_VALIDATED','physical_positive_control':'NOT_PASSED',
         'physical_negative_control':'NOT_VALIDATED','replay_packaging_complete':'NOT_COMPLETE',
         'replay_verification':'NOT_RUN','task_criteria':'PENDING_SEMANTIC_REVIEW',
         'astra_validation':'NOT_RUN','source_persona_behavior':'NOT_VALIDATED',
         'source_persona_success_claim':False,'overall_complete':False}
    if n in sources:
        source=sources[n]
        row.update(sample_id=source['sample_id'],source_identity_binding=source['exact_source_identity_binding'],
            raw_parameters_and_templates='PASS',source_frames=source['frames'],
            full_body_missing_dependency='SMPL-X licensed model acquisition; hand/object route is available',
            source_audit='outputs/repair50_20261019/arctic_acquisition/arctic47_source_audit.json')
        if n in decoded:
            record=decoded[n]
            assert record['status']=='PASS_SOURCE_MANO_FK' and record['source_order_preserved'] and not record['retiming']
            assert record['frames']==source['frames']
            row.update(human_hand_source_geometry='PASS_ALL_ORIGINAL_FRAMES',
                       human_hand_geometry_evidence='outputs/repair50_20261019/source_progress/mano_decode47.json')
        if n in modeled:
            record=modeled[n]
            assert record['initial_source_object_transform_readback']=='PASS'
            row.update(object_asset='ARTICULATED_SOURCE_MESH_AND_COLLISION_ONLY',
                       shared_object_asset_sha256=record['shared_asset_sha256'],
                       object_asset_evidence='outputs/repair50_20261019/source_progress/object_library47.json')
        single=progress/f'native_loaded{n}_v2_source_audit.json'
        if single.exists():
            record=json.loads(single.read_text());assert record['id']==n and record['status']=='PASS_ORIGINAL_SOURCE_TO_NATIVE_LOADED'
            row.update(native_source_parameters_and_object_fk='PASS',native_source_audit=single.relative_to(root).as_posix())
        if n in loaded:
            row.update(native_source_parameters_and_object_fk='PASS',native_source_audit=loaded[n]['local_report'])
        processed=progress/f'processed{n}_audit.json'
        if processed.exists():
            record=json.loads(processed.read_text());assert record['id']==n and record['status']=='PASS_SOURCE_PRESERVATION_AND_MORPHOLOGY_FK'
            row.update(morphology_mapping='PASS_SOURCE_PRESERVATION_AND_INDEPENDENT_FK',
                       morphology_mapping_audit=processed.relative_to(root).as_posix(),
                       tracking_quality=record['quality']['hands'])
        if n in mapped:
            row.update(morphology_mapping='PASS_SOURCE_PRESERVATION_AND_INDEPENDENT_FK',
                       morphology_mapping_audit=mapped[n]['local_report'])
        if n in replayed:
            row.update(replay_verification='PARTIAL_HAND_OBJECT_ONLY_FULL_BODY_PENDING',
                       hand_object_replay_verification='PASS_ALL_FRAME_SOURCE_MORPHOLOGY_AND_OBJECT_KINEMATIC',
                       full_body_G1_replay_verification='NOT_RUN_SMPLX_MODEL_PENDING',
                       replay_evidence=replayed[n]['local_report'],
                       replay_visual_review='PENDING',source_only_portable_bundle='PASS_PRIVATE_DIAGNOSTIC_ONLY')
        if n in accepted:
            row.update(source_replay_package_binding='PASS_ORIGINAL_FRAMES_IDENTITY_SHARED_MESH_AND_HASH_BINDINGS',
                       source_replay_package_binding_evidence=acceptance_path.relative_to(root).as_posix(),
                       same_class_source_object_mesh_consistency='PASS',
                       source_only_portable_bundle='PASS_PRIVATE_SOURCE_MORPHOLOGY_AND_OBJECTS_ONLY')
        if n in personas:
            item=personas[n];assert item['identity_and_split_audit']=='PASS'
            row.update(source_persona_identity_and_support_split='PASS',
                       independent_same_object_action_support_count=len(item['independent_support_ids']),
                       source_persona_behavior=item['behavioral_evidence_status'],
                       source_persona_audit_evidence=persona_path.relative_to(root).as_posix())
        if n==454 and (progress/'physics454_articulated_fingers_v1.json').exists():
            measured=json.loads((progress/'physics454_articulated_fingers_v1.json').read_text())
            assert measured['id']==454 and measured['status']=='MEASURED_PHYSICAL_CONTACT_REPLAY'
            row.update(physical_interaction='MEASURED_DYNAMIC_OBJECT_AND_REAL_HAND_CONTACT_NOT_FULL_TASK_SUCCESS',
                       physical_positive_control='NOT_PASSED_FULL_LID_OPERATION',
                       measured_source_finger_joint_rmse_rad=measured['source_finger_actual_tracking']['rmse_rad'],
                       measured_hinge_min_max_rad=measured['measured_hinge_min_max_rad'],
                       physical_measurement_evidence='outputs/repair50_20261019/source_progress/physics454_articulated_fingers_v1.json')
    else:
        path=root/f'outputs/repair50_20261019/native_review/native_verification/{n}/verification.json'
        report=json.loads(path.read_text())
        assert report['number']==n and report['status']=='PASS_ISAAC_RENDER' and report['max_matrix_error']==0.
        row.update(sample_id=report['key'],source_identity_binding='PASS_FILENAME_AND_PACKAGE_ID',
            source_only_portable_bundle='PASS_PRIVATE_ONLY',replay_verification='PASS_SOURCE_BODY_ONLY',
            replay_evidence=path.relative_to(root).as_posix(),task_criteria='EXISTING_SCOPED_IMPLEMENTATION',
            physical_positive_control='PREVIOUS_RUN_FAILED')
        if n==607:
            row.update(physical_positive_control='FAIL_NEW_LOWER_RIGHT_AND_MATERIAL_CANDIDATES',
                physical_negative_control='HELD_INITIAL_NEGATIVE_REJECTED',
                measured_object_state='RECORDED_IN_CS01_PRIVATE_NPZ',
                physical_interaction='NO_HAND_CONTACT_IN_NEW_CANDIDATES')
            positive=progress/'physics607_left_dynamic_source_v1.json'
            negative=progress/'physics607_left_dynamic_held_v1.json'
            if positive.exists() and negative.exists():
                pos=json.loads(positive.read_text())['samples'][0]
                neg=json.loads(negative.read_text())['samples'][0]
                assert pos['number']==neg['number']==607
                assert pos['contact_replay_outcome']['task_outcome']==neg['contact_replay_outcome']['task_outcome']=='FAIL'
                row.update(physical_positive_control='FAIL_PHYSICAL_LEFT_FINGER_PRELOAD',
                           physical_negative_control='HELD_INITIAL_NEGATIVE_REJECTED_WITH_REAL_HAND_CONTACT',
                           physical_interaction='TRANSIENT_CONTACT_NOT_SUSTAINED_GRASP_OR_CONTROLLED_BOUNCES',
                           physical_control_evidence=[positive.relative_to(root).as_posix(),negative.relative_to(root).as_posix()])
            positive=progress/'physics607_small_opposed_SI_source_v1.json';negative=progress/'physics607_small_opposed_SI_held_v1.json'
            if positive.exists() and negative.exists():
                pos=json.loads(positive.read_text())['samples'][0];neg=json.loads(negative.read_text())['samples'][0]
                assert not pos['contact_replay_outcome']['success'] and not neg['contact_replay_outcome']['success']
                row.update(physical_positive_control='FAIL_RIGHT_HAND_SMALL_PROP_AND_SI_GAIN_EXPERIMENT',
                           physical_negative_control='HELD_INITIAL_NEGATIVE_REJECTED',
                           physical_interaction='INITIAL_CONTACT_TOO_BRIEF_NO_CONTROLLED_BOUNCES',
                           authored_scene_variant='0.075 m radius ball experiment; 0.105 m baseline retained; task thresholds unchanged',
                           physical_control_evidence=[positive.relative_to(root).as_posix(),negative.relative_to(root).as_posix()])
    if n in ntu_personas:
        item=ntu_personas[n];assert item['identity_and_raw_source_binding']=='PASS'
        row.update(source_identity_binding='PASS_RAW_SKELETON_METADATA_AND_PERFORMER',
                   source_persona_identity_and_camera_leakage_audit='PASS',
                   source_persona_audit_evidence=ntu_persona_path.relative_to(root).as_posix(),
                   same_capture_camera_ids_excluded_from_support=item['same_capture_other_camera_ids_excluded'],
                   source_persona_behavior='NOT_VALIDATED_NO_EXPLICIT_PREFERENCE_METADATA',
                   clock_provenance=item['clock_provenance'])
    if n in compatibility:
        row.update(authored_contract_source_kinematic_review_flags=compatibility[n]['semantic_review_flags'],
                   authored_contract_source_diagnostic_evidence=compatibility_path.relative_to(root).as_posix())
    if n in support_survey:
        row.update(initial_support_native_hand_clearance=support_survey[n]['status'],
                   initial_support_geometry_survey_evidence=support_path.relative_to(root).as_posix(),
                   support_full_body_G1_clearance='NOT_RUN_SMPLX_MODEL_PENDING')
        if support_survey[n]['status']=='CLEAR_ALL_FRAME_SUPPORT_CANDIDATE':
            row['new_physical_pair_batch']='DISPATCHED_ON_CS01_NOT_ACCEPTED_AS_SUCCESS'
    if n==458:
        positive=progress/'arctic458_exact_support_source_v2_report.json'
        negative=progress/'arctic458_exact_support_held_v2_report.json'
        score=progress/'arctic458_exact_support_source_v2_object_score_v2.json'
        if positive.exists() and negative.exists() and score.exists():
            pos=json.loads(positive.read_text());neg=json.loads(negative.read_text());scored=json.loads(score.read_text())
            assert pos['status']==neg['status']=='MEASURED_PHYSICAL_CONTACT_REPLAY' and not scored['success']
            row.update(physical_positive_control='FAIL_DROPPED_AND_OPERATION_NOT_HAND_CONTROLLED',
                       physical_negative_control='HELD_INITIAL_NEGATIVE_REJECTED_NO_HAND_CONTACT',
                       physical_interaction='TRANSIENT_HAND_CONTACT_WITH_UNSUCCESSFUL_OPERATION',
                       refined_initial_support_native_hand_clearance='PASS_CONVEX_HULL_NATIVE_FRAME_CANDIDATE',
                       physical_control_evidence=[p.relative_to(root).as_posix() for p in (positive,negative,score)],
                       physical_measurement_evidence=positive.relative_to(root).as_posix())
    if n==454:
        positive=progress/'arctic454_contact_calibrated_source_v2_report.json'
        negative=progress/'arctic454_contact_calibrated_held_v2_report.json'
        score=progress/'arctic454_contact_calibrated_source_v2_object_score_v2.json'
        if positive.exists() and negative.exists() and score.exists():
            pos=json.loads(positive.read_text());neg=json.loads(negative.read_text());scored=json.loads(score.read_text())
            assert pos['measurement_schema']==neg['measurement_schema']=='arctic_physical_state_v3'
            assert pos['status']==neg['status']=='MEASURED_PHYSICAL_CONTACT_REPLAY' and not scored['success']
            row.update(physical_positive_control='FAIL_DROPPED_AFTER_REAL_LID_ARTICULATION',
                       physical_negative_control='HELD_INITIAL_NEGATIVE_REJECTED_NO_HAND_CONTACT',
                       physical_interaction='REAL_ARTICULATION_BUT_OBJECT_RETENTION_FAILED',
                       physical_measurement_evidence=positive.relative_to(root).as_posix(),
                       physical_control_evidence=[p.relative_to(root).as_posix() for p in (positive,negative,score)],
                       measured_source_finger_joint_rmse_rad=pos['source_finger_actual_tracking']['rmse_rad'],
                       measured_hinge_min_max_rad=pos['measured_hinge_min_max_rad'],
                       actual_contact_slip_and_support_clearance_recorded=True)
    if n==607:
        positive=progress/'physics607_small_contact_SI_source_v2.json'
        negative=progress/'physics607_small_contact_SI_held_v2.json'
        if positive.exists() and negative.exists():
            pos=json.loads(positive.read_text())['samples'][0];neg=json.loads(negative.read_text())['samples'][0]
            assert not pos['contact_replay_outcome']['success'] and not neg['contact_replay_outcome']['success']
            row.update(physical_positive_control='FAIL_RIGHT_HAND_CO_CONTACT_SMALL_PROP_EXPERIMENT',
                       physical_negative_control='HELD_INITIAL_NEGATIVE_REJECTED',
                       physical_interaction='TRANSIENT_CONTACT_NO_CONTROLLED_BOUNCES',
                       physical_control_evidence=[p.relative_to(root).as_posix() for p in (positive,negative)])
        mechanics=progress/'physics607_hand_mechanics_v1.json'
        if mechanics.exists():
            item=json.loads(mechanics.read_text());assert item['id']==607 and item['status']=='FAIL_HAND_MECHANICAL_VALIDITY'
            row.update(physical_positive_control='FAIL_HAND_SELF_INTERSECTION_AND_JOINT_ANCHOR_ERRORS',
                       mechanical_diagnostic_evidence=mechanics.relative_to(root).as_posix(),
                       mechanical_diagnostic_initial_overlap_count=len(item['initial_dynamic_finger_cross_body_overlaps']),
                       next_repair='Source-preserving explicit wrist morphology clearance; retain original 23 non-wrist joints and archived arrays')
    if n in contact_trials:
        trials=contact_trials[n];assert len(trials)==2
        positive=next(x for x in trials if x['control']=='ORIGINAL_FRAME_MORPHOLOGY_REFERENCE')
        negative=next(x for x in trials if x['control']=='HELD_INITIAL_HANDS')
        row.update(physical_positive_control=positive['authored_draft_task_outcome']+'_AUTHORED_DRAFT_HAND_OBJECT_ONLY',
                   physical_negative_control='HELD_NEGATIVE_REJECTED' if negative['authored_draft_task_outcome']=='FAIL' else 'UNEXPECTED_HELD_NEGATIVE_PASS',
                   new_physical_pair_batch='COMPLETED_MEASURED_HAND_OBJECT_ONLY',
                   measured_contact_pair_checkpoint=contact_checkpoint_path.relative_to(root).as_posix(),
                   refined_initial_support_native_hand_clearance='GEOMETRY_CANDIDATE_FULL_BODY_AND_STABILITY_UNPROVEN')
    if n in mapping_diagnostics:
        row.update(source_contact_mapping_diagnostic=mapping_diagnostics[n],
                   source_contact_mapping_diagnostic_evidence=mapping_diagnostic_path.relative_to(root).as_posix())
    if n in mobile_fixtures:
        fixture=mobile_fixtures[n]
        assert not fixture['fixed_base'] and fixture['delivery_collision_disabled_count']==0
        row.update(mobile_model_component_fixture=fixture['status'],
                   mobile_model_component_evidence=mobile_fixture_path.relative_to(root).as_posix(),
                   mobile_model_task_success='NOT_VALIDATED')
    if n==607 and (progress/'physics607_wrist_clear_hand_mechanics_v1.json').exists():
        mechanics_path=progress/'physics607_wrist_clear_hand_mechanics_v1.json'
        row.update(latest_hand_mechanics_component=json.loads(mechanics_path.read_text()),
                   latest_hand_mechanics_evidence=mechanics_path.relative_to(root).as_posix(),
                   physical_positive_control='FAIL_REAL_GRASP_NOT_RETAINED_AFTER_SELF_CLEARANCE_FIX',
                   next_repair='Resolve remaining frame-2 overlap in independent semantically calibrated wrist layer before new physical test')
    if n==607 and (progress/'semantic_tripod607_source_report_v2.json').exists():
        wrist_path=progress/'wrist_semantic_three607_v2.json'
        wrist=json.loads(wrist_path.read_text());assert wrist['frames_with_overlap']==0
        mechanics_path=progress/'semantic_tripod607_held_mechanics_v2.json'
        mechanics=json.loads(mechanics_path.read_text())
        positive_path=progress/'semantic_tripod607_source_report_v2.json'
        positive=json.loads(positive_path.read_text())['samples'][0]
        assert positive['source_file_unchanged'] and not positive['source_keyframes_and_timestamps_edited']
        assert not positive['contact_replay_outcome']['success']
        row.update(physical_positive_control='FAIL_SEMANTIC_WRIST_TRIPOD_NO_CONTROLLED_BOUNCES',
                   physical_negative_control='HELD_NEGATIVE_REJECTED_NO_CONTROLLED_BOUNCES',
                   latest_hand_mechanics_component=mechanics,
                   latest_hand_mechanics_evidence=mechanics_path.relative_to(root).as_posix(),
                   native_wrist_self_clearance_frames=wrist['frames'],
                   native_wrist_self_clearance_overlaps=0,
                   native_wrist_self_clearance_evidence=wrist_path.relative_to(root).as_posix(),
                   latest_measured_sports_outcome=positive['contact_replay_outcome'],
                   latest_measured_sports_evidence=positive_path.relative_to(root).as_posix(),
                   next_repair='Use preserved raw categorical hand-state observations to review independent finger release assumptions; continuous finger angles remain inferred')
    states_path=progress/'ntu3_source_hand_states_v1.json'
    if n in (605,606,607) and states_path.exists():
        states=json.loads(states_path.read_text());assert not states['source_arrays_or_timestamps_modified']
        item=next(r for r in states['samples'] if r['id']==n)
        row.update(source_categorical_hand_state_observations=item['hands'],
                   source_categorical_hand_state_evidence=states_path.relative_to(root).as_posix(),
                   source_continuous_finger_angles='NOT_OBSERVED')
    fit_path=progress/'ball605606_semantic_fit_gate_v1.json'
    if n in (605,606) and fit_path.exists():
        item=next(r for r in json.loads(fit_path.read_text())['samples'] if r['id']==n)
        row.update(latest_initial_grasp_geometry_targets_met=item['requested_fit_targets_met'],
                   latest_initial_grasp_geometry_evidence=fit_path.relative_to(root).as_posix(),
                   next_repair=item['next_action'])
    component_path=progress/'sports607_grip_component_checkpoint_v1.json'
    if n==607 and component_path.exists():
        component=json.loads(component_path.read_text())
        assert not component['complete_task_acceptance'] and not component['source_arrays_or_timestamps_modified']
        static=next(r for r in component['static_components'] if r['name']=='static_grasp607_friction09_duration3_v1')
        assert static['static_grasp_component_pass'] and static['duration_s']==3.
        row.update(initial_static_grasp_component='PASS_3_SECONDS_EXPLICIT_UNCALIBRATED_FINGER_MATERIAL',
                   initial_static_grasp_component_max_drift_m=static['maximum_ball_drift_m'],
                   initial_static_grasp_component_evidence=component_path.relative_to(root).as_posix(),
                   physical_positive_control='FAIL_MOVING_SOURCE_NO_CONTROLLED_BOUNCES_DESPITE_STATIC_GRASP',
                   physical_negative_control='HELD_NEGATIVE_REJECTED_NO_CONTROLLED_BOUNCES',
                   source_categorical_hand_layer='EXTRACTED_AND_PHYSICALLY_TESTED_TASK_STILL_FAILS',
                   next_repair=component['next_repair'])
    bimanual_path=progress/f'bimanual_ball{n}_fit_v2.json'
    if n in (605,606) and bimanual_path.exists():
        item=json.loads(bimanual_path.read_text())
        row.update(latest_bimanual_initial_geometry=item,
                   latest_bimanual_initial_geometry_evidence=bimanual_path.relative_to(root).as_posix(),
                   latest_initial_grasp_geometry_targets_met=False,
                   next_repair='Resolve initial contact geometry under unchanged body and source-consistent independent wrists; bounded bimanual search did not produce a valid grasp')
    mechanics_path=progress/'contact_mechanics_checkpoint_v5.json'
    if mechanics_path.exists():
        mechanics=json.loads(mechanics_path.read_text())
        assert not mechanics['source_arrays_or_timestamps_modified'] and not mechanics['complete_task_acceptance']
        if n==470:
            variant=next(x for x in mechanics['arctic'] if x['name']=='arctic470_passive_dock_source_v2')
            negative=next(x for x in mechanics['arctic'] if x['name']=='arctic470_passive_dock_held_v2')
            row.update(separate_fixed_appliance_variant_positive=variant['score']['task_outcome'],
                       separate_fixed_appliance_variant_negative=negative['score']['task_outcome'],
                       separate_fixed_appliance_variant_source_equivalence='NOT_ESTABLISHED_SOURCE_BASE_MOVES',
                       separate_fixed_appliance_variant_evidence=mechanics_path.relative_to(root).as_posix(),
                       next_repair='Portable source appliance still fails; fixed authored variant is diagnostic only and must not substitute for source-scene/source-persona acceptance')
        if n==607:
            row.update(measured_finger_mechanics_experiments=len(mechanics['sports']),
                       measured_finger_mechanics_evidence=mechanics_path.relative_to(root).as_posix(),
                       next_repair='Reduced-coordinate hand fixes joint-axis mechanics but moving source still loses the ball; no controlled bounce success or full-body physical feasibility claim')
    bounds_path=progress/'ntu3_native_joint_bounds_v1.json'
    if n in (605,606,607) and bounds_path.exists():
        bound=next(x for x in json.loads(bounds_path.read_text())['samples'] if x['id']==n)
        row.update(native_configured_joint_bound_audit=bound['necessary_bound_status'],
                   native_configured_joint_bound_evidence=bounds_path.relative_to(root).as_posix(),
                   native_joint_bound_scope='Configured physical joint tracking only; not a proof about the kinematic-body object task')
    if n in lower_control_rows:
        repaired=lower_control_rows[n]
        row.update(free_object_lower_workbench_positive_metric=repaired['controls'].get('source',{}).get('score',{}).get('task_outcome','PENDING'),
                   free_object_lower_workbench_negative_metric=repaired['controls'].get('held',{}).get('score',{}).get('task_outcome','PENDING'),
                   free_object_lower_workbench_comparable_physical_pair_pass=repaired['physical_pair_pass'],
                   free_object_lower_workbench_evidence=lower_controls_path.relative_to(root).as_posix(),
                   free_object_lower_workbench_scope='Measured hand/object component only; full G1, semantics, source-persona and Astra pending')
    if n in cohort_rows:
        trial=cohort_rows[n]
        row.update(completed_lower_bench_cohort_physical_pair_pass=trial['physical_pair_pass'],
                   completed_lower_bench_cohort_positive=trial['controls']['source']['score']['task_outcome'],
                   completed_lower_bench_cohort_negative=trial['controls']['held']['score']['task_outcome'],
                   completed_lower_bench_cohort_evidence=cohort_path.relative_to(root).as_posix(),
                   completed_lower_bench_cohort_scope='Native hand/object component; v3 slip observation incomplete, v4 remeasurement pending; no full acceptance')
    if n in rim_control_rows:
        variant=rim_control_rows[n]
        row.update(separate_retention_rim_variant_positive=variant['controls'].get('source',{}).get('score',{}).get('task_outcome','PENDING'),
                   separate_retention_rim_variant_negative=variant['controls'].get('held',{}).get('score',{}).get('task_outcome','PENDING'),
                   separate_retention_rim_variant_physical_pair_pass=variant['physical_pair_pass'],
                   separate_retention_rim_variant_evidence=rim_controls_path.relative_to(root).as_posix(),
                   separate_retention_rim_variant_scope='Native hand/object component; separate scene version, no full-body/persona/Astra acceptance')
    for label,(path,entries) in latest_evidence.items():
        if n not in entries:continue
        entry=entries[n]
        if label=='local_private_native_relocation':
            row.update(private_native_replay_bundle_delivered_local=True,
                       private_native_replay_bundle_relocation=entry['status'],
                       private_native_replay_bundle_evidence=path.relative_to(root).as_posix(),
                       private_native_replay_bundle_scope='Source native Sharpa hand/object baseline; no local Isaac runtime or full G1 acceptance')
        else:
            row[label+'_physical_component_pair_pass']=entry['physical_pair_pass']
            row[label+'_evidence']=path.relative_to(root).as_posix()
            row[label+'_scope']='Separate authored scene/measurement version; task semantics, full G1, source-persona and Astra remain pending'
            row['latest_assessed_component_scene']=label
            row['latest_assessed_component_positive']=entry['controls'].get('source',{}).get('score',{}).get('task_outcome','PENDING')
            row['latest_assessed_component_negative']=entry['controls'].get('held',{}).get('score',{}).get('task_outcome','PENDING')
            if entry['physical_pair_pass']:
                row.setdefault('historical_baseline_physical_positive_control',row['physical_positive_control'])
                row.setdefault('historical_baseline_physical_interaction',row['physical_interaction'])
                row.update(physical_interaction='MEASURED_HAND_OBJECT_COMPONENT_PASS_SEPARATE_AUTHORED_SCENE',
                           physical_positive_control='PASS_AUTHORED_DRAFT_HAND_OBJECT_COMPONENT_ONLY',
                           physical_negative_control='COMPARABLE_HELD_NEGATIVE_REJECTED',
                           latest_validated_component_scene=label,
                           latest_validated_component_evidence=path.relative_to(root).as_posix())
            elif entry.get('physical_pair_complete'):
                row.update(physical_interaction='MEASURED_HAND_OBJECT_COMPONENT_FAILURE',
                           physical_positive_control='FAIL_LATEST_AUTHORED_DRAFT_HAND_OBJECT_COMPONENT',
                           latest_failed_component_evidence=path.relative_to(root).as_posix())
    if n in fidelity_rows:
        comparison=fidelity_rows[n]
        row.update(measured_source_object_translation_rmse_m=comparison['parts']['bottom']['world_translation_error_m']['rmse'],
                   measured_source_object_rotation_p95_rad=comparison['parts']['bottom']['rotation_geodesic_error_rad']['p95'],
                   measured_source_object_fidelity_evidence=fidelity_path.relative_to(root).as_posix(),
                   source_persona_interaction_status='NOT_VALIDATED_MEASURED_OBJECT_TRAJECTORY_DEVIATION_REPORTED',
                   source_persona_success_claim=False)
    if n==457:
        canonical_path=progress/'contact_observer_v4/canonical_check_v4.json'
        if canonical_path.exists():
            canonical=json.loads(canonical_path.read_text(encoding='utf-8'))['results']['execution']
            assert canonical['complete'] and canonical['status']=='FAIL'
            row.update(strict_measured_stable_grasp='FAIL',strict_measured_stable_grasp_evidence=canonical_path.relative_to(root).as_posix(),
                strict_measured_stable_grasp_failures=[x['test'] for x in canonical['conditions'] if x['status']=='FAIL'],
                physical_positive_control='DRAFT_COMPONENT_PASS_BUT_STRICT_STABLE_GRASP_FAIL',
                physical_interaction='MEASURED_CONTACT_WITH_EXCESSIVE_TRANSLATION_AND_SLIP')
    if n in raw_body_rows:
        row.update(raw_fullbody_parameter_source='AVAILABLE_ALL_ORIGINAL_FRAMES_SCHEMA_VERIFIED',
                   raw_fullbody_parameter_source_evidence=raw_body_path.relative_to(root).as_posix(),
                   fullbody_G1_adapter_status='NOT_IMPLEMENTED_OR_VALIDATED',
                   fullbody_source_validation_dependency='Licensed SMPL-X model required for exact human body FK/mesh validation; source pose parameters themselves are present')
    if n==606 and (progress/'bimanual606_clearance_checkpoint_v15.json').exists():
        clearance_path=progress/'bimanual606_clearance_checkpoint_v15.json'
        clearance=json.loads(clearance_path.read_text())
        assert clearance['id']==606 and not clearance['source_edits'] and not clearance['full_task_acceptance']
        latest=clearance['completed'][-1]
        row.update(latest_native_hand_clearance=latest['report']['status'],
                   latest_native_hand_overlap_frames=latest['overlap_frames'],
                   latest_native_hand_clearance_evidence=clearance_path.relative_to(root).as_posix(),
                   next_repair='Joint native-time left-thumb geometry window around frame59 remains unaccepted; right source open labels47–67 preserved; body23/clock unchanged; then audit substeps and refit initial ball before physical trials')
    if n==606 and (progress/'bimanual606_native_clearance_v16.json').exists():
        native_path=progress/'bimanual606_native_clearance_v16.json';native=json.loads(native_path.read_text())
        assert native['frames']==68 and native['frames_with_overlap']==0 and not native['source_arrays_or_timestamps_modified']
        row.update(latest_native_hand_clearance=native['status'],latest_native_hand_overlap_frames=[],
                   latest_native_hand_clearance_evidence=native_path.relative_to(root).as_posix(),
                   native_hand_clearance_scope=native['scope'])
    if n==606 and (progress/'bimanual606_substep_clearance_v17.json').exists():
        substep_path=progress/'bimanual606_substep_clearance_v17.json';substep=json.loads(substep_path.read_text())
        assert substep['substeps_audited']==537 and substep['native_keys_covered']==68
        assert not substep['source_arrays_or_timestamps_modified']
        row.update(actual_reference_substep_geometry=substep['status'],
                   reference_substeps_audited=substep['substeps_audited'],reference_substeps_with_overlap=substep['overlap_step_count'],
                   reference_substep_geometry_evidence=substep_path.relative_to(root).as_posix(),
                   next_repair='Resolve runtime interpolation collisions using explicitly inferred wrist windows; original body23, sourceclock and source right-finger labels unchanged. Native-only clearance is insufficient; reconnect CS01 and read existing jobs before any dispatch')
    if n==607 and (progress/'mount607_solver_timestep_convergence_v2.json').exists():
        probe_path=progress/'mount607_solver_timestep_convergence_v2.json'
        probe=json.loads(probe_path.read_text())
        assert not probe['source_arrays_or_timestamps_modified'] and probe['full_task_acceptances']==0
        row.update(actual_wrist_palm_mount_convergence_evidence=probe_path.relative_to(root).as_posix(),
                   actual_mount_convergence_task_success=False,
                   actual_mount_convergence_conclusion='960Hz reduces fixed-mount rotation residual about fourfold; moving-source grasp still fails.32/8 iterations do not fix grasp. No stale wrist velocity demonstrated.',
                   next_repair='Torque-aware enclosing initial grip and ball placement; actual patches identify distal-to-proximal migration and thumb near-cap reaction. Smaller timestep and preload reduction do not fix moving grasp; keep source/baseline and criteria unchanged')
        if (progress/'sports607_actual_contact_wrench_v1.json').exists():
            row['actual_contact_patch_wrench_evidence']='outputs/repair50_20261019/source_progress/sports607_actual_contact_wrench_v1.json'
        if (progress/'sports607_reduced_preload_diagnostic_v5.json').exists():
            row['reduced_inferred_preload_diagnostic']='FAIL_MOVING_SOURCE_STATIC_GRASP_RETAINED_NOT_PROMOTED'
            row['reduced_inferred_preload_evidence']='outputs/repair50_20261019/source_progress/sports607_reduced_preload_diagnostic_v5.json'
        if (progress/'sports607_baseline_retention_contact_budget_v1.json').exists():
            row['hypothetical_retention_load_evidence']='outputs/repair50_20261019/source_progress/sports607_baseline_retention_contact_budget_v1.json'
            row['hypothetical_retention_load_scope']='Optimistic contact-only moment LP for exact zero-slip retention, stronger than task. No motor telemetry, task impossibility or success claim.'
    if n in astra_rows:
        reviewed=astra_rows[n]
        row.update(astra_validation='REVIEWED_'+reviewed['review_outcome'],
                   astra_review_completed=True,astra_task_accepted=reviewed['task_accepted'],
                   astra_review_evidence=astra_path.relative_to(root).as_posix(),
                   astra_selected_model=astra['dispatcher_selected_model'],
                   astra_backend_model_independently_attested=reviewed['backend_model_independently_attested'],
                   astra_concrete_gaps=reviewed['concrete_gaps'])
    if n==605:
        projection_path=progress/'ball605_object_only_clearance_projection_v1.json'
        if projection_path.exists():
            projection=json.loads(projection_path.read_text(encoding='utf-8'))
            assert not projection['robot_fingers_and_wrists_changed'] and not projection['source_motion_or_clock_changed']
            row.update(object_only_initial_ball_projection=projection['status'],
                       object_only_initial_ball_projection_translation_m=projection['translation_m'],
                       object_only_initial_ball_projection_minimum_gap_m=projection['final_minimum_gap_m'],
                       object_only_initial_ball_projection_evidence=projection_path.relative_to(root).as_posix(),
                       object_only_initial_ball_projection_physical_success='NOT_VALIDATED')
    if n in smplx_rows:
        body=smplx_rows[n]
        row.update(licensed_smplx_model='ACQUIRED_PRIVATELY_CS01_HASH_VERIFIED',
                   source_fullbody_FK='PASS_SOURCE_SMPLX_FK_ONLY',
                   source_fullbody_FK_frames=body['frames'],
                   source_fullbody_FK_evidence=smplx_path.relative_to(root).as_posix(),
                   full_body_missing_dependency='Model dependency resolved; G1 morphology adapter and physics still unvalidated',
                   full_body_G1_replay_verification='NOT_RUN_G1_ADAPTER_PENDING',
                   support_full_body_G1_clearance='NOT_RUN_G1_ADAPTER_PENDING',
                   fullbody_source_validation_dependency='Source full-body FK verified with licensed model and released subject template; robot replay remains unvalidated')
    rows.append(row)
report={'updated_utc':datetime.now(timezone.utc).isoformat(),'goal_status':'ACTIVE','total':len(rows),
    'raw_arctic_schema_and_templates_passed':47,'native_source_body_replays_passed':3,
    'full_frame_mano_source_geometry_passed':len(decoded),
    'source_articulated_object_assets_built':len(modeled),
    'native_loaded_source_and_object_fk_passed':len(loaded),
    'native_morphology_mapping_audits_passed':len(mapped),
    'native_arctic_hand_object_all_frame_kinematic_replays_passed':len(replayed),
    'native_arctic_hand_object_source_package_bindings_passed':len(accepted),
    'native_arctic_full_body_G1_replays_passed':0,
    'native_arctic_full_body_source_SMPLX_FK_passed':len(smplx_rows),
    'source_persona_identity_and_independent_support_audits_passed':len(personas),
    'source_persona_identity_audit_scope':'Identity and split audit completion; not behavioral or task success',
    'source_persona_targets_with_independent_same_object_action_support':sum(bool(r['independent_support_ids']) for r in personas.values()),
    'source_persona_behavioral_successes_validated':0,
    'source_persona_ntu_identity_raw_source_and_camera_leakage_audits_passed':len(ntu_personas),
    'initial_native_hand_support_geometry_surveys_completed':len(support_survey),
    'initial_native_hand_support_clear_candidates':sum(x['status']=='CLEAR_ALL_FRAME_SUPPORT_CANDIDATE' for x in support_survey.values()),
    'refined_native_hand_support_clear_candidates':checkpoint['native_hand_support_geometry_candidates'] if contact_trials else 0,
    'measured_arctic_contact_trials':checkpoint['measured_trials'] if contact_trials else 0,
    'measured_arctic_contact_trials_scope':'Historical first sweep only; later scene-repair trials are tracked separately',
    'draft_hand_object_positive_passes':checkpoint['authored_draft_positive_passes'] if contact_trials else 0,
    'draft_held_negatives_rejected':checkpoint['authored_draft_held_negatives_rejected'] if contact_trials else 0,
    'lower_workbench_native_hand_clearance_candidates':sum(x['status']=='CLEAR_ALL_FRAME_SUPPORT_CANDIDATE' for x in lower_geometry['samples']) if lower_geometry else 0,
    'free_object_lower_workbench_comparable_physical_pairs_passed':lower_controls['comparable_positive_and_negative_pairs_passed'] if lower_controls else 0,
    'separate_retention_rim_variant_pairs_passed':sum(r['physical_pair_pass'] for r in rim_control_rows.values()),
    'completed_lower_bench_shard0_pairs':cohort['completed_pairs'] if cohort else 0,
    'completed_lower_bench_shard0_component_pairs_passed':sum(r['physical_pair_pass'] for r in cohort_rows.values()),
    'private_native_hand_object_packages_delivered_and_relocation_audited':len(latest_evidence.get('local_private_native_relocation',(None,{}))[1]),
    'contact_slip_observation_caveat':'Historical v3 positive-only normal-force selection omitted signed negative patches. Corrected v4/v5 measurements apply only to individually evidenced reruns; missing slip is never a zero-slip PASS.',
    'raw_fullbody_parameter_sources_schema_verified':len(raw_body_rows),
    'end_to_end_completed':0,'astra_trials':len(astra_rows),
    'astra_trials_scope':'Completed individual reviews under dispatcher-selected gpt-6-astra, not accepted tasks or separately attested backend invocations',
    'astra_review_invocations':astra['review_invocations'] if astra else 0,
    'astra_review_outcomes':astra['review_outcome_counts'] if astra else {},
    'astra_backend_model_independent_attestation_available':astra['backend_model_independent_attestation_available'] if astra else False,
    'source_trajectory_or_timestamp_edits':False,'samples':rows}
previous_path=out/'current_status.json'
if previous_path.exists():
    previous=json.loads(previous_path.read_text(encoding='utf-8'))
    for field in ('resume_work','goal_backend_status','status'):
        if field in previous:report[field]=previous[field]
contact_summary_path=root/'reports/repair50_resume_20261020/contact_progress_v53.json'
if contact_summary_path.exists():
    contact=json.loads(contact_summary_path.read_text(encoding='utf-8'))
    assert contact['end_to_end_completed']==0
    report.setdefault('resume_work',{}).update(
        latest_contact_checkpoint=contact_summary_path.relative_to(root).as_posix(),
        latest_geometry=contact['latest_geometry'],
        latest_physical_controls=contact['latest_physical_controls'])
    by_id={r['id']:r for r in contact['samples']}
    for sample in report['samples']:
        if sample['id'] in by_id:
            sample['resumed_contact_repair']=by_id[sample['id']]
(out/'current_status.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='samples'},indent=2))
