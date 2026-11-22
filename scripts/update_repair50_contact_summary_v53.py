"""Publish aggregate diagnostic progress without restricted trajectory arrays."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

root = Path(__file__).resolve().parents[1]
progress = root/'outputs/repair50_20261019/source_progress'

def read(name):
    path = progress/name
    return json.loads(path.read_text(encoding='utf-8'))

physical = read('canonical606_measured_controls_v47.json')
trials = physical['samples']
source = [r for r in trials if '_source_matched_' in r['name']]
held = [r for r in trials if '_held_matched_' in r['name']]
rest = [r for r in trials if '_held_rest_' in r['name']]
assert len(source)==2 and len(held)==2 and len(rest)==1
geometries = {mode:read(f'canonical606_{mode}_full_geometry_v46.json') for mode in ('carry','gap')}
left = read('left_joint607_18_30_v45.json')
gravity = read('ball606_gravity_aware_v49.json')
assert all(not r['source_arrays_or_timestamps_modified'] for r in geometries.values())
assert not left['source_arrays_or_timestamps_modified']
summary = dict(updated_utc=datetime.now(timezone.utc).isoformat(),
    status='ACTIVE_REPAIRS_NO_FULL_TASK_ACCEPTANCE', end_to_end_completed=0,
    source_body23_arrays_and_original_timestamps_modified=False,
    scope='Aggregates only; source FK, geometry, contact dynamics, task and persona acceptance stay separate',
    latest_geometry={
        '606':dict(modes={k:dict(samples=v['substeps_audited'],native_keys=v['native_keys_covered'],
                                affected_samples=v['overlap_step_count']) for k,v in geometries.items()},
                   collision_criterion='Existing interior-inscribed-ball radius >0.3 mm; not literal zero penetration',
                   scope='Hand/body, both-hand nonadjacent finger links and cross-hand only',
                   canonical_sphere_radius_m=.105,canonical_sphere_mass_kg=.6,
                   physical_success=False),
        '607':dict(samples=left['substeps_audited'],affected_samples=left['overlap_step_count'],
                   status=left['status'],palm_conflicts_reintroduced=True,
                   source_23_body_joints_or_clock_modified=False)},
    latest_physical_controls=dict(id=606,positive_trials=len(source),
        positive_passes=sum(r['task']['success'] for r in source),
        matched_held_trials=len(held),matched_held_rejects=sum(not r['task']['success'] for r in held),
        separate_static_diagnostics=len(rest),separate_static_task_passes=sum(r['task']['success'] for r in rest),
        diagnosis='Canonical ball loses qualified hand contact before0.14s; release has no upward free ascent',
        no_object_runtime_pose_commands=all(r['object_runtime_pose_commands']==0 for r in trials),
        no_object_external_forces=all(r['object_external_forces']==0 for r in trials),
        no_object_constraints=all(r['object_constraints']==0 for r in trials),
        initial_twist='Four matched trials share nonzero initial palm-derived ball twist; held-rest starts at zero',
        private_evidence='outputs/repair50_20261019/source_progress/canonical606_measured_controls_v47.json'),
    initial_gravity_aware_search=dict(candidates=len(gravity['samples']),
        candidates_passing_geometry_and_limited_static_model=sum(r['status']=='STATIC_MODEL_AND_GEOMETRY_CANDIDATE' for r in gravity['samples']),
        interpretation='Limited diagnostic point contacts, not measured dynamics, torque feasibility or an impossibility proof'),
    samples=[dict(id=n,evidence_link=f'https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-{n}',
                  accepted=False,latest_status=status) for n,status in [
                      (605,'NO_NEW_PHYSICAL_PASS'),
                      (606,'TWO_HAND_GEOMETRY_CANDIDATES_BUT_BOTH_PHYSICAL_POSITIVES_FAIL'),
                      (607,'JOINT_ADAPTER_53_OF697_AFFECTED_SAMPLES_NOT_CLEAR')]])
path = root/'reports/repair50_resume_20261020/contact_progress_v53.json'
native_path=progress/'left607_hardware_range_v52.json'
if native_path.exists():
    native=json.loads(native_path.read_text(encoding='utf-8'))
    summary['latest_geometry']['607']['separate_fixed_wrist_native_finger_search']=dict(
        frames=native['frames'],frames_with_overlap=native['frames_with_overlap'],
        status=native['status'],substep_clearance=native['substep_clearance'],
        unobserved_finger_search_bounds='Configured mechanical limits; rate and collision criteria unchanged',
        original_runtime_category_binding_incomplete=True,
        post_run_binding='Independently verified in private v55 archive; future runtime code corrected')
launch_path=progress/'left607_hard_palm_joint18_31_v56_launch.json'
if launch_path.exists():
    launch=json.loads(launch_path.read_text(encoding='utf-8'))
    summary['next_running_experiment_snapshot']=dict(
        id=607,pid_at_launch=launch['pid'],bounded_iterations=launch['bounded_iterations'],
        status='LAUNCHED_NOT_A_COMPLETION_OR_LIVENESS_ASSERTION',
        purpose='Preserve palm clearance while fitting unobserved left fingers and explicit left wrists',
        source_body_or_clock_edits=False,physical_success='NOT_VALIDATED')
completed_window_path=progress/'left607_hard_palm_joint18_31_v56.json'
if completed_window_path.exists():
    completed=json.loads(completed_window_path.read_text(encoding='utf-8'))
    latest=summary['latest_geometry']['607']
    latest.update(affected_samples=completed['overlap_step_count'],status=completed['status'],
                  latest_completed_joint_window='v56_frames18_31',
                  palm_conflicts_reintroduced='Not inferred from aggregate count; inspect per-pair audit',
                  whole_body_and_both_hand_complete_collision_certificate=False)
    summary['samples'][2]['latest_status']='JOINT_ADAPTER_'+str(completed['overlap_step_count'])+'_OF697_AFFECTED_SAMPLES_NOT_CLEAR'
    summary.pop('next_running_experiment_snapshot',None)
buffer_path=progress/'left607_palm_buffer_joint24_35_v62.json'
if buffer_path.exists():
    completed=json.loads(buffer_path.read_text(encoding='utf-8'))
    assert not completed['source_arrays_or_timestamps_modified']
    latest=summary['latest_geometry']['607']
    latest.update(affected_samples=completed['overlap_step_count'],status=completed['status'],
                  latest_completed_joint_window='v62_frames24_35_old_semantic_prior',
                  hard_palm_search_buffer_valid=completed['hard_palm_search_buffer_valid'],
                  scope='Cross-hand, hand/body and left-hand nonadjacent fingers; independent both-hand audit still required',
                  interpretation='Historical lower-conflict candidate; its parent wrist semantic axis was later found miscalibrated; not source-orientation or physical acceptance')
    summary['samples'][2]['latest_status']='HISTORICAL_GEOMETRY_'+str(completed['overlap_step_count'])+'_OF697_AFFECTED_SAMPLES_NOT_CLEAR'
calibration_path=progress/'thumb_anchor_wrist_v75_summary.json'
if calibration_path.exists():
    calibration=json.loads(calibration_path.read_text(encoding='utf-8'))
    summary['source_wrist_calibration_and_tracking']=dict(
        status='CORRECTED_SEMANTIC_CALIBRATION_EXPERIMENTS_NOT_ACCEPTED_EXECUTION',
        defect='Old index-minus-middle lateral axis was approximately90 degrees from Dex3 thumb-side axis',
        correction='Neutral thumb2 joint anchor projected orthogonal to unchanged long-finger axis; no outcome fitting or extra side flip',
        source_observation_gates_changed=False,objects_or_task_outcomes_used=False,
        original_source_arrays_and_clocks_modified=False,source_orientation_tracking='NOT_ACCEPTED',
        continuous_collision_clearance='NOT_ACCEPTED',physical_task_success='NOT_ACCEPTED',samples=[])
    for c in calibration:
        item=dict(id=c['number'],native_keys=c['keys'],v75=c['sides'])
        temporal=root/'outputs/repair50_resume_20261020/private_checkpoint_v1/temporal_thumb_anchor_v77'/str(c['number'])/'report.json'
        if temporal.exists():
            t=json.loads(temporal.read_text(encoding='utf-8'))
            item['v77_source_only_temporal_fit']={s:dict(
                usable_frames=d['usable_frames'],prior=d['prior'],temporal=d['temporal'],
                maximum_native_rate_rad_s=d['maximum_native_rate_rad_s']) for s,d in t['sides'].items()}
            item['v77_static_multistart_scope']='Historical diagnostic; best angle vectors not archived, do not treat as an independently replayable feasibility certificate'
        summary['source_wrist_calibration_and_tracking']['samples'].append(item)
    substep_path=progress/'thumb_anchor607_substeps_v76.json'
    if substep_path.exists():
        substep=json.loads(substep_path.read_text(encoding='utf-8'))
        summary['source_wrist_calibration_and_tracking']['v75_607_separate_geometry_diagnostic']=dict(
            substeps=substep['substeps_audited'],affected_substeps=substep['overlap_step_count'],
            native_keys=substep['native_keys_covered'],scope=substep['scope'],
            status=substep['status'],finger_references='Explicit v43 inference, distinct from historical v62',
            physical_task_success='NOT_VALIDATED')
    exact_path=progress/'exact_wrist_branches_v87.json'
    if exact_path.exists():
        exact=json.loads(exact_path.read_text(encoding='utf-8'))
        summary['source_wrist_calibration_and_tracking']['exact_orientation_branch_audit']=[dict(
            id=r['number'],sides={s:dict(axis_sequence=d['axis_sequence'],counts=d['counts']) for s,d in r['sides'].items()},
            scope=r['source_orientation_feasibility_scope'],task_success='NOT_VALIDATED') for r in exact['samples']]
    for n in (605,606,607):
        summary['samples'][n-605]['source_wrist_orientation_tracking']='NOT_ACCEPTED_AFTER_CALIBRATION_CORRECTION'
bridge_path=progress/'left607_seeded_bridge22_33_v82.json'
if bridge_path.exists():
    bridge=json.loads(bridge_path.read_text(encoding='utf-8'))
    assert not bridge['source_arrays_or_timestamps_modified']
    latest=summary['latest_geometry']['607']
    latest.update(affected_samples=bridge['overlap_step_count'],status=bridge['status'],
                  latest_completed_joint_window='v82_frames22_33_full_mechanical_search',
                  remaining_source_intervals=bridge['remaining_source_intervals'],
                  hard_palm_search_buffer_valid=bridge['hard_palm_search_buffer_valid'],
                  hard_palm_search_scope='104 affected substeps only; not a full-palm-clearance certificate',
                  scope=bridge['audit_scope'],
                  interpretation='Explicit geometric inferred-left bridge; current source orientation not accepted; independent complete both-hand audit and physical controls still required')
    summary['samples'][2]['latest_status']='JOINT_ADAPTER_'+str(bridge['overlap_step_count'])+'_OF697_AFFECTED_SAMPLES_NOT_CLEAR'
    normalized=root/'outputs/repair50_resume_20261020/private_checkpoint_v1/left607_bridge_normalized_v88/report.json'
    if normalized.exists():
        n=json.loads(normalized.read_text(encoding='utf-8'))
        latest['post_run_provenance_correction']=dict(inferred_angles_modified=n['inferred_angles_modified'],
            audit_phase=n['audit_phase'],retroactive_runtime_guards_added=n['retroactive_runtime_guards_added'],
            source_orientation={s:{k:v for k,v in d.items() if k!='frames'} for s,d in n['orientation_audit'].items()},
            native_joint_reference_similarity=n['native_joint_reference_similarity'],
            source_orientation_status='NOT_ACCEPTED',physical_task_success='NOT_VALIDATED')
# Fresh audit binds the clean typed pair directly; historical records remain above.
clear_path=progress/'both_hand607_clean_v108.json'
clean_path=progress/'left607_clean_adapter_pair_v100.json'
if clear_path.exists() and clean_path.exists():
    clear=json.loads(clear_path.read_text(encoding='utf-8'))
    clean=json.loads(clean_path.read_text(encoding='utf-8'))
    assert not clear['source_arrays_or_timestamps_modified']
    assert clear['wrist_adapter_sha256']==clean['normalized_wrist_adapter_sha256']
    assert clear['finger_adapter_sha256']==clean['normalized_finger_adapter_sha256']
    latest=summary['latest_geometry']['607']
    latest.update(affected_samples=clear['overlap_step_count'],samples=clear['substeps_audited'],
        native_keys=clear['native_keys_covered'],status=clear['status'],
        latest_completed_joint_window='v94_frames40_51_then_v100_metadata_only',
        remaining_source_intervals=[],palm_conflicts_reintroduced=False,
        scope=clear['scope'],independent_both_hand_audit='v108_DIRECT_CLEAN_INPUT_HASH_BINDING',
        collision_criterion='Existing interior-inscribed-ball radius >0.3 mm; not literal zero penetration',
        whole_body_and_both_hand_complete_collision_certificate=False,
        whole_body_self_collision_certified=False,
        source_motion_sha256=clear['source_motion_sha256'],source_clock_sha256=clear['source_clock_sha256'],
        current_wrist_adapter_sha256=clear['wrist_adapter_sha256'],current_finger_adapter_sha256=clear['finger_adapter_sha256'],
        interpretation='Explicit inferred adapter clears the declared hand-only geometry criterion; source orientation and actual object/task success remain unaccepted',
        clean_metadata_binding=dict(audit_phase=clean['audit_phase'],inferred_angles_modified=clean['inferred_angles_modified'],
            controller_parameters_modified=clean['controller_parameters_modified'],
            retroactive_runtime_guards_added=clean['retroactive_runtime_guards_added'],
            post_run_constraints=clean['post_run_constraints_recomputed'],
            source_orientation={side:{k:v for k,v in d.items() if k!='frames'} for side,d in clean['orientation_audit'].items()},
            source_orientation_status=clean['source_orientation_tracking'],
            native_joint_reference_similarity=clean['native_joint_reference_similarity']))
    if 'post_run_provenance_correction' in latest:
        latest['post_run_provenance_correction']['version']='HISTORICAL_v88_PARENT_NOT_CURRENT_v100'
    summary['samples'][2]['latest_status']='INFERRED_HAND_GEOMETRY_0_OF697_PHYSICAL_AND_SOURCE_ORIENTATION_NOT_ACCEPTED'
    summary.pop('next_running_experiment_snapshot',None)
summary['canonical_initial_contact_diagnostics']=[]
for name in ('below607_canonical_v106','below606_clear_geometry_v106','surface607_canonical_v110','surface606_clear_geometry_v110'):
    f=progress/(name+'.json')
    if not f.exists():continue
    d=json.loads(f.read_text(encoding='utf-8'));rows=d['samples']
    summary['canonical_initial_contact_diagnostics'].append(dict(experiment=name,id=d['number'],
        completed_candidates=len(rows),geometry_and_static_model_candidates=sum(r['status']=='INITIAL_CONTACT_GEOMETRY_AND_LIMITED_WRENCH_CANDIDATE' for r in rows),
        contact_LP_constructed=sum(r['contact_LP_constructed'] for r in rows),
        physical_success='NOT_VALIDATED',original_body_and_clock_modified=False,
        interpretation='Finite initial-placement search only; use explicit LP construction count, not a global wrench or task impossibility claim'))

path.write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(dict(status=summary['status'],summary=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
