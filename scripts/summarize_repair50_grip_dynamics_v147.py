"""Scalar-only public evidence; restricted arrays and measured traces stay private."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
import numpy as np

root=Path(__file__).resolve().parents[1]
private=root/'outputs/repair50_resume_20261020/private_checkpoint_v1'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
experiments=[
    (607,'canonical_zero_preload_average_material','surface607_measured_pair_v120'),
    (606,'canonical_zero_preload_pair_material','surface606_pairwise_measured_v124'),
    (607,'canonical_zero_preload_pair_material','surface607_pairwise_measured_v124'),
    (607,'g1_miniature_zero_preload','g1_mini607_measured_v128'),
    (607,'g1_miniature_existing_preload','g1_mini607_preloaded_measured_v132'),
    (607,'g1_miniature_model_gain','g1_mini607_model_gain_measured_v138')]
rows=[]
for number,variant,name in experiments:
    folder=private/name;reportfile=folder/'report.json'
    report=json.loads(reportfile.read_text());assert report['number']==number
    assert len(report['samples'])==2 and report['measured_pair_integrity']
    item=dict(id=number,variant=variant,evidence_link=f'https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-{number}',
        report_sha256=sha(reportfile),physical_pair_pass=report['physical_pair_pass'],full_task_accepted=False,
        original_source_arrays_or_timestamps_modified=False,source_orientation_tracking='NOT_ACCEPTED',trials=[])
    for trial in report['samples']:
        mode=trial['mode'];result=trial['result'];scoring=folder/mode/str(number)/'private_scoring_config.json'
        config=json.loads(scoring.read_text());tracefile=folder/mode/str(number)/'private_object_trace.npz'
        assert sha(tracefile)==result['measured_trace_sha256'] and result['source_file_unchanged']
        assert result['objects_runtime_pose_commands']==result['external_object_forces']==result['hand_object_constraints']==0
        with np.load(tracefile,allow_pickle=False) as z:
            t=z['time'];j=z['names'].tolist().index('basketball');pos=z['position'][:,j]
            qualified=(z['hand_force'][:,j]>=config['hand_contact_N']).any(axis=1)
            indices=np.flatnonzero(qualified)
            measured=dict(samples=len(t),end_time_s=float(t[-1]),
                last_qualified_hand_contact_s=float(t[indices[-1]]) if len(indices) else None,
                qualified_hand_contact_fraction=float(qualified.mean()),
                maximum_ball_displacement_from_first_poststep_m=float(np.linalg.norm(pos-pos[0],axis=1).max()),
                maximum_ball_z_m=float(pos[:,2].max()),
                first_sample_is_poststep_not_initial_t0=True)
        outcome=result['contact_replay_outcome'];drive=result['dynamic_finger_actuation']
        input_record=result['inferred_finger_adapter']
        item['trials'].append(dict(mode=mode,source_motion_replayed=result['source_motion_replayed'],
            reference_pose_tracking_status=result['status'],physical_task_success=outcome['success'],
            task_group=outcome['task_group'],checks=outcome['checks'],failed_checks=outcome['failed_checks'],
            scalar_task_metrics={k:v for k,v in outcome['metrics'].items() if isinstance(v,(int,float,bool,str))},
            measured=measured,measured_trace_sha256=result['measured_trace_sha256'],
            source_motion_sha256=result['source_motion_sha256'],source_clock_sha256=result['original_timestamp_sha256'],
            physical_profile=dict(stiffness=drive['stiffness'],damping=drive['damping'],gain_units=drive['gain_units'],
                torque_cap_Nm=drive['max_torque_Nm'],preload_present=bool(input_record.get('finger_drive_preload_rad')),
                radius_m=config['ball_radius_m'],all_are_authored_model_parameters_not_hardware_calibration=True),
            actual_initial_twist_is_zero=result['initial_object_dynamics']['basketball']['linear_velocity_m_s']==[0.,0.,0.]
                and result['initial_object_dynamics']['basketball']['angular_velocity_rad_s']==[0.,0.,0.],
            zero_object_runtime_pose_commands=True,zero_object_external_forces=True,zero_hand_object_constraints=True))
    rows.append(item)
audits=[]
for prefix in ('g1_mini607_preloaded_actual','g1_mini607_model_gain_actual'):
    version='v135' if 'preloaded' in prefix else 'v142'
    for mode in ('source','held'):
        file=private/f'{prefix}_{mode}_{version}'/'report.json';d=json.loads(file.read_text())
        audits.append(dict(id=d['number'],experiment=prefix,mode=mode,report_sha256=sha(file),
            measured_samples=d['measured_samples'],native_key_times_with_measurements=d['original_native_key_times_with_actual_samples'],
            native_keys=d['native_keys'],initial_t0_measured=d['initial_t0_measured'],
            overlap_samples=d['overlap_step_count'],pair_scope=d['pair_scope'],
            all_body_poses_independently_measured=False,minimum_ball_robot_signed_gap_m=d['minimum_actual_ball_robot_gap']['signed_gap_m'],
            ball_gaps_are_contact_diagnostics_not_task_thresholds=True))
output=dict(schema='repair50-sports-grip-components-v1',updated_utc=datetime.now(timezone.utc).isoformat(),
    status='ACTIVE_SOURCE_PRESERVING_REPAIR',end_to_end_accepted=0,
    scope='New 606/607 component evidence; 605 and full-body ARCTIC47 remain in the full50 goal',
    g1_miniature_variant_authorized=True,canonical_variant_preserved=True,miniature_prepared_ids=[607],
    miniature_parameters=dict(radius_m=.06,mass_kg=.6*(.06/.105)**3,
        mass_rule='Canonical bulk-density scaling; authored assumption, not source-camera measurement',
        inertia_rule='Solid sphere0.4*m*r^2; authored assumption'),
    source_body23_and_native_clocks_modified=False,inferred_wrist_and_finger_layers_are_separate=True,
    source_orientation_tracking='NOT_ACCEPTED',policy_tested=False,
    physical_pairs=len(rows),physical_pairs_passing=sum(r['physical_pair_pass'] for r in rows),
    experiments=rows,actual_hand_geometry_audits=audits,
    collision_criterion='Existing >0.3mm interior-inscribed-ball radius for the declared hand/body pair scope; not literal zero penetration',
    historical_metadata_corrections=dict(
        v132_physical_parameter_scope='The zero-preload phrase is stale. Actual input and both execution records have nonzero preload; raw report retained.',
        v118_missing_category_policy='Carry the most recent category TARGET while rate-limited angles approach it; not a fixed previous angle',
        source_left_references='Parent inferred left-finger references, not observed human finger joint angles',
        v135_dependency_scope='POST_RUN independent review checked actual applicable mode. Future v142 adds runtime mode guards and hull/depth hash binding; no retroactive guard claim'),
    storage=dict(local_private_full_archives_verified=True,
        v139_sha256='ae89542a3529f85e2dc4e00ecb7873a7c5c8efdda68713eef0786cabbbf03eae',
        v146_sha256='d610797472d1bbd259ba68ef43269e815968f38dae162f6fff2a50988911cf10',
        verified_server_duplicate_archive_copies_removed=8,verified_duplicate_bytes_freed=290414457,
        source_models_original_motion_and_environments_preserved=True,
        latest_server_archive_storage='RAM, volatile; full local persistent copy verified'),
    next_focus='Source-horizon grasp geometry and initial ball placement; retain original body references, native clock and matched controls')
path=root/'reports/repair50_resume_20261020/grip_dynamics_v147.json'
path.write_text(json.dumps(output,indent=2),encoding='utf-8')
print(json.dumps(dict(path=str(path),physical_pairs=len(rows),physical_pair_passes=output['physical_pairs_passing'],end_to_end_accepted=0)))
