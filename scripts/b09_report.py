"""Reconcile exact B09 IDs from independent artifacts; no inferred acceptance."""
import csv
import hashlib
import json
import re
from pathlib import Path
from b09_run_owned import BASE,ROOT,atomic,utc

IDS=list(range(1,49))+[617,618]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def build():
    intake=read(BASE/'intake.json');index={x['id']:x for x in intake['ids']};rows=[];manifest=[]
    for clip in IDS:
        original=index[clip];source=original['source'];folders=sorted(BASE.glob(f'{clip}_walk_attempt*')) if clip<49 else sorted(BASE.glob(f'{clip}_*_attempt*'))
        episodes=[]
        for folder in folders:
            if not folder.is_dir():continue
            e=dict(path=str(folder.relative_to(ROOT)),condition=folder.name,status='IN_PROGRESS',semantic_task='NOT_EVALUATED',physical_quality='NOT_EVALUATED',designed_persona='N/A',source_persona='NOT_VALIDATED')
            audit_path=folder/'final_evidence_audit.json'
            if audit_path.exists():
                audit=read(audit_path);e.update(evidence_audit=audit['status'],model_calls=audit['model_calls'],status='EXECUTED')
                if clip<49:
                    checker=read(folder/'job/evidence/walking_results.json')
                    e.update(checker_version=checker['version'],checker_sha256=checker['checker_sha256'])
                    physical=['finite_measured_states','dense_monotonic_measurements','unit_quaternions','free_base_physics','upright_stable','supported_body','stance_not_sliding','no_base_jumps','bounded_joint_velocity']
                    rejected=audit.get('attempt_outcome')=='FAILED_MODEL_PROVENANCE'
                    e.update(semantic_task=audit['semantic_task'],physical_quality='NOT_EVALUATED' if rejected else ('PASS' if all(audit['checks'][k] for k in physical) else 'FAIL'),metrics=audit['metrics'],raw_output_action_discrepancies=audit['raw_output_action_discrepancies'])
                    if rejected:e.update(attempt_outcome=audit['attempt_outcome'],action_audit=audit['action_audit'])
                    m=audit['metrics'];e['threshold_margins']=None if rejected else dict(duration_s=m['duration_s']-8.,forward_m=m['forward_m']-1.,
                        lateral_m=.6-m['lateral_m'],stable_fraction=m['stable_fraction']-.98,supported_fraction=m['supported_fraction']-.9,
                        root_step_m=.08-m['max_root_step_m'],joint_velocity_rad_s=30.-m['max_joint_velocity_rad_s'],
                        loaded_foot_median_speed_m_s=.20-max(m['loaded_foot_median_speed_m_s']))
                else:
                    original_report=read(folder/'physics/original_checker_report.json')
                    e.update(checker_version=original_report['schema_version'],checker_sha256=original_report['criteria_sha256'],
                        checker_results_path=str((folder/'physics/checker_results.json').relative_to(ROOT)),
                        persona_physics_results_path=str((folder/'physics/autonomy_persona_results.json').relative_to(ROOT)))
                    outcomes=audit['outcomes'];e.update(semantic_task='PASS' if outcomes['original_checker']==outcomes['object_state']=='PASS' else 'FAIL',
                        original_uploaded_checker=outcomes['original_checker'],release_object_state_checker=outcomes['object_state'],physical_quality=outcomes['physical_quality'],designed_persona=outcomes['persona'],recovery=outcomes['recovery'])
                    quality=read(folder/'physics/autonomy_persona_results.json')
                    persona=quality['persona'];physical=quality['physical_quality']
                    e['metrics']=dict(physical=physical.get('measurements',{}),
                        pause_before_first_movement_s=persona['pause_before_first_movement_s'],
                        deliberate_hold_before_first_movement_s=persona['deliberate_hold_before_first_movement_s'])
                    profile=read(folder/'physics/verification.json')['persona']['id']
                    e['threshold_margins']=dict(
                        transport_contact_fraction_above_strict_095={k:v['transport_hand_contact_fraction']-.95 for k,v in physical.get('measurements',{}).items()},
                        designed_persona_pause_s={k:(v-1.98 if profile=='A' else .5-v) for k,v in persona['pause_before_first_movement_s' if profile=='A' else 'deliberate_hold_before_first_movement_s'].items()})
                    e['checker_versions']=dict(task=original_report['schema_version'],physical=physical['version'],designed_persona=persona['version'])
                    e['raw_output_action_discrepancies']=0
                e['replay']=str((folder/'replay/replay.mp4').relative_to(ROOT));e['audit_sha256']=sha(audit_path)
            else:
                measured=folder/'job/evidence/walking_results.json' if clip<49 else folder/'physics/checker_results.json'
                if measured.exists():
                    m=read(measured);e['semantic_task']=m['outcome'] if clip<49 else ('PASS' if m['original_uploaded_checker']['outcome']==m['release_object_state_checker']['outcome']=='PASS' else 'FAIL')
                    e['status']='MEASURED_PENDING_AUDIT'
            calls=list((folder/'job/inference').glob('*/invocation.json'))
            if (folder/'startup_failure.json').exists():
                e['status']='FAILED_BEFORE_INFERENCE';e['startup_failure']=read(folder/'startup_failure.json')
            e['actual_invocations']=len(calls)
            e['visual_review']=read(folder/'visual_review.json') if (folder/'visual_review.json').exists() else {'status':'PENDING'}
            episodes.append(e)
            for rel in ['protocol.json','execution.json','startup_failure.json','causal_diagnosis.json','final_evidence_audit.json','visual_review.json','wrong_persona_control.json','replay/render_verification.json','replay/video_audit.json']:
                path=folder/rel
                if path.exists():manifest.append(dict(id=clip,path=str(path.relative_to(ROOT)),sha256=sha(path)))
        # Use the newest attempt of each condition even when it fails or is
        # incomplete. Preserve every earlier failure in episodes for review.
        latest={}
        for e in episodes:
            condition=re.sub(r'_attempt\d+$','',e['condition'])
            attempt=int(re.search(r'_attempt(\d+)$',e['condition']).group(1))
            if condition not in latest or attempt>latest[condition][0]:latest[condition]=(attempt,e)
        current=[value[1] for value in latest.values()]
        tasks=[e['semantic_task'] for e in current]
        semantic='FAIL' if 'FAIL' in tasks else ('PASS' if episodes and all(t=='PASS' for t in tasks) else 'NOT_EVALUATED')
        physics=[e['physical_quality'] for e in current]
        quality='FAIL' if 'FAIL' in physics else ('PASS' if episodes and all(t=='PASS' for t in physics) else 'NOT_EVALUATED')
        state='IN_PROGRESS'
        gaps=[]
        if clip<49:
            gaps=['Original Gait3D SMPL sequence frames and private authorized archive catalog were not found on Rocky or in local Git history. Source replay packaging, source hash verification and video fidelity remain blocked.',
                  'No independent source-persona checker or source capture timing; normalized cadence/stride not validated.']
            if current and all(e['status']=='EXECUTED' for e in current):state='FINISHED_WITH_FAILURES' if semantic=='FAIL' else 'BLOCKED_SOURCE_RESOURCES'
            if any(e.get('attempt_outcome')=='FAILED_MODEL_PROVENANCE' for e in current):
                gaps.append('Actual Astra response copied request_id incorrectly; broker rejected both proposed actions. No task motion executed. Raw output remains unmodified; the failed trial is not replaced by an automatic transport rerun.')
            fix='Added bounded Astra-to-H1 closed-loop controller, frozen executable walking checker with physical positive/standing/backward controls, saved rigid-body replay/readback and invocation/action audit.'
            if clip==41 and (BASE/'id41_protocol_repair.json').exists():
                fix+=' After the preserved UUID-copy failure, bind each new response schema request_id to its exact literal; fresh attempt, unchanged strict broker checks and raw model output.'
        else:
            gaps=['Source-persona independent checker unavailable; authored A/B is separate.',
                  'The index registers ntu_g1_skeleton_cohort59 body-only playback, but its bundle is absent on Rocky and in local Git objects. Authored measured contact replay is present; original source-body replay is not revalidated.']
            conditions={k:v[1] for k,v in latest.items()}
            matched=all(f'{clip}_{p}' in conditions and conditions[f'{clip}_{p}']['status']=='EXECUTED' for p in ['A','B'])
            if matched:state='FINISHED_WITH_FAILURES' if semantic=='FAIL' or quality=='FAIL' else 'READY_FOR_REVIEW'
            if quality=='FAIL':gaps.append('Interrupted-motion stress trial still loses the headphone during transport after successful grasp recovery; sustained contact and final-held physical checks fail.')
            fix='Reproduced interrupted-grasp failure; separated incidental contact from completed acquisition and remeasured object pose before descent. Fresh matched A/B and stress trials retain original/object-state checkers, measured persona/opposite-profile controls and saved-state replay binding. Residual stress transport loss remains a physical failure.'
        rows.append(dict(id=clip,state=state,source_identity=source,paired_recordings=original['paired_recordings'],before=original['before'],fix=fix,
            semantic_task=semantic,physical_quality=quality,designed_persona='N/A' if clip<49 else {e['condition']:e['designed_persona'] for e in episodes},
            source_persona='NOT_VALIDATED',scope='Authored H1 level-ground walking; not original Gait3D fidelity' if clip<49 else 'Authored headphone contact fixture; not source-persona fidelity',
            astra_medium_invocations=sum(e['actual_invocations'] for e in episodes),episodes=episodes,
            current_condition_attempts={k:v[1]['condition'] for k,v in latest.items()},
            unresolved_dependencies=gaps,formal_done=False))
    assert [r['id'] for r in rows]==IDS and len(set(r['id'] for r in rows))==50
    summary=dict(batch='B09',total=50,status='IN_PROGRESS' if any(r['state']=='IN_PROGRESS' for r in rows) else 'FINISHED_WITH_FAILURES',
        heartbeat_utc=utc(),counts={s:sum(r['semantic_task']==s for r in rows) for s in ['PASS','FAIL','NOT_EVALUATED']},
        physical_quality_counts={s:sum(r['physical_quality']==s for r in rows) for s in ['PASS','FAIL','NOT_EVALUATED']},
        source_persona_counts={'NOT_VALIDATED':sum(r['source_persona']=='NOT_VALIDATED' for r in rows)},
        astra_medium_invocations=sum(r['astra_medium_invocations'] for r in rows),formal_done=0,records=rows)
    for name in ['intake.json','original_criteria_intake.json','source_manifest_audit.json',
                 'resource_history_search.json','ntu_resource_history_search.json',
                 'runtime_controller_manifest.json','existing_runtime_smoke_reference.json',
                 'walking_checker_freeze.json','walking_controls.json','contact_controls.json',
                 'contact_fixture_identity_diff.json','contact_causal_repair.json',
                 'startup_thread_diagnosis.json','id41_protocol_repair.json','cpu_test_results.json',
                 'h1_thread_positive01/walking_results.json']:
        path=BASE/name
        if path.exists():manifest.append(dict(scope='B09_shared_evidence',path=str(path.relative_to(ROOT)),sha256=sha(path)))
    atomic(BASE/'summary.json',summary);atomic(BASE/'evidence_manifest.json',dict(ids=IDS,files=manifest))
    registry=[]
    for row in rows:
        for e in row['episodes']:
            if 'replay' not in e:continue
            folder=ROOT/e['path'];protocol=read(folder/'protocol.json')
            registry.append(dict(id=row['id'],source_key=row['source_identity']['key'],source_user=row['source_identity']['user_id'],
                replay_kind='saved_measured_physx_execution',scope=row['scope'],video=e['replay'],
                source_manifest_sha256=sha(ROOT/('manifests/gait3d.json' if row['id']<49 else 'motion_player/index.json')),
                original_source_motion_available=False,original_source_fidelity='NOT_VALIDATED',
                measured_trace=str((folder/('job/evidence/trace.json' if row['id']<49 else 'physics/trace.json')).relative_to(ROOT)),
                protocol=str((folder/'protocol.json').relative_to(ROOT)),protocol_sha256=sha(folder/'protocol.json'),
                dependencies=protocol.get('asset_hashes',{}),runtime=protocol['runtime'],audit_sha256=e['audit_sha256']))
    atomic(BASE/'replay_registry.json',dict(schema_version=1,scope='Local B09 measured replay registry; does not replace unavailable source animation',entries=registry))
    trace_groups={}
    for entry in registry:
        digest=sha(ROOT/entry['measured_trace'])
        trace_groups.setdefault(digest,[]).append(dict(id=entry['id'],trace=entry['measured_trace'],protocol=entry['protocol']))
    atomic(BASE/'measured_trace_equivalence.json',dict(
        episodes=len(registry),unique_measured_trace_hashes=len(trace_groups),groups=trace_groups,
        interpretation='Every episode has independent invocation/process/action evidence. Identical measured traces may result from deterministic physics and identical bounded commands; this is not evidence of source-persona conditioning or source-specific motion variation. No trajectories are copied as policy answers.'))
    with (BASE/'summary.csv').open('w') as f:
        keys=['id','state','source_identity','paired_recordings','before','fix','semantic_task','physical_quality','designed_persona','source_persona','astra_medium_invocations','scope','current_condition_attempts','unresolved_dependencies']
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        w.writerows({k:json.dumps(r[k],ensure_ascii=False) if isinstance(r[k],(dict,list)) else r[k] for k in keys} for r in rows)
    per_id=BASE/'per_id';per_id.mkdir(exist_ok=True)
    for r in rows:
        atomic(per_id/f"{r['id']}.json",r)
        detail=[f"# B09 ID {r['id']}",'',f"State: {r['state']}; semantic task: {r['semantic_task']}; physical quality: {r['physical_quality']}; source persona: {r['source_persona']}.",'',
            f"Source: `{json.dumps(r['source_identity'],ensure_ascii=False)}`",'',f"Scope: {r['scope']}",'',f"Before: `{json.dumps(r['before'],ensure_ascii=False)}`",'',f"Repair: {r['fix']}",'',
            f"Fresh Astra Medium invocations: {r['astra_medium_invocations']}. Formal DONE: false.",'',
            '## Preserved attempts','', '| Attempt | Task | Physics | Designed persona | Audit |', '|---|---|---|---|---|']
        for e in r['episodes']:
            rel='../'+Path(e['path']).name
            detail.append(f"| [{e['condition']}]({rel}/) | {e['semantic_task']} | {e['physical_quality']} | {e['designed_persona']} | [{e.get('evidence_audit',e['status'])}]({rel}/final_evidence_audit.json) |")
        detail+=['','## Unresolved dependencies','']+['- '+g for g in r['unresolved_dependencies']]
        detail+=['',f"Full metrics, margins, source mappings and current attempt selection: [{r['id']}.json]({r['id']}.json). Commands, model receipts, raw actions, hashes, runtime and seed are preserved in each attempt's protocol and job directory."]
        (per_id/f"{r['id']}.md").write_text('\n'.join(detail)+'\n')
    lines=['# B09 local review evidence','',f"Status: {summary['status']}; total 50; semantic {summary['counts']}; fresh Astra Medium invocations {summary['astra_medium_invocations']}.",'',
        'No default acceptance. Source-persona remains NOT_VALIDATED. Walking PASS is only the declared authored H1 fixture; original Gait3D source frames/replay remain blocked. Formal DONE requires reviewer confirmation.','',
        '| ID | Source identity | Semantic | Physics | State | Evidence |','|---|---|---|---|---|---|']
    for r in rows:
        paths=', '.join(f"[{e['condition']}]({Path(e['path']).relative_to(BASE.relative_to(ROOT))})" for e in r['episodes'])
        lines.append(f"| {r['id']} | {r['source_identity']['sample_id']} | {r['semantic_task']} | {r['physical_quality']} | {r['state']} | {paths} |")
    (BASE/'summary.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='records'}))
    return summary

if __name__=='__main__':build()
