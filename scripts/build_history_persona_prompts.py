#!/usr/bin/env python3
"""CPU-only, future-only descriptive history handoffs; never runs or changes a scorer.

The private manifest links existing criteria and scores separately. Public handoffs
contain released identity, independent history and descriptive source measurements,
never private tolerances, robot calibration, query motion, or target instructions.
"""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
DATASETS = ('gait3d', 'autsl', 'wlasl', 'ntu120')
OFFLINE = ROOT / 'reports/v2d_offline_persona_20261114'
COVERAGE = ROOT / 'reports/v2d_persona_review_20261112/criteria_coverage.csv'
SUMMARIES = {'gait3d': OFFLINE/'gait/run04/summary.json',
             'ntu120': OFFLINE/'ntu/run04/summary.json',
             'sign': OFFLINE/'sign/run03/summary.json',
             'sign_development': OFFLINE/'sign/run03/versioned_native_adapter/summary.json'}
RUNTIME = ('scripts/v2d_profile_handoff.py', 'persona_bridge/v2d_gait_run.py',
           'scripts/components_gait.py', 'scripts/gait3d_source_persona.py',
           'scripts/v2d_g1_gesture_run.py', 'scripts/components_sign_humanoid.py',
           'persona_bridge/v2d_sign_run.py', 'persona_bridge/memory.py', 'persona_bridge/profiles.py')
PRIVATE_KEYS = {'minimum','maximum','neutral_value','radius','within_user_sd',
                'target','measured_features','persona_success','task_success',
                'wrong_user_histories','criteria_path','criteria_sha256'}
FEATURE_DESCRIPTIONS = {
    'lateral_range': 'wrist lateral excursion in a shoulder-normalized body frame',
    'vertical_range': 'wrist vertical excursion in a shoulder-normalized body frame',
    'frontal_path': 'wrist path length projected into the body frontal plane',
    'step_p90': '90th percentile ankle forward separation divided by leg length',
    'knee_p10': '10th percentile knee flexion across both legs',
    'elbow_med': 'median elbow flexion across both arms',
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def record_hash(value):
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             allow_nan=False, separators=(',', ':')).encode())


class Inputs:
    def __init__(self):
        self.hashes = {}

    def read(self, path, expected=None):
        path = Path(path).resolve()
        raw = path.read_bytes()
        got = digest(raw)
        if expected is not None and got != expected:
            raise ValueError(f'Input hash mismatch: {path}')
        if str(path) in self.hashes and self.hashes[str(path)] != got:
            raise ValueError(f'Input changed during build: {path}')
        self.hashes[str(path)] = got
        return raw

    def json(self, path, expected=None):
        return json.loads(self.read(path, expected))

    def artifact(self, path):
        path = Path(path).resolve()
        self.read(path)
        return {'path': str(path), 'sha256': self.hashes[str(path)]}

    def verify(self):
        for path, expected in self.hashes.items():
            if digest(Path(path).read_bytes()) != expected:
                raise ValueError(f'Input changed after build: {path}')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def binding(entry, source):
    return dict(source_dataset=entry['dataset'], user_id=str(source['user_id']),
                source_subject_id=str(source.get('source_subject_id', source['user_id'])),
                query_id=str(source['sample_id']), source_record_sha256=record_hash(source))


def verify_support(source, support, *, gait=False):
    if str(source['sample_id']) == str(support['sample_id']):
        raise ValueError('Query recording is not independent history')
    if str(source['user_id']) != str(support['user_id']):
        raise ValueError('Foreign user in history')
    if not gait and source['action'] == support['action']:
        raise ValueError('Same-query action is excluded from non-gait history')
    if support.get('source_file') == source.get('source_file'):
        raise ValueError('History reuses the query motion file')
    a=source.get('metadata',{}).get('source_context',{})
    b=support.get('metadata',{}).get('source_context',{})
    for key in ('recording_groups','trajectory_hashes'):
        if set(a.get(key,[])).intersection(b.get(key,[])):
            raise ValueError('Query/history '+key+' overlap')
    for key in ('sha256','video_sha256','skeleton_sha256'):
        av=source.get('provenance',{}).get(key)
        bv=support.get('provenance',{}).get(key)
        if av and av==bv: raise ValueError('Query/history media bytes overlap')
    if source.get('source_video_id') and source.get('source_video_id')==support.get('source_video_id'):
        raise ValueError('Query/history share a source recording')


def public_support(source, support, manifest_artifact, *, gait=False):
    verify_support(source, support, gait=gait)
    prov = support.get('provenance', {})
    source_record = prov.get('source_record', {})
    if not isinstance(source_record, dict): source_record = {}
    return dict(support_id=str(support['sample_id']), semantic_action=support['action'],
                user_id=str(support['user_id']), source_record_sha256=record_hash(support),
                modalities=support.get('available_modalities', []),
                source_file=support.get('source_file'),
                source_video_id=support.get('source_video_id'),
                released_split=support.get('split', source_record.get('split')),
                provenance=manifest_artifact,
                independence_evidence=dict(recording_group_overlap=False,trajectory_hash_overlap=False,
                    available_media_hash_overlap=False,distinct_released_source_record=True,
                    recording_groups_checked=bool(support.get('metadata',{}).get('source_context',{}).get('recording_groups')),
                    trajectory_hashes_checked=bool(support.get('metadata',{}).get('source_context',{}).get('trajectory_hashes'))),
                independence='OTHER_RECORDING_SAME_ACTION' if gait else 'OTHER_ACTION_OTHER_RECORDING',
                chronological_precedence_established=False)


def constraint_pass(row):
    """Independent persona constraint result; never substitute joint/task verdict."""
    if not row or row.get('status') != 'SCORED':
        return None
    score = row.get('original_score', row.get('score', {}))
    if isinstance(score.get('constraint_pass'), bool):
        return score['constraint_pass']
    checks = score.get('checks', [])
    if not checks or any(c.get('status') not in ('PASS', 'FAIL') for c in checks):
        return None
    return all(c['status'] == 'PASS' for c in checks)


def snapshot_bool(value):
    return {'true':True,'false':False,'pass':True,'fail':False}.get(str(value).lower())


def direct_target_fragments(value):
    """Flag directives, not mere descriptive feature names or measurements."""
    hits = []
    pattern = re.compile(r'\b(?:match|reproduce|apply|aim|target)\b.{0,130}\b(?:target|step_p90|knee_p10|elbow_med|proportions|ratios|range)\b', re.I)
    def walk(v, pointer=''):
        if isinstance(v, dict):
            for k, child in v.items(): walk(child, pointer+'/'+str(k))
        elif isinstance(v, list):
            for n, child in enumerate(v): walk(child, pointer+'/'+str(n))
        elif isinstance(v, str) and pattern.search(v):
            hits.append({'json_pointer': pointer, 'text': v})
    walk(value)
    return hits


def assert_public(value):
    if isinstance(value, dict):
        leaked = PRIVATE_KEYS.intersection(value)
        if leaked: raise ValueError('Private fields in public input: '+','.join(sorted(leaked)))
        for v in value.values(): assert_public(v)
    elif isinstance(value, list):
        for v in value: assert_public(v)


def observations(inputs, entry, source, records, original, criterion, future):
    """Build a strict allowlist, checking every numeric summary against source evidence."""
    if not future: return []
    ds = entry['dataset']
    if ds == 'gait3d':
        p = future['profile']
        history = records[str(p['history_sample_id'])]
        verify_support(source, history, gait=True)
        if str(p['user_id']) != str(source['user_id']) or p.get('query_motion_used') is not False:
            raise ValueError('Gait history binding or query exclusion failed')
        return [dict(feature=f, description=FEATURE_DESCRIPTIONS[f],
                     observed_value=float(p['target'][f]),
                     units='leg-length ratio' if f=='step_p90' else 'degrees',
                     independent_recordings=1, support_ids=[str(history['sample_id'])],
                     frame='released SMPL joint geometry; no absolute source clock',
                     interpretation='Descriptive measurement of one other recording; not an instruction or a uniquely identifying trait')
                for f in p['features']]
    answer=[]
    constraints={c['feature']:c for c in criterion.get('constraints', [])}
    for s in future.get('measured_support_summary', []):
        f=s['feature']; c=constraints[f]; evidence=c['evidence']
        ids=[str(e['sample_id']) for e in evidence]
        if len(ids)!=len(set(ids)) or set(ids)!=set(s['support_ids']):
            raise ValueError('Source summary support differs from frozen source evidence')
        for e in evidence:
            record=records[str(e['sample_id'])]; verify_support(source, record)
            if record['action']!=e['action']: raise ValueError('Historical action mismatch')
            for k in ('value','baseline','ratio'):
                if not math.isfinite(float(e[k])): raise ValueError('Nonfinite source measurement')
            if e['baseline']<=0 or not math.isclose(e['value']/e['baseline'], e['ratio'], rel_tol=1e-10):
                raise ValueError('Source normalization mismatch')
        key=next(k for k in s if k.startswith('ratio_to_other_'))
        median=statistics.median(e['ratio'] for e in evidence)
        if len(ids)!=s['independent_recordings'] or not math.isclose(median,s[key],rel_tol=1e-12):
            raise ValueError('Historical summary does not reproduce frozen human evidence')
        answer.append(dict(feature=f, description=FEATURE_DESCRIPTIONS.get(f,f),
                           observed_median_ratio=median, units='dimensionless ratio',
                           source_wrist=s['source_wrist'], independent_recordings=len(ids), support_ids=ids,
                           frame=s.get('frame',s.get('source_measurement_frame')),
                           comparison=s['comparison'],
                           interpretation='Historical observation across other actions, not a task-specific movement target'))
    return answer


def prompt_text(entry, supports, measures, facts):
    task=f"Task: {entry['action']}."
    lines=[task, 'Task wording is a template from the released action label, not a verbatim dataset instruction.',
           f"Released participant identity: {entry['dataset']} / {entry['user_id']}."]
    lines.append('Released explicit user facts: '+json.dumps(facts,ensure_ascii=False) if facts else
                 'The released record contains no explicit preferences or demographic facts.')
    lines.append(f'Independent history available: {len(supports)} other recordings from this participant. Their chronological order relative to this query is not established.')
    for s in supports[:3]:
        lines.append(f"History example: {s['support_id']} — {s['semantic_action']} ({', '.join(s['modalities'])}).")
    for m in measures:
        if 'observed_value' in m:
            lines.append(f"In history recording {m['support_ids'][0]}, {m['description']} was {m['observed_value']:.8g} {m['units']}.")
        else:
            lines.append(f"Across {m['independent_recordings']} other-action recordings, the median historical ratio for {m['source_wrist']} {m['description']} was {m['observed_median_ratio']:.8g}. Each observation is normalized to other participants on its own action ({m['units']}).")
    if not measures: lines.append('No admissible quantitative behavioral summary has been established for this source in this export.')
    lines.append('These are descriptive observations, not a requested movement value or a claim of unique identity. Different actions and embodiments can require different motion.')
    return '\n\n'.join(lines)+'\n'


def historical_audit(inputs, entry, row, future):
    result={'historical_requests_modified':False,'future_input_applied_to_past_run':False,
            'saved_context':None,'direct_target_directives':[], 'future_runtime_status':None}
    ds=entry['dataset']; source_run=(row or {}).get('source_run')
    if isinstance(source_run,dict): source_run=source_run['path']
    path=None
    if ds=='gait3d':
        result['future_runtime_status']='OPT_IN_NATIVE_ACTOR_PROJECTION_ADAPTER_REQUIRED'
        result['runtime_reason']='v2d_gait_run.freeze_actor ignores unified prose and rebuilds components_gait.actor_profile; current actor instruction explicitly matches feature targets.'
        if source_run: path=Path(source_run).parent/'gait/actor_projection.json'
    elif ds=='ntu120':
        result['future_runtime_status']='HANDOFF_FORMAT_VALID_ONLY_FUTURE_ROUTE_FREEZE_REQUIRED'
        result['runtime_reason']='Gesture preparation rebuilds original public_context through persona.build; a new handoff is not proof that its text reached an old request.'
        p=(row or {}).get('actor_conditioning',{}).get('inspected_saved_actor_context')
        if p: path=Path(p)
        result['retained_conditioning_audit']=(row or {}).get('actor_conditioning')
    else:
        result['future_runtime_status']='HANDOFF_FORMAT_VALID_ONLY_FUTURE_ROUTE_FREEZE_REQUIRED'
        result['runtime_reason']='Native SIGN accepts profile_memory_context/personalized_instruction after explicit handoff freezing. This exporter does not prepare or invoke that runner.'
        if source_run: path=Path(source_run).parent/'sign/job/profile_policy_input.json'
    if path and path.exists():
        obj=inputs.json(path); result['saved_context']=inputs.artifact(path)
        result['direct_target_directives']=direct_target_fragments(obj)
    result['prior_future_export_directives']=direct_target_fragments(future or {})
    return result


def build(snapshot, out, ids=None):
    out=Path(out).resolve()
    if out.exists(): raise FileExistsError('Fresh output directory required: '+str(out))
    inputs=Inputs()
    snapshots={int(r['clip_id']):r for r in csv.DictReader(io.StringIO(inputs.read(snapshot).decode()))}
    coverage={int(r['clip_id']):r for r in csv.DictReader(io.StringIO(inputs.read(COVERAGE).decode()))}
    entries=[e for e in inputs.json(ROOT/'motion_player/index.json')['samples'] if e['dataset'] in DATASETS]
    if ids is not None:
        if set(ids)-{e['number'] for e in entries}: raise ValueError('IDs outside the 400 history sources')
        entries=[e for e in entries if e['number'] in set(ids)]
    manifests={ds:inputs.json(ROOT/'manifests'/f'{ds}.json')['samples'] for ds in DATASETS}
    records={ds:{str(s['sample_id']):s for s in rows} for ds,rows in manifests.items()}
    summaries={name:{int(r['clip_id']):r for r in inputs.json(path)['rows']} for name,path in SUMMARIES.items()}
    runtime=[inputs.artifact(ROOT/p) for p in RUNTIME]
    inputs.read(__file__)
    out.mkdir(parents=True)
    rows=[]
    for entry in entries:
        n=entry['number']; ds=entry['dataset']; source=records[ds][str(entry['sample_id'])]; cvr=coverage[n]
        if source['action']!=entry['action'] or str(source['user_id'])!=str(entry['user_id']):
            raise ValueError('Index and released record disagree')
        if record_hash(source)!=cvr['source_record_sha256']: raise ValueError('Coverage source hash mismatch')
        original=summaries['sign' if ds in ('autsl','wlasl') else ds].get(n)
        dev=summaries['sign_development'].get(n)
        existing=cvr['criteria_available']=='True'
        if existing != bool(original): raise ValueError('Original 143 cohort disagreement')
        refs=[]; criterion={}
        for raw_path in cvr['criteria_path'].split(';'):
            if raw_path and (ROOT/raw_path).exists():
                obj=inputs.json(ROOT/raw_path); refs.append(inputs.artifact(ROOT/raw_path))
                if not criterion: criterion=obj
        if original:
            inputs.read(original['criteria_path'],original['criteria_sha256'])
            if original['criteria_path']!=refs[0]['path']: raise ValueError('Criterion path disagreement')
        expected_binding=dict(binding(entry,source),source_subject_id=source.get('source_subject_id',source['user_id']))
        if criterion.get('binding'):
            if any(expected_binding.get(k)!=v for k,v in criterion['binding'].items()):
                raise ValueError('Frozen criterion source binding mismatch')
            if existing and criterion['binding']!=expected_binding:
                raise ValueError('Admissible criterion requires complete source binding')
        future={}; future_ref=None
        if original:
            future_ref=original['future_persona_input']; future=inputs.json(future_ref['path'],future_ref['sha256'])
        hist=manifests[ds]
        wanted=None
        if future:
            if ds=='gait3d': wanted=[str(future['profile']['history_sample_id'])]
            else: wanted=[str(s['support_id']) for s in future.get('support_inventory',future.get('support',[]))]
        if wanted is None:
            wanted=sorted(str(s['sample_id']) for s in hist if str(s['user_id'])==str(source['user_id']) and str(s['sample_id'])!=str(source['sample_id']) and (ds=='gait3d' or s['action']!=source['action']))
        if len(wanted)!=len(set(wanted)): raise ValueError('Duplicate history support')
        manifest_ref=inputs.artifact(ROOT/'manifests'/f'{ds}.json')
        supports=[public_support(source,records[ds][sid],manifest_ref,gait=ds=='gait3d') for sid in wanted]
        for old in future.get('support_inventory',future.get('support',[])):
            if record_hash(records[ds][str(old['support_id'])])!=old['source_record_sha256']:
                raise ValueError('Future inventory source hash mismatch')
        measures=observations(inputs,entry,source,records[ds],original,criterion,future)
        if any(set(m['support_ids'])-set(wanted) for m in measures): raise ValueError('Measurements outside public support inventory')
        facts=source.get('explicit_persona',{})
        text=prompt_text(entry,supports,measures,facts)
        full_user=ds+':'+str(source['user_id'])
        folder=out/f'clip{n}'
        history_observations=dict(schema='future_descriptive_history.v1',source_binding=binding(entry,source),
                                  observations=measures,source_measurement_export_sha256=future_ref['sha256'] if future_ref else None,
                                  future_only=True,not_an_instruction_target=True)
        assert_public(history_observations)
        write_json(folder/'history_observations.json',history_observations)
        observation_hash=digest((folder/'history_observations.json').read_bytes())
        memories=[dict(user_id=full_user,evidence_id='history-'+s['support_id'],
                       event=f"Released other recording {s['support_id']}: {s['semantic_action']}",
                       source_kind='verified_user_record',source_ref='sha256:'+s['source_record_sha256'],
                       task_scope='dataset:'+ds,event_time=None) for s in supports]
        memories.extend(dict(user_id=full_user,evidence_id='observed-history-'+m['feature'],
                             event='Descriptive independent human history observation: '+json.dumps(m,ensure_ascii=False),
                             source_kind='verified_user_record',source_ref='sha256:'+observation_hash,
                             task_scope='dataset:'+ds,event_time=None) for m in measures)
        from persona_bridge.memory import validate_user_evidence
        from persona_bridge.profiles import normalize_profile
        # All 400 released profiles currently have no explicit facts. Refuse a future
        # nonempty schema until its individual participant-level evidence is mapped.
        if facts: raise ValueError('New explicit facts require participant-level leaf provenance mapping')
        evidence=validate_user_evidence(dict(schema_version='1.0',user_id=full_user,synthetic=False,
                                            history_mode='support_set',profile=[],memories=memories))
        profile=normalize_profile(dict(persona_id=full_user,attributes=[],
                                       metadata=dict(source_dataset=ds,verbatim_user_id=str(source['user_id']))))
        policy=dict(schema_version='persona_bridge.v2d_handoff.v1', status='CONTEXT_READY',
                    binding=binding(entry,source), raw_instruction=f"Task: {entry['action']}.",
                    instruction_origin='FUTURE_TEMPLATE_FROM_RELEASED_ACTION_LABEL_NOT_DATASET_VERBATIM',
                    semantic_action=entry['action'], condition=source.get('condition',{}),
                    profile=profile,user_evidence=evidence,
                    support=supports,history_protocol=dict(mode='independent_support_set',query_motion_used=False,
                                      past_to_future_claim=False,heldout_actions=[] if ds=='gait3d' else [source['action']]),
                    persona_constraints_status='NOT_EVALUATED',
                    unknowns=['No released explicit preference/demographic facts' if not facts else 'Facts do not imply stable motion style',
                              'Consistency with these histories does not establish unique identity',
                              'No chronological past-to-future claim; recording independence is distinct from temporal precedence'],
                    dataset_contract=dict(identity_scope='Released participant ID, not inferred personal identity',
                                          measurement_scope='Descriptive independent human history only; no query motion or robot calibration'),
                    personalized_instruction=text,withheld_condition_fields=[])
        assert_public(policy)
        if direct_target_fragments(policy): raise ValueError('Numeric-target directive escaped into future handoff')
        write_json(folder/'policy_input.json',policy)
        (folder/'persona_prompt.txt').write_text(text)
        from v2d_profile_handoff import load_public_handoff
        load_public_handoff(folder/'policy_input.json',n,ROOT)
        audit=historical_audit(inputs,entry,original,future)
        write_json(folder/'historical_prompt_audit.json',audit)
        missing=[]
        if not existing:
            missing.append('NO_ADMISSIBLE_EXISTING_PERSONA_CRITERION')
            if not measures: missing.append('NO_REVIEWED_QUANTITATIVE_HISTORY_MAPPING_FOR_THIS_QUERY')
        if not supports: missing.append('NO_INDEPENDENT_SAME_USER_SUPPORT')
        if ds=='gait3d':
            limits=['One other recording per participant; moderate or weak repeatability, no source clock',
                    'Fixed-pelvis robot stepping differs from free human walking',
                    'Original B10 development AUC 0.741; wrong-user acceptance 0.485, so passing is not identity proof']
            if not existing:
                missing.extend(['ORIGINAL_SOURCE_PROFILE_LOOKUP_HAS_ONLY_B10_49_TO_98',
                                'FREE_WALK_ACTION_WINDOW_AND_DYNAMIC_ROBOT_MAPPING_NOT_VALIDATED_FOR_B10_SCORER',
                                'THESE_50_USERS_WERE_USED_TO_CHOOSE_THE_RULE_NOT_HELD_OUT'])
                limits.append('Pelvis-frame translation removal is mathematically reusable for free walking; the original last_walk selector requires policy:walk and B10 profile lookup. A separately versioned window/body mapping is needed; low identity discrimination alone does not exclude a scoped consistency proxy.')
        else:
            limits=['Human shoulder/body-frame normalization is not a robot transfer guarantee',
                    'Other-action ratio consistency is not a preference or uniquely identifying trait',
                    'Hand pose/linguistic semantics are not established by wrist amplitude']
        if n==318: missing.append('RETAIN_PRIOR_REPORTED_SOURCE_SEMANTIC_METADATA_CONFLICT_NO_NEW_ADMISSION')
        retained_reason=criterion.get('reason')
        skipped=criterion.get('skipped',[])
        private=dict(clip_id=n,source_binding=binding(entry,source),original_criteria=refs,
                     original_inventory_status=cvr['criteria_status'],original_criterion_available=existing,
                     original_score_record=dict(summary=inputs.artifact(SUMMARIES['sign' if ds in ('autsl','wlasl') else ds]),clip_id=n) if original else None,
                     original_status=original.get('status') if original else None,
                     original_compatibility=original.get('compatibility',original.get('failure_reason')) if original else None,
                     original_persona_constraints_pass=constraint_pass(original),
                     development_adapter=None, retained_missing_reason=retained_reason,retained_skipped=skipped,
                     no_criteria_or_scores_changed=True,source_measurement_export=future_ref,
                     public_predicate_relation='History feature descriptions correspond to retained private feature definitions; no private tolerances enter the public handoff',
                     normalization_and_identity_limits=limits)
        if dev:
            if dev.get('criteria_path'):
                inputs.read(dev['criteria_path'],dev['criteria_sha256'])
            private['development_adapter']=dict(summary=inputs.artifact(SUMMARIES['sign_development']),
                    criteria_path=dev.get('criteria_path'),criteria_sha256=dev.get('criteria_sha256'),
                    status=dev['status'],persona_constraints_pass=constraint_pass(dev),
                    scope='Retrospective DEVELOPMENT_ADAPTER; not original frozen criterion completion or held-out personalization')
        write_json(folder/'criteria_manifest.private.json',private)
        snap=snapshots[n]
        task = snapshot_bool(snap['task'])
        row=dict(clip_id=n,dataset=ds,source_sample_id=str(source['sample_id']),user_id=str(source['user_id']),
                 prompt_path=str(folder/'persona_prompt.txt'),public_input_path=str(folder/'policy_input.json'),
                 descriptive_history_path=str(folder/'history_observations.json'),
                 prompt_status='FUTURE_ONLY_HANDOFF_SCHEMA_VALID',criterion_path=refs[0]['path'] if refs else None,
                 criterion_manifest_path=str(folder/'criteria_manifest.private.json'),criterion_status=cvr['criteria_status'],
                 original_criterion_available=existing,persona_constraints_pass=constraint_pass(original),
                 original_score_status=original.get('status') if original else 'NO_ADMISSIBLE_CRITERION',
                 development_persona_constraints_pass=constraint_pass(dev),development_score_status=dev.get('status') if dev else None,
                 task_success_original=task,original_task_snapshot_report=snap.get('report'),
                 original_task_snapshot_run_sha256=snap.get('run_sha256'),
                 rationale=retained_reason or ('Retained original criterion and independent descriptive history' if existing else 'Released histories alone do not establish a reliable behavioral predicate'),
                 missing_components=missing,retained_feature_gaps=skipped,
                 released_explicit_fact_count=len(facts),support_count=len(supports),
                 other_action_count=len({s['semantic_action'] for s in supports}),measured_feature_count=len(measures),
                 history_split_counts=dict(collections.Counter(str(s['released_split']) for s in supports)),
                 normalization_and_identity_limits=limits,
                 historical_direct_target_instruction=bool(audit['direct_target_directives']),
                 historical_prompt_audit_path=str(folder/'historical_prompt_audit.json'),
                 future_runtime_status=audit['future_runtime_status'],
                 expansion_admission='EXISTING_CRITERION_RETAINED' if existing else 'NOT_ADMITTED_SUPPORT_ONLY',
                 evidencepaths=[manifest_ref,inputs.artifact(COVERAGE),inputs.artifact(snapshot)]+refs+([future_ref] if future_ref else []),
                 past_requests_modified=False,new_model_calls=0,new_simulations=0)
        rows.append(row)
    inputs.verify()
    summary=dict(schema='history_persona_prompt_completion.v1',rows=rows,
                 counts=dict(total=len(rows),original_criteria=sum(r['original_criterion_available'] for r in rows),
                             context_only=sum(not r['original_criterion_available'] for r in rows),
                             quantitative_history=sum(r['measured_feature_count']>0 for r in rows),
                             saved_direct_target_instruction=sum(r['historical_direct_target_instruction'] for r in rows)),
                 runtime_source_audit=runtime,scope='Future-only descriptive exports; no past conditioning or new behavioral criteria inferred',
                 api_calls=0,simulations=0,new_trials=0,old_scores_modified=False,
                 input_hashes_before_and_after_verified=True,input_hashes=inputs.hashes)
    write_json(out/'summary.json',summary)
    write_json(out/'history400_expansion_audit.json',dict(rows=[{k:r[k] for k in ('clip_id','dataset','original_criterion_available','support_count','other_action_count','history_split_counts','rationale','missing_components','retained_feature_gaps','expansion_admission')} for r in rows],new_criteria_admitted=0))
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ids',type=int,nargs='+')
    args=p.parse_args(argv)
    summary=build(args.snapshot,args.out,args.ids)
    print(json.dumps(summary['counts'],sort_keys=True))


if __name__=='__main__': main()
