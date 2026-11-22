"""Close exact ten saved AS episodes and export execution/calibration bindings.

Read-only inputs, fresh small outputs. No actor, feature recomputation or
parameter optimization. Original v1/v2/v2.1 and all traces remain immutable.
"""
import argparse
import copy
import json
from pathlib import Path

import calibrate_v2d_persona_release as c

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'reports/v2d_persona20_20261114/actionsense'
IDS=c.IDS['actionsense']


def artifact(path):
    path=Path(path).resolve()
    return {'path':str(path),'sha256':c.file_sha(path),
            'repository_relative':str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else None}


def selection(cases, selected):
    if [r['clip_id'] for r in cases[:10]] != IDS or selected != IDS:
        raise ValueError('Original first-ten selection changed')
    if len({r['clip_id'] for r in cases}) != len(cases):
        raise ValueError('Duplicate source selection')


def close(out):
    out=Path(out).resolve()
    if out.exists(): raise ValueError('Fresh scope closure output required')
    inputs=c.Inputs(ROOT)
    source_selection=inputs.json(artifact(BASE/'frozen02/selection.json'))
    limit=inputs.json(artifact(BASE.parent/'limit10_switch01/actionsense_plan.json'))
    selection(source_selection['cases'],limit['selected'])
    for case in source_selection['cases'][10:]:
        plan=json.loads(Path(case['plan']).read_text())
        if Path(plan['actual_run']).parent.exists():
            raise ValueError('An excluded actor directory exists; inspect before claiming stopped')
    draft_path=BASE/'execution_bindings10_prepared.json'
    draft=inputs.json(artifact(draft_path))
    if draft['selected_ids'] != IDS or [r['clip_id'] for r in draft['rows']] != IDS:
        raise ValueError('Execution bindings selection differs')
    rows=[]; calibration=[]; archives=[]; seen=set(); stored={}
    for binding in draft['rows']:
        n=binding['clip_id']
        for ref in c.refs(binding): inputs.verify(ref)
        plan=inputs.json(binding['plan'])
        score_path=BASE/f'pacing_v21/clip{n}_recompute01/result.json'
        if not score_path.exists(): raise ValueError('Persona score pending: '+str(n))
        source_score=artifact(score_path); score=inputs.json(source_score)
        source_run=artifact(Path(plan['actual_run'])/'run.json')
        source_criterion=binding['private_external_persona_criterion']
        row=dict(clip_id=n,source_run=source_run,source_score=source_score,source_criterion=source_criterion)
        extracted=c.extract_row('actionsense',row,inputs)
        if extracted['status']!='SCORED' or type(extracted['persona_constraints_pass_original']) is not bool:
            raise ValueError('Need ten measurable persona scores; unknown is not FAIL')
        if source_run['path'] in seen: raise ValueError('Repeated episode')
        seen.add(source_run['path'])
        if score['user_id'] != binding['user_id']: raise ValueError('Binding user differs')
        retention_path=ROOT/f'results/v2d_persona20/actionsense/clip{n}_attempt01/retention_manifest.json'
        retention=inputs.json(artifact(retention_path))
        if retention['clip_id']!=n or retention['status']!='RETAINED': raise ValueError('Retention source/status differs')
        if any(retention[k]!=score[k] for k in ('task_success','physical_quality','model_calls')):
            raise ValueError('Original native outcomes differ from retention')
        records={r['path']:r for r in retention['files']}
        if len(records)!=len(retention['files']): raise ValueError('Duplicate retention member')
        evidence={r['path']:r['sha256'] for r in score['evidence']}
        for key,name in [('trace_path','trace.json'),('events_path','execution_events.json')]:
            raw=str(Path(plan['actual_run'])/'job/evidence'/name)
            if records[retention[key]]['decoded_sha256']!=evidence.get(raw):
                raise ValueError('Retained raw bytes differ from exact v2.1 input')
        for rec in retention['files']:
            path=(retention_path.parent/rec['path']).resolve()
            if not path.is_relative_to(retention_path.parent.resolve()): raise ValueError('Retention path escapes')
            if path.stat().st_size!=rec['bytes']: raise ValueError('Retained size differs')
            inputs.verify({'path':str(path),'sha256':rec['sha256']}); stored[str(path)]=rec['bytes']
        binding.update(source_run=source_run,source_score=source_score,score_status='SCORED',
            future_score_adapter={'module':'scripts/persona_pilot_future_score.py','call':'score(binding, new_batch_json, fresh_out)',
                'code':artifact(ROOT/'scripts/persona_pilot_future_score.py')},
            original_case_file_required_for_score_provenance=True,
            new_batch_config_may_copy_same_case=True)
        calibration.append(row)
        rows.append(dict(clip_id=n,dataset='actionsense',user_id=binding['user_id'],
            criterion_status='FROZEN_EXPLORATORY_UNCALIBRATED_CROSS_MODAL_PROXY',
            execution_status='COMPLETED',task_success=score['task_success'],
            persona_constraints_pass=score['persona_constraints_pass'],
            joint_task_persona_success=score['joint_task_persona_success'],physical_quality=score['physical_quality'],
            valid_executions=1,model_calls=score['model_calls'],result_path=str(score_path),
            source_run=source_run['path'],source_run_sha256=source_run['sha256'],
            reason='Original source bounds and v2.1 optional-pause mapping; no outcome filtering'))
        archives.append(dict(clip_id=n,manifest=artifact(retention_path),stored_files=len(records),stored_bytes=retention['stored_bytes']))
    inputs.verify(artifact(__file__));inputs.verify(artifact(c.__file__))
    inputs.closure()
    summary=dict(schema='actionsense.persona20.scope10.v1',status='COMPLETE_USER_LIMIT_REACHED',
        selected_ids=IDS,rows=rows,selected_count=10,valid_count=10,persona_scored=10,
        task_pass=sum(r['task_success'] is True for r in rows),persona_pass=sum(r['persona_constraints_pass'] is True for r in rows),
        physical_pass=sum(r['physical_quality'] is True for r in rows),model_calls=sum(r['model_calls'] for r in rows),
        selection_rule='Original first ten; no filtering on Task/Physical/Persona outcomes',
        not_run_user_cap=[r['clip_id'] for r in source_selection['cases'][10:]],
        original_twenty_selection_unchanged=True,new_model_calls=0,new_simulations=0)
    draft.update(status='EXACT10_VALID_MEASURABLE_COMPLETED',parent_prepared_bindings=artifact(draft_path))
    out.mkdir(parents=True)
    def write(name,value):
        with (out/name).open('x') as f: json.dump(value,f,indent=2);f.write('\n')
    write('sample_results.json',summary)
    write('execution_bindings10.json',draft)
    write('calibration_input10.json',dict(schema='v2d.persona_release.calibration_input/1',dataset='actionsense',
        selected_ids=IDS,scope=artifact(out/'sample_results.json'),rows=calibration,
        original_results_unchanged=True,new_model_calls=0,new_simulations=0))
    write('closure.json',dict(schema='actionsense.persona20.scope10_closure/1',status='PASS',archives=archives,
        stored_archive_files=len(stored),stored_archive_bytes=sum(stored.values()),all_bound_files_rehashed=len(inputs.hashes),
        input_sha256={str(p):h for p,h in inputs.hashes.items() if str(p) not in stored},
        stored_hashes_bound_by_retention_manifests=True,new_model_calls=0,new_simulations=0))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    r=close(a.out);print(json.dumps({k:v for k,v in r.items() if k!='rows'}))
