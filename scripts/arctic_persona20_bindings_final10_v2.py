"""Close exactly the ten fixed sources into execution/calibration manifests.

No launch, calibration or outcome selection. Every source must have a measured
persona verdict, including valid FAILs; original startup errors remain separate.
"""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import arctic_persona_pilot as common
from arctic_persona20_scope10 import SELECTED

ROOT=Path(__file__).resolve().parents[1]
S=Path('/home/haichao/code/persona_pilot_staging/validation_runs/arctic_persona20_20261114')
REPORT=ROOT/'reports/v2d_persona20_20261114/arctic'
PYTHON='/home/haichao/code/PersonaRobotBench/.venv-isaac6-v2d/bin/python'

def assert_scored(clip,score,run):
    common.require(score['clip_id']==clip and type(score['persona_constraints_pass'])is bool,'Missing measured own persona verdict')
    if clip==416:
        common.require(score['execution_status']=='RECOVERED_POSTEXECUTION_AUDIT_ONLY' and score['valid_executions_recovered']==1 and score['motion_completed_once'] and not score['original_run_marked_completed'],'416 recovery identity differs')
    else:
        common.require(score['action_valid'] and run['status']=='COMPLETED' and run['valid_executions']==1 and run['clip_id']==clip,'A missing/invalid actual cannot fill the ten-source cohort')
        common.require(score['task_success']==run['task_success'] and score['physical_quality']==run['physical_quality'],'Original task/physical changed')

def export(out):
    common.require(not out.exists(),'Fresh final closure required')
    oldpath=REPORT/'scope10_01/execution_bindings10.json'
    old=json.loads(oldpath.read_text());oldrows={r['clip_id']:r for r in old['rows']}
    rows=[];calibration=[]
    for clip in SELECTED:
        name='smoke411_prepare01'if clip==411 else f'source{clip}_prepare01'
        if clip==406:name='source406_prepare03'
        template=S/name/'model_plan.json';plan=json.loads(template.read_text())
        actual_plan=S/'source406_startup_recovery01/model_plan.json'if clip==406 else template
        actual=json.loads(actual_plan.read_text());common.require(plan['source']==actual['source']==clip,'Foreign actual/template')
        for key in ('prepared_scene','controls_manifest','producer_root','producer_commit','persona_criterion','profile','geometry'):
            common.require(plan[key]==actual[key],'Startup recovery changed semantic input: '+key)
        frozen_path=Path(plan['prepared_frozen_receipt']);frozen=json.loads(frozen_path.read_text());manifest=json.loads(common.verify(frozen['manifest']).read_text())
        output=Path(actual['output_root']);batch=output/'batch.json';run_path=archive=None
        # Original416 has no run/archive batch fields. Its authenticated
        # postexecution score binds the retained archive and condition identity.
        if batch.exists() and clip != 416:
            b=json.loads(batch.read_text());common.require(len(b['runs'])==1 and b['runs'][0]['clip_id']==clip,'Unexpected source batch')
            run_path=Path(b['runs'][0]['run_dir'])/'run.json';archive=Path(b['runs'][0]['archive']['manifest_path'])
        score_path=output/'persona_experimental_score01/summary.json'
        if clip==416:score_path=ROOT/'results/v2d_persona20/arctic/source416_postexecution_recovery02/summary.json'
        score=json.loads(score_path.read_text());run=json.loads(run_path.read_text())if run_path and run_path.exists()else None
        assert_scored(clip,score,run)
        original_archive=archive
        if clip==413:
            archive=common.verify(score['archive'])
            retained=json.loads(archive.read_text())['checker_retention']
            common.require(retained['original_archive']==common.artifact(original_archive)
                and retained['original_archive_rewritten'] is False,'Missing exact source413 checker retention')
        for ref in (plan['profile'],plan['geometry'],plan['persona_criterion']):common.verify(ref)
        contract=Path(plan['prepared_frozen_receipt']).parent/'job/contract.json'
        live=list(output.glob('*/arctic/job/contract.json'))
        if len(live)==1:contract=live[0]
        prepare=json.loads((template.parent/'prepare.log').read_text().splitlines()[0])
        launch=actual_plan.parent/'launch_receipt.json';launched=json.loads(launch.read_text());common.require(launched['plan']==common.artifact(actual_plan),'Actual launch differs')
        def producer(path,commit):
            common.require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=path,text=True).strip()==commit,'Producer revision differs')
            return dict(root=str(path),commit=commit)
        row=copy.deepcopy(oldrows[clip])
        row.update(status='SCORED',model_plan=common.artifact(template),actual_model_plan=common.artifact(actual_plan),
            model_producer=producer(plan['producer_root'],plan['producer_commit']),native_producer=producer(frozen['producer_root'],frozen['producer_commit']),
            frozen_preparation=common.artifact(frozen_path),profile_handoff=plan['profile'],actor_contract=common.artifact(contract),
            prepared_scene=common.artifact(Path(plan['prepared_scene'])/'initial.usda'),candidate_spec=common.artifact(Path(plan['prepared_scene'])/'g1_candidate.json'),
            controls_manifest=common.artifact(plan['controls_manifest']),control_package=frozen['package'],runtime_manifest=frozen['manifest'],runtime=manifest['runtime'],runtime_files=manifest['runtime_files'],
            native_source_binding=frozen['current_exact_source'],native_quality_contract_sha256=frozen['current_quality_contract_sha256'],geometry=plan['geometry'],
            prepare_command=prepare,prepare_command_cwd=plan['producer_root'],actor_batch_command=actual['command'],actor_guard_command=launched['command'],
            actor_launch_receipt=common.artifact(launch),score=common.artifact(score_path),run=None if clip==416 else common.artifact(run_path),
            archive=score['archive']if clip==416 else common.artifact(archive),existing_actor_must_not_be_relaunched=True,reason=None,
            task_success=score['task_success'],persona_constraints_pass=score['persona_constraints_pass'],physical_quality=score['physical_quality'],
            future_entrypoint='scripts/arctic_official_run_v2.py prepare/run/score; fresh recipe and actual output mandatory',
            future_template_scope='Same-source qualified prelaunch recipe; actual_model_plan separately identifies original execution. No old score is used by future execution.')
        if clip==406:row['retained_zero_request_startup_error']=common.artifact(S/'source406_startup_recovery01/retained_error_receipt.json')
        if clip==413:
            row['original_partial_archive']=common.artifact(original_archive)
            row['checker_retention_view']=common.artifact(archive)
        if clip!=416:
            row['scorer_command']=[PYTHON,'-B',str(ROOT/'scripts/arctic_persona20_measure.py'),'score',
                '--criterion',plan['persona_criterion']['path'],'--geometry',plan['geometry']['path'],
                '--run',str(run_path),'--archive',str(archive),'--supplement',score['criterion_supplement']['path'],
                '--out','<FRESH_OFFLINE_SCORE_OUTPUT_DIR>']
        row.pop('prospective_controls_manifest',None)
        rows.append(row)
        cal=dict(clip_id=clip,source_score=common.artifact(score_path),source_run=None if clip==416 else common.artifact(run_path),source_criterion=plan['persona_criterion'])
        if clip==416:
            archive_value=json.loads(common.verify(score['archive']).read_text());identities=[x['source']for x in archive_value['files']if x['source']['path'].endswith('/condition_receipt.json')]
            common.require(len(identities)==1,'Missing original416 episode identity');common.verify(identities[0]);cal['episode_identity']=identities[0]
        calibration.append(cal)
    common.require([r['clip_id']for r in rows]==list(SELECTED),'Frozen ten selection changed')
    out.mkdir()
    scope=common.artifact(REPORT/'scope10_01/manifest.json')
    common.write(out/'execution_bindings10.json',dict(schema='arctic.execution_bindings10/2',scope=scope,rows=rows,prior_bindings=common.artifact(oldpath),old_error_ids_audit_only=[412,448],valid_scored=10,no_actors_launched_by_this_export=True,global_registry_readiness_claimed=False,official_entrypoint=common.artifact(ROOT/'scripts/arctic_official_run_v2.py'),stop_after_exact10=True))
    common.write(out/'calibration_input10.json',dict(schema='arctic.original_persona_calibration_input/1',dataset='arctic',selected_ids=list(SELECTED),scope=scope,rows=calibration,original_scores_changed=False,calibration_not_run_by_export=True))
    print(json.dumps(dict(bindings=common.artifact(out/'execution_bindings10.json'),calibration_input=common.artifact(out/'calibration_input10.json'))))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();export(a.out.resolve())
