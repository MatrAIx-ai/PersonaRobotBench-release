"""Verify new component model receipts and executed actions without rerunning them.

An evidence PASS is not a physical/task/persona PASS. Interrupted inference is
reported separately; an unverified trial must never enter a success denominator.
"""
import argparse
import json
import re
from pathlib import Path
from audit_autonomous_astra import check_authorized_events, digest, read, require
from v2d_contact_astra_policy import validate_response
from astra_provider import audit_provider_evidence, audit_codex_identity_retry, inference_call_count
import components_sign_generation as generation


def check_generation_identity(report, request):
    """Bind private source provenance without feeding it into the planner."""
    recorded=report.get('generation_experiment')
    require(isinstance(recorded,dict),'Missing generation experiment record')
    condition=recorded.get('condition')
    require(condition in generation.CONDITIONS,'Unknown recorded generation condition')
    contract_hash=report.get('contract_sha256')
    require(isinstance(contract_hash,str) and re.fullmatch(r'[0-9a-f]{64}',contract_hash) is not None,
            'Missing source contract hash for generation experiment')
    expected=generation.experiment(condition,contract_hash)
    require(recorded==expected,'Recorded generation experiment differs from frozen protocol')
    parameters=report.get('parameters',{})
    require(parameters.get('mode')=='astra' and parameters.get('generation_condition')==condition,
            'Generation experiment must match the recorded Astra condition')
    require(report.get('clip_id')==358 and parameters.get('number')==358,
            'Generation experiment source clip differs')
    require(report.get('source_persona_evaluation')=='N/A' and parameters.get('persona') is None,
            'Generation experiment cannot claim persona success')
    require(report.get('task_outcome')=='NOT_EVALUATED',
            'Generation task success cannot be inferred from the fixed YES checker')
    require(request.get('task')==generation.planner_task(expected),
            'Generation task differs or contains withheld source/checker fields')
    observation=request.get('observation',{})
    allowed=set(generation.OBSERVATION_FIELDS)|{'execution_history'}
    require(isinstance(observation,dict) and set(generation.OBSERVATION_FIELDS)<=set(observation)
            and set(observation)<=allowed,
            'Generation observation differs or contains withheld fields')
    forbidden={'source_condition','source_user','current_user','persona','user_history','history_usage',
               'semantic_action','criteria','criteria_scope','execution_contract','generation_condition',
               'generation_experiment','task_outcome','scoring','fixed_yes_motor_diagnostic'}
    def visit(value):
        if isinstance(value,dict):
            require(not (forbidden & set(value)),'Generation observation contains withheld nested fields')
            for item in value.values():visit(item)
        elif isinstance(value,list):
            for item in value:visit(item)
    visit(observation)


def check_generation_artifacts(report_path, report):
    """Verify private identity against immutable launcher inputs, not label guesses."""
    root=Path(report_path).resolve().parent.parent
    job=root/'job'
    protocol_path=root/'protocol.json'
    protocol=read(protocol_path)
    record=report['generation_experiment']
    require(protocol.get('generation_experiment')==record,
            'Launcher and driver generation experiment differ')
    require(protocol.get('mode')=='astra' and protocol.get('clip_id')==358
            and protocol.get('task_key')==generation.TASK_KEY
            and protocol.get('max_model_requests')==6,
            'Generation launcher identity or budget differs')
    hashes=protocol.get('frozen_source_hashes',{})
    required={'generation_experiment.json','configs/tasks/wlasl_yes_smoke.json',
              'manifests/wlasl.json','source_sample.json','scripts/components_sign_generation.py',
              'scripts/components_sign.py','scripts/components_sign_run.py','scripts/astra_broker.py'}
    require(required<=set(hashes),'Generation launcher input hashes are incomplete')
    evidence={str(protocol_path):digest(protocol_path)}
    for relative,expected in hashes.items():
        path=job/relative
        require(path.resolve().is_relative_to(job.resolve()),'Frozen source path leaves job directory')
        require(digest(path)==expected,'Frozen generation input changed: '+relative)
        evidence[str(path)]=expected
    require(read(job/'generation_experiment.json')==record,'Frozen generation record differs')
    contract_path=job/'configs/tasks/wlasl_yes_smoke.json'
    require(Path(report['parameters']['contract']).resolve()==contract_path.resolve(),
            'Recorded generation source contract path differs')
    require(digest(contract_path)==report.get('contract_sha256')==record['source_contract_sha256']
            ==protocol.get('contract_sha256'),'Generation source contract hash differs')
    contract=read(contract_path)
    source=read(job/'source_sample.json')
    require(source==report.get('source_sample')==protocol.get('source_sample'),
            'Private generation source sample differs')
    require(contract.get('source_condition')==report.get('source_condition'),
            'Private generation source condition differs')
    manifest_path=job/'manifests/wlasl.json'
    require(digest(manifest_path)==report.get('source_manifest_sha256')==protocol.get('source_manifest_sha256'),
            'Generation source manifest hash differs')
    released=next((s for s in read(manifest_path)['samples']
                   if str(s['sample_id'])==str(source['sample_id'])),None)
    require(released is not None,'Generation source is absent from frozen manifest')
    identity={'dataset':source['dataset'],'sample_id':str(source['sample_id']),
              'user_id':str(source['user_id']),'semantic_action':source['action'],
              'variation_id':released['provenance']['source_record']['variation_id']}
    require(source['number']==358 and identity==report['source_condition']
            and str(released['user_id'])==identity['user_id'] and released['action']==identity['semantic_action'],
            'Private source identity does not match generation evidence')
    return evidence


def check_source_condition(report, request):
    """Bind a task-only source-identity episode without claiming persona success.

    Source identity is not an authored A/B preference. This path is opt-in only
    through an explicit report declaration; the legacy A/B checks stay intact.
    """
    condition=report['source_condition']
    fields={'dataset','sample_id','user_id','semantic_action','variation_id'}
    require(isinstance(condition,dict) and set(condition)==fields,
            'Recorded source condition schema is incomplete or ambiguous')
    for key in fields-{'variation_id'}:
        require(type(condition[key]) is str and bool(condition[key].strip()),
                'Recorded source condition has invalid '+key)
    # WLASL releases a variation index; AUTSL and NTU120 release none, and their condition carries None (v2d_registry._condition,
    # v2d_tennis_run.validate_binding).
    variation=condition['variation_id']
    require(variation is None if condition['dataset'] in ('autsl','ntu120') else type(variation) is int and variation>=0,
            'Recorded source condition has invalid variation_id')
    parameters=report.get('parameters',{})
    mode=parameters.get('instruction_mode')
    require(mode in ('gloss','described'),'Recorded instruction mode is missing or invalid')
    # NOT_EVALUATED is the 2026-11-04 team guide's name for the same non-claim (public profile handoff attached).
    require(report.get('source_persona_evaluation') in ('N/A','NOT_EVALUATED'),
            'Source-condition pilot cannot claim source-persona evaluation')
    require(parameters.get('persona') is None,
            'Source-condition pilot cannot silently use an authored A/B persona')
    empty_persona={'id':None,'explicit_persona':{},'status':'NOT_VALIDATED'}
    for label,payload in [('Task',request.get('task',{})),('Observation',request.get('observation',{}))]:
        received=payload.get('source_condition')
        require(isinstance(received,dict) and set(received)==fields and
                all(type(received[key]) is type(condition[key]) and received[key]==condition[key] for key in fields),
                label+' source condition differs from recorded trial')
        require(payload.get('persona')==empty_persona,
                label+' source persona must remain explicitly unvalidated and empty')
    require(request['task'].get('instruction_mode')==mode,
            'Model request instruction mode differs from recorded trial')
    current=request.get('observation',{}).get('current_user')
    require(current is None or current==condition['user_id'],
            'Observation current user differs from recorded source signer')


def check_trial_identity(report, request):
    if 'generation_experiment' in report:
        check_generation_identity(report,request)
        return
    parameters=report.get('parameters',{})
    clip=report.get('clip_id',parameters.get('clip',parameters.get('number')))
    if clip is None:
        # The existing jar recorder identifies its task by its scene directory.
        match=re.fullmatch(r'(\d+)_[A-Za-z0-9_-]+',Path(report.get('scene','')).name)
        require(match is not None,'Report lacks an explicit task identity')
        clip=int(match[1])
    persona=parameters.get('persona')
    task=request.get('task',{});observation=request.get('observation',{})
    require(task.get('clip_id')==int(clip),'Model request clip differs from recorded trial')
    if report.get('persona_evaluation_scope') == 'task_only_no_persona_checker':
        from b01_task_catalog import TASK_ONLY_IDS, component_key, registered_source
        if native_tap521_report(report):
            from native_tap521_qualification import SOURCE,FAMILY
            expected_source=SOURCE;expected_key='v2d_clip521_contact_components'
            require(clip==521 and parameters.get('clip')==521 and report.get('source_clip_id')==521
                    and report.get('mechanics_template_clip_id')is None,'Own521 source identity differs')
            for payload in (task,observation):
                require(payload.get('clip_id')==payload.get('source_clip_id')==521
                        and payload.get('native_family')==FAMILY and payload.get('mechanics_template_clip_id')is None,
                        'Own521 public source/family identity differs')
        elif native_tap_template_report(report):
            template=521 if report.get('native_family')=='native_tap_close_explicit_template'else 507
            if template==521:
                from native_tap_close_source_equivalence import source_for,FAMILY
            else:
                from native_tap_source_equivalence import source_for,FAMILY
            expected_source=source_for(clip);expected_key=f'v2d_clip{clip}_contact_components'
            require(parameters.get('clip')==clip and report.get('source_clip_id')==clip and report.get('mechanics_template_clip_id')==template,'Tap template source identity differs')
            for payload in (task,observation):
                require(payload.get('clip_id')==payload.get('source_clip_id')==clip and payload.get('mechanics_template_clip_id')==template and payload.get('native_family')==FAMILY,'Tap public source/template identity differs')
        elif native_cupboard_report(report):
            from native_cupboard501_qualification import SOURCE,FAMILY
            if report.get('native_family')in('native_cupboard503','native_cupboard_close_explicit_template'):
                from native_cupboard503_qualification import SOURCE,FAMILY
            if report.get('native_family')in('native_fridge512','native_fridge_close_explicit_template'):
                from native_fridge512_qualification import SOURCE,FAMILY
            if report.get('native_family')=='native_fridge512':
                require(report.get('mechanics_template_clip_id')is None,'Own512 cannot declare another mechanics template')
                for payload in (task,observation):
                    require(payload.get('mechanics_template_clip_id')is None,'Own512 public mechanics cannot claim a template')
            if report.get('native_family')in('native_cupboard_explicit_template','native_cupboard_close_explicit_template','native_fridge_close_explicit_template'):
                if report['native_family']=='native_fridge_close_explicit_template':
                    from native_fridge_close_source_equivalence import source_for,FAMILY
                    template_id=512
                elif report['native_family']=='native_cupboard_close_explicit_template':
                    from native_cupboard_close_source_equivalence import source_for,FAMILY
                    template_id=503
                else:
                    from native_cupboard_source_equivalence import source_for,FAMILY
                    template_id=501
                SOURCE=source_for(clip)
                require(report.get('mechanics_template_clip_id')==template_id,'Cupboard mechanics template differs')
                for payload in (task,observation):
                    require(payload.get('mechanics_template_clip_id')==template_id,'Cupboard public mechanics template differs')
            expected_source=SOURCE;expected_key=f'v2d_clip{SOURCE["number"]}_articulated_components'
            require(clip==SOURCE['number'] and parameters.get('clip')==clip and report.get('source_clip_id')==clip,
                    'Native cupboard source identity differs')
            for payload in (task,observation):
                require(payload.get('clip_id')==payload.get('source_clip_id')==clip and payload.get('native_family')==FAMILY,
                        'Native cupboard public source/family identity differs')
        elif native_drawer_equivalence_report(report):
            from native_articulated_source_equivalence import source_for
            expected_source = source_for(clip)
            expected_key = f'v2d_clip{clip}_articulated_components'
            require(parameters.get('clip') == clip and report.get('source_clip_id') == clip
                    and report.get('mechanics_template_clip_id') == 505,
                    'Native drawer source/template identity differs')
            for payload in (task, observation):
                require(payload.get('clip_id') == payload.get('source_clip_id') == clip
                        and payload.get('mechanics_template_clip_id') == 505,
                        'Native drawer public source/template identity differs')
        else:
            require(clip in TASK_ONLY_IDS and parameters.get('clip') == clip,
                    'Task-only component scope requires a registered clip')
            expected_source = registered_source(clip); expected_key = component_key(clip)
        source = report.get('source_sample', {})
        require(source == expected_source, 'Task-only source identity differs from registered sample')
        require(task.get('source_sample') == observation.get('source_sample') == source,
                'Model source identity differs from task-only episode')
        require(parameters.get('persona') is None and report.get('source_persona_evaluation') == 'N/A'
                and report.get('persona_checker', {}).get('outcome') == 'N/A',
                'Task-only component cannot claim persona success')
        for payload in (task, observation):
            require(payload.get('persona', {}).get('id') is None
                    and payload.get('persona', {}).get('status') == 'N/A',
                    'Task-only component must explicitly declare absent persona evaluation')
        require(task.get('key') == expected_key, 'Task-only component key differs')
        return
    if 'source_condition' in report:
        check_source_condition(report,request)
        return
    request_persona=task.get('persona',{}).get('id',observation.get('current_user'))
    # S is the Gait3D source-support persona; A/B remain designed explicit preferences.
    require(persona in ('A','B','S') and request_persona==persona,'Model request persona differs from recorded trial')
    for value in [observation.get('current_user'),observation.get('persona',{}).get('id')]:
        if value is not None:require(value==persona,'Observation persona differs from recorded trial')


def native_drawer_equivalence_report(report):
    """A declaration selects stricter artifact validation, never admission alone."""
    return (report.get('persona_evaluation_scope') == 'task_only_no_persona_checker'
            and not native_cupboard_report(report)and not native_tap_template_report(report)and not native_tap521_report(report)
            and report.get('clip_id') != 505
            and ('source_clip_id' in report or 'mechanics_template_clip_id' in report))


def native_tap521_report(report):
    return report.get('native_family')=='native_tap521'


def check_native_tap521_artifacts(report_path,report):
    from native_tap521_qualification import verify_job,SOURCE,FAMILY,BUDGET,TERMINATION
    job=Path(report_path).resolve().parent.parent;prepared,_=verify_job(job)
    require(report.get('clip_id')==report.get('source_clip_id')==521 and report.get('mechanics_template_clip_id')is None
            and report.get('source_sample')==SOURCE and report.get('native_family')==FAMILY
            and report.get('parameters',{}).get('clip')==521 and report['parameters'].get('mode')=='astra'
            and report.get('persona_evaluation_scope')=='task_only_no_persona_checker'
            and report.get('reference_actions_supplied')is False and report.get('model_budget')==BUDGET
            and report.get('termination_contract')==TERMINATION,'Own521 actual binding/contract differs')
    require(report.get('qualification_sha256')==digest(job/'native_tap521_qualification.json'),'Own521 qualification differs')
    spec=json.loads((job/'evidence/scene.json').read_text())
    require(spec.get('number')==spec.get('source_clip_id')==521 and spec.get('source_sample')==SOURCE
            and spec.get('native_family')==FAMILY and spec.get('mechanics_template_clip_id')is None,'Own521 scene identity differs')
    for name in ('checker_config.json','checker_input.json'):
        item=json.loads((job/'evidence'/name).read_text())
        require(item.get('sample')=={k:SOURCE[k]for k in ('dataset','sample_id')},'Own521 checker source differs')
    evidence={str(job/name):digest(job/name)for name in ('prepared.json','native_tap521_qualification.json','source_sample.json','task_config.json')}
    required={'native_tap521_core.py','components_tap521_g1_astra.py','b01_tap.py','b01_particles.py','b01_physics.py','components_articulated_g1.py','components_g1_mounted_tool.py'}
    require(set(report.get('implementation_sha256',{}))==required,'Own521 implementation declaration differs')
    for name,expected in report['implementation_sha256'].items():
        path=job/'scripts'/name
        require(digest(path)==expected==prepared['source_files'].get('scripts/'+name),'Own521 executed bytes differ')
        evidence[str(path)]=expected
    return evidence


def native_tap_template_report(report):
    return report.get('native_family')in('native_tap_explicit_template','native_tap_close_explicit_template')


def check_native_tap_template_artifacts(report_path,report):
    template=521 if report.get('native_family')=='native_tap_close_explicit_template'else 507
    if template==521:
        from native_tap_close_source_equivalence import verify_job,implementation_hashes,FAMILY
        from native_tap521_qualification import BUDGET,TERMINATION
    else:
        from native_tap_source_equivalence import verify_job,implementation_hashes,FAMILY
        from native_tap507_qualification import BUDGET,TERMINATION
    qualification=f'native_tap{template}_qualification.json'
    equivalence='native_tap_close_source_equivalence.json'if template==521 else'native_tap_source_equivalence.json'
    job=Path(report_path).resolve().parent.parent;prepared,_=verify_job(job);source=prepared['source_sample'];number=source['number']
    require(report.get('clip_id')==report.get('source_clip_id')==number and report.get('mechanics_template_clip_id')==template
            and report.get('source_sample')==source and report.get('native_family')==FAMILY
            and report.get('parameters',{}).get('clip')==number and report['parameters'].get('mode')=='astra'
            and report.get('persona_evaluation_scope')=='task_only_no_persona_checker'
            and report.get('reference_actions_supplied')is False and report.get('model_budget')==BUDGET
            and report.get('termination_contract')==TERMINATION,'Tap actual binding/contract differs')
    require(report.get('source_adapter_sha256')==implementation_hashes(job),'Tap executed source adapter differs')
    require(report.get('qualification_sha256')==digest(job/qualification),'Tap executed qualification differs')
    spec=json.loads((job/'evidence/scene.json').read_text())
    require(spec.get('number')==spec.get('source_clip_id')==number and spec.get('source_sample')==source and spec.get('mechanics_template_clip_id')==template,'Tap scene source differs')
    for name in ('checker_config.json','checker_input.json'):
        item=json.loads((job/'evidence'/name).read_text())
        require(item.get('sample')=={k:source[k]for k in ('dataset','sample_id')},'Tap checker source differs')
    evidence={str(job/name):digest(job/name)for name in ('prepared.json',qualification,equivalence,'source_sample.json','task_config.json')}
    required={f'native_tap{template}_core.py',f'components_tap{template}_g1_astra.py','b01_tap.py','b01_particles.py','b01_physics.py','components_articulated_g1.py','components_g1_mounted_tool.py'}
    require(set(report.get('implementation_sha256',{}))==required,'Tap implementation declaration differs')
    for name,expected in report['implementation_sha256'].items():
        path=job/'scripts'/name
        require(digest(path)==expected==prepared['source_files'].get('scripts/'+name),'Tap executed physical/orchestration bytes differ')
        evidence[str(path)]=expected
    return evidence


def native_cupboard_report(report):
    return report.get('native_family')in('native_cupboard501','native_cupboard503','native_cupboard_explicit_template','native_cupboard_close_explicit_template','native_fridge512','native_fridge_close_explicit_template')


def check_native_cupboard_artifacts(report_path,report):
    from native_cupboard501_qualification import verify_job,SOURCE,FAMILY,BUDGET,TERMINATION
    fridge=report.get('native_family')in('native_fridge512','native_fridge_close_explicit_template')
    closing=fridge or report.get('native_family')in('native_cupboard503','native_cupboard_close_explicit_template')
    if closing:
        from native_cupboard503_qualification import verify_job,SOURCE,FAMILY,BUDGET,TERMINATION
    if fridge:
        from native_fridge512_qualification import verify_job,SOURCE,FAMILY,BUDGET,TERMINATION
    template=report.get('native_family')in('native_cupboard_explicit_template','native_cupboard_close_explicit_template','native_fridge_close_explicit_template')
    template_id=512 if fridge else 503 if closing else 501
    equivalence_name='native_fridge_close_source_equivalence.json'if fridge else'native_cupboard_close_source_equivalence.json'if closing else'native_cupboard_source_equivalence.json'
    if template:
        if fridge:
            from native_fridge_close_source_equivalence import verify_job,source_for,implementation_hashes,FAMILY
        elif closing:
            from native_cupboard_close_source_equivalence import verify_job,source_for,implementation_hashes,FAMILY
        else:
            from native_cupboard_source_equivalence import verify_job,source_for,implementation_hashes,FAMILY
        SOURCE=source_for(report.get('clip_id'))
    job=Path(report_path).resolve().parent.parent;prepared,_=verify_job(job)
    require(report.get('clip_id')==report.get('source_clip_id')==SOURCE['number'] and report.get('source_sample')==SOURCE
            and report.get('parameters',{}).get('clip')==SOURCE['number'] and report['parameters'].get('mode')=='astra'
            and report.get('persona_evaluation_scope')=='task_only_no_persona_checker'
            and report.get('reference_actions_supplied')is False and report.get('native_family')==FAMILY
            and report.get('model_budget')==BUDGET and report.get('termination_contract')==TERMINATION,
            'Native cupboard actual source/family/budget differs')
    manifest=job/('native_fridge512_qualification.json'if fridge else'native_cupboard503_qualification.json'if closing else'native_cupboard501_qualification.json')
    require(report.get('qualification_sha256')==digest(manifest),'Native cupboard qualification binding differs')
    files=(manifest.name,'prepared.json','source_sample.json','task_config.json')
    evidence={str(job/name):digest(job/name)for name in files}
    if template:
        require(report.get('mechanics_template_clip_id')==template_id
                and report.get('source_adapter_sha256')==implementation_hashes(job)
                and report.get('source_equivalence_sha256')==digest(job/equivalence_name),
                'Cupboard template implementation/proof differs')
        scene=read(job/'evidence/scene.json')
        require(scene.get('source_sample')==SOURCE and scene.get('number')==scene.get('source_clip_id')==SOURCE['number']
                and scene.get('mechanics_template_clip_id')==template_id and scene.get('native_family')==FAMILY
                and scene.get('config')==read(job/'task_config.json'),'Cupboard scene source/checker differs')
        for name in report['source_adapter_sha256']:
            evidence[str(job/'scripts'/name)]=digest(job/'scripts'/name)
        evidence[str(job/equivalence_name)]=digest(job/equivalence_name)
    implementations=report.get('implementation_sha256',{})
    required={'components_articulated.py','components_articulated_g1.py','components_cupboard_g1.py',
        'components_g1_mounted_tool.py','interaction_geometry.py','components_cupboard_g1_astra.py'}
    if closing:
        required.remove('components_cupboard_g1_astra.py');required.add('components_fridge_close_g1.py'if fridge else'components_cupboard_close_g1.py')
        wrapper=job/('scripts/components_fridge_close_g1_astra.py'if fridge else'scripts/components_cupboard_close_g1_astra.py')
        require(report.get('model_orchestrator_sha256')==digest(wrapper)==prepared['source_files'].get('scripts/'+wrapper.name),'Closing model wrapper differs')
        evidence[str(wrapper)]=digest(wrapper)
    if fridge and not template:
        require(report.get('mechanics_template_clip_id')is None,'Own512 cannot declare another mechanics template')
        scene=read(job/'evidence/scene.json')
        from components_fridge_close_g1 import validate_source_spec
        validate_source_spec(scene)
    require(set(implementations)==required,'Native cupboard implementation declaration differs')
    for name,expected in implementations.items():
        path=job/'scripts'/name
        require(digest(path)==expected==prepared['source_files'].get('scripts/'+name),'Native cupboard executed source differs: '+name)
        evidence[str(path)]=expected
    return evidence


def check_native_drawer_equivalence_artifacts(report_path, report):
    from native_articulated_source_equivalence import verify_job
    job = Path(report_path).resolve().parent.parent
    proof, equivalence = verify_job(job, number=report.get('clip_id'))
    source = equivalence['target']['source_sample']
    require(report.get('source_sample') == source and report.get('source_clip_id') == source['number']
            and report.get('mechanics_template_clip_id') == 505,
            'Native drawer report differs from qualified source proof')
    manifest = job/'native_articulated_qualification.json'
    require(report.get('qualification_sha256') == digest(manifest),
            'Native drawer report qualification hash differs')
    require(report.get('reference_actions_supplied') is False and report.get('parameters', {}).get('mode') == 'astra',
            'Native drawer actual cannot use reference actions')
    files = ('native_articulated_qualification.json','native_articulated_source_equivalence.json',
             'native_articulated_source_cpu.json','prepared.json','source_sample.json','task_config.json')
    evidence = {str(job/name):digest(job/name) for name in files}
    implementations = report.get('implementation_sha256', {})
    required = {'components_articulated.py','components_articulated_g1.py','components_articulated_g1_astra.py',
                'components_g1_mounted_tool.py','native_articulated_source_equivalence.py',
                'native_articulated_equivalence_probe.py','components_articulated_source_astra.py'}
    require(set(implementations) == required, 'Native drawer implementation inventory differs')
    for name, expected in implementations.items():
        path = job/'scripts'/name
        require(digest(path) == expected, 'Native drawer executed producer differs: '+name)
        evidence[str(path)] = expected
    return evidence


def audit(report_path, events_path, spool, inference):
    report=read(report_path);events=read(events_path)
    decisions=report.get('astra_decisions',[])
    require(bool(decisions),'No accepted model decisions; reference controls are not Astra trials')
    requests={read(p)['request_id']:p for p in spool.glob('*/requests/*.json')}
    invocations={read(p)['request_id']:p for p in inference.glob('*/invocation.json')}
    require(len(requests)==len(invocations)==len(decisions),'Incomplete or rejected invocation inventory')
    evidence={str(report_path):digest(report_path),str(events_path):digest(events_path)}
    if 'generation_experiment' in report:
        evidence.update(check_generation_artifacts(report_path,report))
    if native_drawer_equivalence_report(report):
        evidence.update(check_native_drawer_equivalence_artifacts(report_path,report))
    if native_tap521_report(report):
        evidence.update(check_native_tap521_artifacts(report_path,report))
    if native_tap_template_report(report):
        evidence.update(check_native_tap_template_artifacts(report_path,report))
    if native_cupboard_report(report):
        evidence.update(check_native_cupboard_artifacts(report_path,report))
    identities = set()
    for decision in decisions:
        identity=decision['request_id'];request_path=requests[identity]
        response_path=request_path.parent.parent/'responses'/request_path.name
        receipt_path=response_path.with_suffix('.receipt.json')
        request_raw=request_path.read_bytes();response_raw=response_path.read_bytes()
        request=json.loads(request_raw);response=json.loads(response_raw);receipt=read(receipt_path)
        check_trial_identity(report,request)
        validate_response(response,receipt,request,request_raw,response_raw)
        identities.add((receipt['model'], receipt['reasoning_effort']))
        invocation_path=invocations[identity];folder=invocation_path.parent
        require(read(invocation_path)==receipt,'Receipt differs from actual broker invocation')
        require(digest(folder/'request.json')==digest(request_path),'Inference request differs')
        require(digest(folder/'response.json')==digest(response_path),'Inference response differs')
        require(digest(folder/'prompt.txt')==receipt['prompt_sha256'],'Inference prompt hash differs')
        if 'generation_experiment' in report:
            require(receipt.get('broker_policy_version')=='v1','Generation experiment requires the frozen v1 prompt policy')
            prompt=(folder/'prompt.txt').read_text()
            marker='\n\nSIMULATOR REQUEST:\n'
            require(prompt.count(marker)==1,'Generation broker prompt is missing its exact request')
            require(json.loads(prompt.split(marker,1)[1])=={k:v for k,v in request.items() if k!='response_schema'},
                    'Actual generation prompt differs from validated request')
            require(not any(label in prompt for label in generation.CONDITIONS),
                    'Generation condition label leaked into actual prompt')
        require(decision['request_sha256']==digest(request_path),'Stored decision request differs')
        require(decision['response_sha256']==digest(response_path),'Stored decision response differs')
        require(decision['actions']==[s['action'] for s in response['steps']],'Decision actions differ from model output')
        if receipt.get('backend', 'codex') == 'api':
            provider_files = audit_provider_evidence(folder, receipt, request, request_raw, response_raw)
        else:
            wire=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines() if line.strip()]
            require(any(e.get('type')=='turn.completed' for e in wire),'Missing completed model inference')
            messages=[e['item']['text'] for e in wire if e.get('type')=='item.completed' and e.get('item',{}).get('type')=='agent_message']
            require(any(json.loads(message)==response for message in messages),'Response differs from actual model stream')
            provider_files = [folder/'events.jsonl', *audit_codex_identity_retry(folder, receipt, request, request_raw, response_raw)]
        for path in [request_path,response_path,receipt_path,invocation_path,folder/'prompt.txt',*provider_files]:
            evidence[str(path)]=digest(path)
    check_authorized_events(decisions,events)
    require(len(identities) == 1, 'Mixed planner identities in one trial')
    model, effort = next(iter(identities))
    result=dict(status='PASS_INFERENCE_AND_ACTION_PROVENANCE',model=model,reasoning_effort=effort,
                model_calls=sum(inference_call_count(read(path)) for path in invocations.values()),
                accepted_model_decisions=len(decisions),executed_actions=len(events),task_success_not_implied=True,
                trial_clip_and_persona_verified='source_condition' not in report and report.get('persona_evaluation_scope') != 'task_only_no_persona_checker',auditor_sha256=digest(Path(__file__)),
                evidence_sha256=evidence)
    if report.get('persona_evaluation_scope') == 'task_only_no_persona_checker':
        result.update(trial_clip_and_source_identity_verified=True, source_persona_evaluation='N/A')
    if native_drawer_equivalence_report(report):
        result['qualified_native_drawer_source_equivalence_verified'] = True
    if native_cupboard_report(report):
        result['qualified_native_fridge512_source_verified'if report.get('native_family')in('native_fridge512','native_fridge_close_explicit_template')else'qualified_native_cupboard503_source_verified'if report.get('native_family')in('native_cupboard503','native_cupboard_close_explicit_template')else'qualified_native_cupboard501_source_verified'] = True
    if native_tap521_report(report):
        result['qualified_native_tap521_source_verified'] = True
    if native_tap_template_report(report):
        result['qualified_native_tap_template_source_verified'] = True
    if 'generation_experiment' in report:
        result.update(trial_clip_and_source_condition_verified=True,
                      generation_contract_and_withheld_inputs_verified=True,
                      generation_condition=report['generation_experiment']['condition'],
                      generation_contract_sha256=report['generation_experiment']['generation_contract_sha256'],
                      source_persona_evaluation='N/A',instruction_mode='matched_generation_protocol')
    elif 'source_condition' in report:
        result.update(trial_clip_and_source_condition_verified=True,
                      source_persona_evaluation='N/A',
                      instruction_mode=report['parameters']['instruction_mode'])
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ['report','events','spool','inference','out']:p.add_argument('--'+arg,type=Path,required=True)
    a=p.parse_args()
    result=audit(a.report,a.events,a.spool,a.inference)
    with a.out.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='evidence_sha256'}))


if __name__=='__main__':main()
