"""Explicit offline WLASL provider adaptation with unchanged measured criteria.

The original Astra worker is retained byte-for-byte. Its pure raw-audit and
feature functions are called after authenticating the derivative and actual
provider identity, instead of invoking its Astra-only historical launch plan.
No execute/main/simulator entry point is called.
"""
import copy
import json
from pathlib import Path
import subprocess
import sys
import types

from v2d_official_persona_score import require,digest


def compatible_signature(actual, expected):
    """Record portable launch paths; retain exact physics and runtime settings.

    Wrapper/dependency directories are host launch infrastructure. Their path
    equality is not evidence of binary equivalence; the separately rechecked
    measured trace, source modules, assets and scene establish scoring inputs.
    """
    left,right=copy.deepcopy(actual),copy.deepcopy(expected)
    locks={}
    for label,value in (('actual',left),('reference',right)):
        locks[label]={key:value['runtime'].pop(key,None) for key in ('lock_path','wrapper','deps')}
    require(left==right,'Neutral physical assets, modules or runtime differ')
    return locks


def measured_checks(criteria,features):
    import math
    checks=[]
    for clause in criteria['constraints']:
        value=features['right'][clause['feature']];neutral=clause['neutral_value']
        require(all(type(x) in (int,float) and math.isfinite(x) for x in
                    (value,neutral,clause['minimum'],clause['maximum'])) and neutral>0,
                'Invalid measured feature or frozen denominator')
        ratio=value/neutral
        checks.append(dict(feature=clause['feature'],measured=value,neutral=neutral,ratio=ratio,
            minimum=clause['minimum'],maximum=clause['maximum'],passed=clause['minimum']<=ratio<=clause['maximum']))
    require(bool(checks),'No frozen persona constraints')
    return checks


def score_validated(expected,ev,inputs,out,original,worker_ref,adaptation):
    from v2d_deepseek_adaptation import verified_producer,BASELINE
    inputs.bind(__file__)
    root,commit=verified_producer(dict(clip_id=expected['clip_id'],producer={'commit':BASELINE}),adaptation)
    inputs.bind(adaptation['path'],adaptation['sha256'])
    require(ev.run['code']['commit']==commit and ev.run['code']['working_tree_dirty'] is False,
            'Actual run differs from admitted producer')
    folder=ev.original_root/'sign';protocol=ev.read('sign/protocol.json')
    require(Path(protocol['source_root']).resolve()==root,'Native protocol has a foreign producer')
    require(protocol['model']=='deepseek-flash' and protocol['reasoning_effort'] in ('low','high','max'),
            'Unsupported actual provider identity')
    require(ev.run['provider_configuration']['model']==protocol['model'] and
            ev.run['provider_configuration']['reasoning_effort']==protocol['reasoning_effort'],
            'Run/protocol provider identity differs')
    # Bind every frozen job file to the archive and its actual producer bytes.
    original_job_fallbacks=[]
    for name,expected_sha in protocol['frozen_source_hashes'].items():
        archived='sign/job/'+name
        if archived in ev.entries:
            require(digest(ev.data(archived))==expected_sha,'Archived native source differs: '+name)
        else:
            # The archive omits some job files (including empty __init__.py).
            # Require their retained original bytes and the archived protocol
            # hash; never synthesize a missing file or change archive contents.
            inputs.capture(folder/'job'/name,expected_sha)
            original_job_fallbacks.append(name)
        if name.startswith('scripts/'):
            inputs.capture(root/name,expected_sha)
    public=ev.read('public_context.json')
    requests=sorted(n for n in ev.entries if '/requests/' in n and n.endswith('.json'))
    require(bool(requests),'No authenticated model requests')
    for name in requests:
        request=ev.read(name)
        require(request['expected_model']==protocol['model'] and
                request['expected_reasoning_effort']==protocol['reasoning_effort'],
                'Actual request identity differs')
        require(request['task']['clip_id']==expected['clip_id'] and
                request['task']['profile_memory_context']==public and
                request['task']['source_conditioning_instruction']==public['personalized_instruction'],
                'Actual source context differs')
    # The raw auditor verifies receipt identity, executed actions, all measured
    # frames, the complete original task scorer and source/asset integrity.
    raw=inputs.capture(worker_ref['path'],worker_ref['sha256'])
    worker=types.ModuleType('_wlasl_original_cpu_worker');worker.__file__=worker_ref['path']
    exec(compile(raw,worker_ref['path'],'exec'),worker.__dict__)
    audit=worker.raw_audit(folder,out/'raw')
    require(audit['task_success'] is ev.run['task_success'] and audit['model_calls']==len(requests),
            'Native audit task/call count differs')
    # Pure feature modules are the exact pinned historical sources.
    for name in worker.SCORE_MODULES:
        path=worker.PILOT/'score_modules'/f'{name}.py'
        require(str(path) in original['input_hashes'],'Unpinned historical score module')
        inputs.capture(path,original['input_hashes'][str(path)])
    helper=worker.score_module()
    calibration=inputs.read(expected['private_calibration']['path'],expected['private_calibration']['sha256'])
    criteria=inputs.read(expected['source_persona_criteria']['path'],expected['source_persona_criteria']['sha256'])
    helper_inputs=helper.Inputs();signature,driver=helper.signature(protocol,helper_inputs,folder/'job')
    lock_relocation=compatible_signature(signature,calibration['native_signature'])
    scene=ev.read('sign/episode/scene.json')
    require(helper.digest(helper.canonical_scene(scene))==calibration['scene_sha256'],
            'Actual scene differs from frozen neutral reference')
    trace=ev.read('sign/episode/trace.json');events=ev.read('sign/episode/autonomous_events.json')
    window=helper.native_window(trace,events)
    features=helper.measured_features(folder/'episode',trace,window)
    checks=measured_checks(criteria,features)
    raw_value=dict(schema='wlasl20.adapted_actual_score.v1',status='SCORED',clip_id=expected['clip_id'],
        source_condition=expected['source_condition'],task_success=ev.run['task_success'],
        persona_constraints_pass=all(c['passed'] for c in checks),physical_quality=audit['physical_quality'],
        checks=checks,model_calls=audit['model_calls'],native_actions=audit['actions'],window=window,
        measured_features=features,actual_profile_exact=True,source_run=inputs.bind(ev.original_root/'run.json',ev.run_sha),
        criteria=expected['source_persona_criteria'],calibration=expected['private_calibration'],
        public_input=expected['profile_handoff'],raw_audit=inputs.bind(out/'raw/audit.json'),
        producer_adaptation=adaptation,actual_model=protocol['model'],actual_effort=protocol['reasoning_effort'],
        portable_launch_paths=lock_relocation,runtime_binary_equivalence_asserted=False,
        original_job_fallbacks=original_job_fallbacks,
        original_persona_unchanged=True,
        new_model_calls=0,new_simulations=0,new_executions=0)
    raw_path=out/'adapted_raw_result.json';raw_path.write_text(json.dumps(raw_value,indent=2)+'\n')
    for path,expected_sha in audit['input_hashes'].items():inputs.capture(path,expected_sha)
    for path,expected_sha in helper_inputs.hashes.items():inputs.capture(path,expected_sha)
    inputs.verify()
    value=dict(schema='v2d.official_external_persona.v1',status='SCORED',clip_id=expected['clip_id'],
        dataset='wlasl',user_id=str(criteria['binding']['user_id']),source_run=raw_value['source_run'],
        source_run_sha256=ev.run_sha,task_success_original=ev.run['task_success'],
        persona_constraints_pass=raw_value['persona_constraints_pass'],
        joint_task_persona_success=bool(ev.run['task_success'] and raw_value['persona_constraints_pass']),
        physical_quality=audit['physical_quality'],criteria_mode='PROSPECTIVE_DEVELOPMENT_SOURCE_HISTORY_CONSISTENCY',
        raw_persona_result=inputs.bind(raw_path),criterion=expected['source_persona_criteria'],
        frozen_worker=worker_ref,producer_adaptation=adaptation,input_hashes=inputs.files,
        new_api_calls=0,new_models=0,new_simulations=0,new_actions=0,new_executions=0,
        scope='Explicit provider/budget adaptation; original frozen criteria and neutral reference; all scored frames retained.')
    (out/'result.json').write_text(json.dumps(value,indent=2)+'\n')
    return value
