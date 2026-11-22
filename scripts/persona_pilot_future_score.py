"""Derive a new AS episode's scoring inputs without changing frozen criteria.

No execution or model API exists here. The original scorer remains responsible
for requests, raw measurements and source provenance; its Astra-medium guard is
retained. EPIC uses its existing evaluate(new_batch, clip, fresh_out) directly.
"""
import argparse
import copy
import json
from pathlib import Path

import actionsense_persona20 as pilot
import actionsense_persona20_pacing_v21 as correction


def derive_documents(plan, protocol, plan_ref, protocol_ref, actual_run, prepared_run, new_plan_ref):
    """Pure derivation, preserving every non-location field and all input pins."""
    entries = [r for r in protocol['cases'] if r['clip_id'] == plan['clip_id']]
    if len(entries) != 1 or entries[0]['plan'] != plan_ref:
        raise ValueError('Original declaration does not bind this exact plan')
    old = entries[0]
    pins = {a['path']: a['sha256'] for a in plan['inputs']}
    for key, field in [('criterion', 'private_criterion'), ('public_input', 'public_input')]:
        if old[key]['path'] != plan[field] or pins.get(plan[field]) != old[key]['sha256']:
            raise ValueError('Original source/public input mismatch')
    derived = copy.deepcopy(plan)
    derived['actual_run'] = str(actual_run)
    derived['prepared_run'] = str(prepared_run)
    derived['derivation'] = {'schema': 'actionsense.new_episode_score_plan/1',
        'parent_plan': plan_ref, 'parent_protocol': protocol_ref,
        'changed_fields': ['actual_run', 'prepared_run'],
        'new_model_calls': 0, 'new_simulations': 0,
        'source_criteria_or_public_changed': False}
    declaration = copy.deepcopy(protocol)
    declaration['cases'] = [{**copy.deepcopy(old), 'plan': new_plan_ref}]
    declaration['new_episode_derivation'] = {
        'parent_protocol': protocol_ref, 'parent_plan': plan_ref,
        'old_outcome_inherited': False, 'source_interval_unchanged': True,
        'scope': 'Same versioned feature/criterion applied to a newly bound episode; no recalibration'}
    return derived, declaration


def prepare(original_plan, original_protocol, actual_run, prepared_run, out):
    paths = [Path(p).resolve() for p in (original_plan, original_protocol, actual_run, prepared_run, out)]
    original_plan, original_protocol, actual_run, prepared_run, out = paths
    if out.exists():
        raise ValueError('Fresh scoring directory required')
    plan = pilot.read(original_plan)
    pilot.verify(plan)
    protocol = correction.verify_declaration(original_protocol)
    # Capture artifacts before deriving; old source inputs are never rewritten.
    parent_plan, parent_protocol = pilot.artifact(original_plan), pilot.artifact(original_protocol)
    placeholder = {'path': str(out/'plan.json'), 'sha256': 'PENDING_DERIVATION'}
    derived, declaration = derive_documents(plan, protocol, parent_plan, parent_protocol,
                                            actual_run, prepared_run, placeholder)
    out.mkdir(parents=True)
    pilot.write(out/'plan.json', derived)
    declaration['cases'][0]['plan'] = pilot.artifact(out/'plan.json')
    pilot.write(out/'protocol.json', declaration)
    correction.verify_declaration(out/'protocol.json')
    if pilot.artifact(original_plan) != parent_plan or pilot.artifact(original_protocol) != parent_protocol:
        raise ValueError('Original input changed during derivation')
    receipt = dict(schema='actionsense.future_score_input_derivation/1', clip_id=plan['clip_id'],
        original_plan=parent_plan, original_protocol=parent_protocol,
        plan=pilot.artifact(out/'plan.json'), protocol=pilot.artifact(out/'protocol.json'),
        actual_run=str(actual_run), prepared_run=str(prepared_run),
        source_bounds_and_public_unchanged=True, original_results_unchanged=True,
        new_model_calls=0, new_simulations=0,
        reusable_calls=[{'call':'actionsense_persona20.score', 'plan':str(out/'plan.json')},
          {'call':'actionsense_persona20_pacing_v21.score', 'plan':str(out/'plan.json'),
           'protocol':str(out/'protocol.json'), 'out':str(out/'v21_result')}],
        model_guard='Existing v1 scorer requires actual gpt-6-astra/medium requests; not a generic-model certification',
        code=pilot.artifact(__file__))
    pilot.write(out/'derivation.json', receipt)
    return receipt


def score(binding, new_batch_json, fresh_out):
    """Official dispatcher ABI: score this new batch; return its result path.

    ``binding`` is one authenticated execution_bindings10 row. A fresh batch
    config may contain its exact original case; scoring does not require that
    new config's pathname to equal the historical case file. Original case and
    source artifacts remain pinned by the derived plan.
    """
    out = Path(fresh_out).resolve()
    if out.exists():
        raise ValueError('Fresh scoring output required')
    batch_path = Path(new_batch_json).resolve(); batch_ref = pilot.artifact(batch_path)
    batch = pilot.read(batch_path); clip = binding['clip_id']
    entries = [r for r in batch['runs'] if r['clip_id'] == clip]
    if len(entries) != 1:
        raise ValueError('Need one exact own-source batch episode')
    entry = entries[0]; trial = Path(entry['run_dir']).resolve()
    run_ref = pilot.artifact(trial/'run.json'); run = pilot.read(trial/'run.json')
    if entry.get('report_sha256') != run_ref['sha256'] or run.get('clip_id') != clip:
        raise ValueError('Batch run hash/source mismatch')
    for ref in [binding['plan'], binding['private_external_persona_criterion'],
                binding['external_scorer'], *[r for r in binding['bound_parameter_files'].values() if r]]:
        if pilot.sha(ref['path']) != ref['sha256']:
            raise ValueError('Original execution binding changed: '+ref['path'])
    if binding['dataset'] == 'actionsense':
        original_protocol = binding['scorer_call']['arguments']['--protocol']
        # Derive only locations; the source/case/native producer pins survive.
        derived = prepare(binding['plan']['path'], original_protocol, trial,
                          out/'not_executed_prepare', out/'derived')
        pilot.score(derived['plan']['path'])
        correction.score(derived['plan']['path'], derived['protocol']['path'], out/'v21')
        result_path = out/'v21/result.json'
    elif binding['dataset'] == 'epic_kitchens':
        import epic_persona20_score as epic
        epic.evaluate(batch_path, clip, out/'epic')
        result_path = out/'epic/score.json'
    else:
        raise ValueError('Unsupported pilot scoring dataset')
    result = pilot.read(result_path)
    actual_ref = result.get('source_run')
    actual_sha = actual_ref.get('sha256') if isinstance(actual_ref,dict) else result.get('source_run_sha256')
    if actual_sha != run_ref['sha256'] or result['clip_id'] != clip:
        raise ValueError('External scorer returned a different episode')
    if pilot.artifact(batch_path) != batch_ref or pilot.artifact(trial/'run.json') != run_ref:
        raise ValueError('Episode changed during scoring')
    pilot.write(out/'new_episode_score_receipt.json', dict(schema='v2d.new_episode_persona_score/1',
        clip_id=clip, dataset=binding['dataset'], batch=batch_ref, source_run=run_ref,
        result=pilot.artifact(result_path), new_model_calls=0, new_simulations=0,
        original_criteria_and_public_unchanged=True, code=pilot.artifact(__file__)))
    return result_path


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('original-plan','original-protocol','actual-run','prepared-run','out'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    result=prepare(a.original_plan,a.original_protocol,a.actual_run,a.prepared_run,a.out)
    print(json.dumps(result,indent=2))
