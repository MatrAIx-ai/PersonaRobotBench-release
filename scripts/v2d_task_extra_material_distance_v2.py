"""Pure saved-measurement distance extension for existing ARCTIC grasp tasks.

Only max_translation_drift (metres) is halved. Contact force/gain, rotation,
slip speed, control provenance, support, safety and original outcome persist.
ActionSense peeling has coverage/material-retention predicates, not an upper
distance tolerance; this extension deliberately does not alter those.
"""
from __future__ import annotations
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
FACTOR=0.5
SOURCE='success_check/rules/test_stable_grasp.py'
SOURCE_SHA='54b05bfa0c090eec6d32a058acf101ae64e348dcf64ebcb5385a11e6f48ae403'
ADAPTERS=['arctic_translation']


def configure(base_helper,factor):
    global FACTOR
    require(type(factor) in (int,float) and math.isfinite(factor) and 0 < factor <= .5,
            'Material distance factor must be positive and at most one half')
    FACTOR = factor


def require(value,message):
    if not value:raise ValueError(message)


def number(value,name):
    require(type(value)in(int,float) and math.isfinite(value),'Nonfinite '+name)
    return float(value)


def rules():
    raw=(ROOT/SOURCE).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==SOURCE_SHA,'Frozen stable-grasp rule source changed')
    tree=ast.parse(raw)
    functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name.startswith('test_')]
    require(len(functions)==7,'Unexpected original stable-grasp predicate set')
    scope={}
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(ROOT/SOURCE),'exec'),scope)
    return {node.name:scope[node.name] for node in functions}


def checker_state(checker):
    require(checker.get('status')=='READY_FOR_CHECKER' and not checker.get('issues'),
            'Original grasp measurement contract was not valid')
    cfg,inp=checker['bound_config'],checker['checker_input']
    require(cfg['task_group_id'] in ('box_grab','capsulemachine_grab','ketchup_grab','laptop_grab'),
            'Unsupported stable-grasp task')
    require(cfg['sample']==inp['sample'],'Grasp config/measurement source differs')
    targets=cfg['target_rules'];require(len(targets)==1,'Ambiguous target relation')
    target,params=next(iter(targets.items()))
    window=inp['final_window'];require(isinstance(window,list) and len(window)>=2,'Missing final measurement window')
    times=[number(x['t'],'time')for x in window]
    require(all(b>a for a,b in zip(times,times[1:])),'Nonmonotonic final window')
    require(times[-1]-times[0]+1e-7>=cfg['time_window_rules']['hold_s'],'Incomplete final hold')
    require(max(b-a for a,b in zip(times,times[1:]))<=cfg['time_window_rules']['max_gap_s']+1e-7,
            'Final measurement window has a gap')
    def values(key,unit,kind='number'):
        items=[x['measurements'][key]for x in window]
        require(all(v.get('valid') is True and v.get('unit')==unit and v.get('entity_id')==target for v in items),
                'Invalid or foreign measurement '+key)
        return [number(v['value'],key)for v in items]if kind=='number'else[v['value']for v in items]
    def param(key,signal):return number(params[signal][key],key)
    initial=inp['initial']['measurements']['hand_contact_force']
    require(initial['unit']=='N' and initial['entity_id']==target and initial['valid'] is True,'Invalid initial contact')
    state=SimpleNamespace(initial=number(initial['value'],'initial force'),forces=values('hand_contact_force','N'),
        displacement=values('hand_object_translation_drift','m'),rotation=values('hand_object_rotation_drift','rad'),
        slip=values('contact_slip_speed','m/s'),control=values('object_control_source','1','string'),
        clearance=values('support_clearance','m'),support=values('support_contact_force','N'),
        minimum_contact_force=param('min_contact_force','hand_contact_force'),
        minimum_contact_gain=param('min_contact_gain','hand_contact_force'),
        max_translation=param('max_translation_drift','hand_object_translation_drift'),
        max_rotation=param('max_rotation_drift','hand_object_rotation_drift'),
        max_slip=param('max_slip_speed','contact_slip_speed'),
        min_clearance=param('min_clearance','support_clearance'),max_support=param('max_support_force','support_contact_force'),
        requires_lift=cfg['task_rules']['require_lift'])
    require(type(state.requires_lift)is bool,'Invalid lift requirement')
    require(all(x>=0 for values_ in (state.forces,state.displacement,state.rotation,state.slip,state.support)
                for x in values_) and state.initial>=0,'Negative physical magnitude')
    require(state.minimum_contact_force>0 and state.max_translation>0,'Invalid physical bound')
    require(all(x in ('contact_dynamics','sensor_observed','external_trajectory','kinematic_replay')for x in state.control),
            'Unknown control provenance')
    return state


def check_all(functions,state):
    result={}
    for name,fn in sorted(functions.items()):
        try:fn(state);result[name]=True
        except AssertionError:result[name]=False
    return result


def score_verification(verification, *, expected_original, expected_sample=None):
    """Return the adapter detail; caller binds these bytes to an exact episode."""
    require(type(expected_original)is bool,'Original task outcome unavailable')
    checker=verification['checker']
    parts=checker if set(checker)=={'selected','opposing'}else{'selected':checker}
    functions=rules();original={};modified={};thresholds=[]
    for name,part in parts.items():
        if expected_sample is not None:
            require(part['bound_config']['sample']['sample_id']==expected_sample,'Foreign source query')
        state=checker_state(part);before=check_all(functions,state)
        stated={v['name']:v['passed']for v in part['checks']}
        require(before==stated and part['task_outcome']==('PASS'if all(before.values())else'FAIL'),
                'Original stable-grasp predicates do not reproduce saved result')
        previous=state.max_translation;state.max_translation*=FACTOR
        after=check_all(functions,state)
        require(all(after[k]==before[k]for k in before if k!='test_relative_translation'),
                'Non-distance grasp predicate changed')
        original.update({name+'.'+k:v for k,v in before.items()});modified.update({name+'.'+k:v for k,v in after.items()})
        observed=max(state.displacement)
        thresholds.append(dict(name=name+'.max_translation_drift',unit='m',original_threshold=previous,
            new_threshold=state.max_translation,observed=observed,original_predicate_pass=before['test_relative_translation'],
            new_predicate_pass=after['test_relative_translation'],original_margin=previous-observed,
            new_margin=state.max_translation-observed,measurement_scope='Original entire authenticated final window',
            rationale='Only maximum hand/object relative translation drift; force, gain, rotation, slip speed, control and support unchanged.',
            factor=FACTOR,independent_factor_justification=False))
    require(verification.get('strict_task_outcome')==('PASS'if expected_original else'FAIL'),
            'Original strict task outcome differs from episode')
    return dict(adapter='arctic_translation',thresholds=thresholds,original_checks=original,modified_checks=modified,
        original_recomputation='All seven original stable-grasp predicates reproduced for each selected/opposing relation',
        modified_checker_success=all(modified.values()),checker_source=SOURCE,checker_sha256=SOURCE_SHA,
        unchanged=['contact force/gain','rotation','slip speed','control provenance','support','original strict task gates',
                   'persona','physical quality','native termination'],new_model_calls=0,new_simulations=0)


def extra_adapter(run,inputs,dataset):
    return 'arctic_translation'if dataset=='arctic'else None


def arctic_translation(run,inputs):
    path=Path(run['evidence']['recording'])/'verification.json'
    verification=inputs.read(path,historical=True)
    require(verification.get('number')==run['clip_id'],'Foreign ARCTIC verification')
    sample=(run.get('source_binding')or{}).get('query_id')
    return score_verification(verification,expected_original=run['task_success'],expected_sample=sample)


def rescore_official_row(row,inputs):
    """Offline release bridge, including recovered416 without inventing run.json.

    ``inputs.read(ref)`` must verify the exact SHA256 in the supplied reference.
    For ordinary episodes the immutable archive binds verification bytes.
    """
    require(row['dataset']=='arctic','Only ARCTIC rows use this bridge')
    if row['reference']['source_run'] is None:
        summary=inputs.read(row['reference']['persona_score'])
        require(row['clip_id']==416 and summary['clip_id']==416 and summary['motion_completed_once'] is True,
                'Unsupported missing-run recovery')
        verification=inputs.read(summary['inputs']['raw_rescore'])
        verification_ref=summary['inputs']['raw_rescore']
    else:
        run=inputs.read(row['reference']['source_run'])
        archive=inputs.read(row['execution_binding']['archive'])
        require(archive['clip_id']==row['clip_id'],'Foreign original archive')
        path=Path(run['evidence']['recording'])/'verification.json'
        entries=[f for f in archive['files']if Path(f['original_path']).resolve()==path.resolve()]
        require(len(entries)==1,'Archive does not bind original verification')
        verification_ref=dict(path=str(path),sha256=entries[0]['source_sha256'])
        verification=inputs.read(verification_ref)
        require(verification['number']==row['clip_id'],'Foreign original verification')
    detail=score_verification(verification,expected_original=row['metrics']['task_success_original'],
                              expected_sample=row['sample_id'])
    detail['verification_evidence']=verification_ref
    return detail
