"""Bind authored scenes to the unchanged upstream success rules.

No inferred grasp or success labels replace simulator observations. Unknown
contact patches make the relevant inventory measurement invalid.
"""
import copy
import importlib
import inspect
import math
from pathlib import Path
import sys
import bisect

ROOT=Path(__file__).resolve().parents[1]
CHECKERS=ROOT/'success_check'
if not CHECKERS.is_dir():
    CHECKERS=ROOT/'work/persona-branch-review-20261008/success_check'


def bound_config(spec, original):
    config=copy.deepcopy(original)
    config['sample']=copy.deepcopy(spec.get('variant_sample',config['sample']))
    targets=config['target_rules']
    if '_unassigned' in targets:config['target_rules']={'scene_relation':targets['_unassigned']}
    if spec['goals']:
        config['task_rules']['object_goals']=copy.deepcopy(spec['goals'])
        counts={}
        for g in spec['goals'].values():counts[g['class_id']]=counts.get(g['class_id'],0)+1
        config['task_rules']['class_counts']=counts
    return config


def score(spec, original, initial, frames, window=None, provenance='robot_execution', mode='strict'):
    config=bound_config(spec,original)
    if 'object_state' in config['task_rules']:
        from object_state_conditions import evaluate
        result=evaluate(spec,config,initial,frames,window)
        legacy=copy.deepcopy(config);legacy['task_rules'].pop('object_state')
        old,_,data=score(spec,legacy,initial,frames,window,provenance,mode)
        result['legacy_upstream_outcome']=old['outcome'];result['legacy_upstream_reason']=old.get('reason')
        if not spec['goals']:
            # Jar opening and headphone fit already use object-relative state.
            # Retain them and add measured object rest, never replace with joints.
            result['checks']+=old['checks']
            if any(not c['passed'] for c in result['checks']):result['outcome']='FAIL'
            elif old['outcome']=='NOT_EVALUABLE':result.update(outcome='NOT_EVALUABLE',reason=old.get('reason'))
        return result,config,data
    hold=config['time_window_rules']['hold_s']
    if window and window.get('start_s') is not None and window.get('end_s') is not None:
        selected=[f for f in frames if window['start_s']-1e-9<=f['t']<=window['end_s']+1e-9]
    else:
        end=frames[-1]['t'] if frames else 0
        start=max(0,bisect.bisect_right([f['t'] for f in frames],end-hold+1e-9)-1)
        selected=frames[start:]
    data={'schema_version':'1.0','sample':config['sample'],
          'provenance':{'kind':provenance,'run_id':f"interaction-{spec['number']}",'producer':'isaac_physx_articulation_contact_adapter','clock':'measured'},
          'initial':initial,'final_window':selected}
    # Test/adapter imports may move scripts ahead of an already-added checker
    # path. The two roots both contain task_registry.py; prefer the checker
    # root before importing its legacy top-level preprocessing package.
    if str(CHECKERS) in sys.path:
        sys.path.remove(str(CHECKERS))
    sys.path.insert(0,str(CHECKERS))
    from preprocessing.prepare import prepare_context
    from preprocessing.validation import CannotEvaluate,InvalidInput
    result={'outcome':'NOT_EVALUABLE','checks':[],'scope':'AUTHORED_SCENE_ADAPTATION','selected_frames':len(selected)}
    try:
        context=prepare_context(config,data,mode)
        module=importlib.import_module('rules.test_'+spec['checker'])
        state=module.prepare(context)
        for name,fn in inspect.getmembers(module,inspect.isfunction):
            if not name.startswith('test_'):continue
            try:
                fn(state);result['checks'].append({'name':name,'passed':True})
            except AssertionError:
                result['checks'].append({'name':name,'passed':False})
        result['outcome']='PASS' if result['checks'] and all(c['passed'] for c in result['checks']) else 'FAIL'
    except (CannotEvaluate,InvalidInput) as exc:
        result['reason']=str(exc)
        # These are explicitly partial diagnostics, never a replacement PASS.
        # Our inventory validity flag is conservative when the contact patch is
        # unknown; identity, region and speed can still be reviewed separately.
        if spec['goals'] and selected and any(not f['measurements'].get('inventory',{}).get('valid',False) for f in selected):
            diagnostic=copy.deepcopy(data)
            for frame in [diagnostic['initial']]+diagnostic['final_window']:
                if frame and 'inventory' in frame['measurements']:frame['measurements']['inventory']['valid']=True
            try:
                ctx=prepare_context(config,diagnostic,mode)
                module=importlib.import_module('rules.test_'+spec['checker']);state=module.prepare(ctx)
                partial=[]
                for name,fn in inspect.getmembers(module,inspect.isfunction):
                    if not name.startswith('test_') or name=='test_physical_support_or_hold':continue
                    try:fn(state);passed=True
                    except AssertionError:passed=False
                    partial.append({'name':name,'passed':passed})
                result['partial_checks']=partial
                result['unevaluated_checks']=['test_physical_support_or_hold']
            except (CannotEvaluate,InvalidInput):pass
    return result,config,data


def initial_readiness(spec,config,initial):
    from motion_criteria import leaves
    values={p.split('.')[-1]:v for section in ('target_rules','task_rules','time_window_rules') for p,v in leaves(config[section],section)}
    m=initial['measurements'];issues=[]
    if spec['goals']:
        for name,goal in spec['goals'].items():
            obj=m['inventory']['value'][name]
            if obj['region_id']!=goal['initial_region'] or obj['contained_fraction']<values['containment_min']:
                issues.append('Initial object outside expected region: '+name)
    elif 'headphone' in spec:
        distances=m['earcup_distances']['value']
        if spec['task_group']=='headphone_take_off':
            ready=max(distances)<=values['wear_distance_max_m'] and m['head_support_force']['value']>=values['head_support_min_N']
        else:ready=min(distances)>=values['detach_distance_min_m']
        if not ready:issues.append('Initial headphone seating/detachment or support does not meet the authored initial state')
    elif not m['thread_engaged']['value'] or m['lid_gap']['value']>=values['lid_gap_min_m']:
        issues.append('Jar does not start closed')
    return not issues,issues


def circle_overlap(r,R,d):
    if d>=r+R:return 0.
    if d<=abs(R-r):return math.pi*min(r,R)**2
    a=math.acos(max(-1,min(1,(d*d+r*r-R*R)/(2*d*r))))
    b=math.acos(max(-1,min(1,(d*d+R*R-r*r)/(2*d*R))))
    return r*r*a+R*R*b-.5*math.sqrt(max(0,(-d+r+R)*(d+r-R)*(d-r+R)*(d+r+R)))


def signal(value,unit,valid=True):
    return {'value':value,'unit':unit,'entity_id':'scene_relation','valid':bool(valid),'source':'simulator_state'}
