"""Prospective413 thumb effort limits from one fixed1.5N engineering rule.

Only five angular-drive maxForce fields may change. The entire previous04
three-role motor plan, geometry, reset, damping and numeric checkers remain.
No source trajectory or measured force is modified and no native task runs here.
"""
import argparse
import copy
import json
from pathlib import Path
import shutil
import math
import hashlib
import struct
import types

HELPER_PATH=Path(__file__).with_name('arctic_persona20_laptop_unload.py')
HELPER_SHA='c5c0dd8c256f45d59b581ff39d0be46544dfcd5ab0ea2357a2504b4de11c36d4'
HELPER_BYTES=HELPER_PATH.read_bytes()
if hashlib.sha256(HELPER_BYTES).hexdigest()!=HELPER_SHA:raise ValueError('Pinned unload author source changed')
source=types.ModuleType('_checked_413_unload_author');source.__file__=str(HELPER_PATH)
exec(compile(HELPER_BYTES,str(HELPER_PATH),'exec'),source.__dict__)

OLD=source.S/'arctic_persona20_20261114/source413_cross_controls04'
OLD_SHA='ade65f34f0546cdd6a5d6dc664ce009eadc09e9d665bea49532cb575b267b206'

def checked_caps(analysis):
    source.require(analysis['source']==413 and analysis['engineering_setpoint_N']==1.5,'Exact source and predeclared engineering setpoint required')
    caps=analysis['proposed_max_force_Nm'];source.require(set(caps)==set(source.THUMB),'Exactly original five thumb drives')
    source.require(all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and 0<v<1.5 for v in caps.values()),'Strictly lower finite physical torque limits; no clipping or default')
    return caps

def changed_properties(before,after):
    source.require(set(before)==set(after),'Native prim inventory changed');changed=[]
    for path,a in before.items():
        b=after[path];source.require(all(a[k]==b[k]for k in('type','schemas','rels')) and set(a['attrs'])==set(b['attrs']),'Native schemas/relationships/attributes changed')
        changed.extend((path,k)for k in a['attrs']if a['attrs'][k]!=b['attrs'][k])
    return sorted(changed)

def checked_applied(requested,applied):
    expected=struct.unpack('f',struct.pack('f',requested))[0]
    source.require(math.isfinite(applied) and 0<applied<1.5 and applied==expected,
        'Native float32 effort limit must remain positive/lower; no clipping or unexplained rounding')
    return applied

def prepare(analysis_path,out):
    source.require(not out.exists(),'Fresh candidate required');refs=[source.artifact(HELPER_PATH)]
    source.require(refs[0]['sha256']==HELPER_SHA,'Executed helper bytes no longer match source')
    analysis=source.read(analysis_path,refs);caps=checked_caps(analysis)
    package=source.read(OLD/'package.json',refs,OLD_SHA)
    source.require(analysis['original_package']==source.artifact(OLD/'package.json'),'Torque analysis must bind exact04 package')
    for ref in analysis['inputs']:source.verify(ref);refs.append(ref)
    out.mkdir();copied=out/'adapter_source.py';shutil.copyfile(__file__,copied)
    helper_copy=out/'unload_helper_source.py';helper_copy.write_bytes(HELPER_BYTES)
    worker,ik,base,audit,controls,helper,manifest,recorder=source.frozen_imports(package,out)
    controls.verify_package(OLD/'package.json',OLD_SHA)
    old=Path(package['candidate']);spec=base.preflight(old);source.require(spec['number']==413,'Exact source413')
    from pxr import Usd
    candidate=out/'candidate';candidate.mkdir();shutil.copyfile(old/spec['scene'],candidate/spec['scene'])
    original_stage=Usd.Stage.Open(str(old/spec['scene']));stage=Usd.Stage.Open(str(candidate/spec['scene']))
    before=source.properties(original_stage);expected=[];applied={}
    for name,value in caps.items():
        path=spec['joints'][name]['path'];prim=stage.GetPrimAtPath(path)
        source.require(prim.GetAttribute('drive:angular:physics:type').Get()=='force','Native force drive required')
        attr=prim.GetAttribute('drive:angular:physics:maxForce');source.require(attr.Get()==1.5,'Original native effort cap changed')
        source.require(attr.Set(value),'Native maxForce write failed')
        applied[name]=checked_applied(value,float(attr.Get()));expected.append((path,'drive:angular:physics:maxForce'))
    stage.GetRootLayer().Save();changes=changed_properties(before,source.properties(stage));source.require(changes==sorted(expected),'Only five thumb maxForce changes allowed')
    fresh=copy.deepcopy(spec);fresh['scene_sha256']=base.digest(candidate/spec['scene'])
    fresh['engineering_control_adapter']=dict(schema='arctic413.fixed_1p5N_effort_limits_v1',generator=source.artifact(copied),executed_author_helper=source.artifact(helper_copy),analysis=source.artifact(analysis_path),original_package=source.artifact(OLD/'package.json'),rule=analysis['rule'],engineering_setpoint_N=1.5,applied_max_force_Nm=applied,qualification_inherited=False,original_source_and_numeric_criteria_unchanged=True)
    fresh['preparation_sources']=[*fresh['preparation_sources'],source.artifact(copied),source.artifact(helper_copy),source.artifact(analysis_path)]
    base.save(candidate/'g1_candidate.json',fresh);base.preflight(candidate)
    rows=[]
    for role in('positive','no_action','wrong_action'):
        oldjob=source.read(Path(package['jobs'][role])/'job.json',refs)
        motor=None if role=='no_action'else Path(oldjob['motor_plan_file']['path'])
        job=worker.prepare(candidate,out/role,mode=role,motor_plan=motor,selected='right_index_elastomer',opposing='right_thumb_elastomer',part='top',cross_part_laptop_v2=True)
        same=('number','mode','sensors','reset_state','motor_plan','initial_settle_s','final_hold_s','clock','motor_interpolation','model_calls_allowed','cross_part_laptop_v2','control_scope','source_persona_outcome','designed_persona_outcome','original_numeric_task_thresholds_changed')
        source.require(all(job[k]==oldjob[k]for k in same),'Original04 command/reset/sensor/checker changed')
        rows.append(dict(job=str(out/role)))
    source.write(out/'source_control_conditions.json',rows)
    helper.verify_receipt(manifest,out/'cpu_executed_sources.json',job)
    for ref in refs:source.verify(ref)
    proof=dict(schema='arctic413.fixed_1p5N_effort_cpu_candidate/1',status='CPU_PREPARED_NOT_EXECUTED_NEW_OWN_PFF_REQUIRED',source=413,
        original_package=source.artifact(OLD/'package.json'),analysis=source.artifact(analysis_path),candidate=source.artifact(candidate/'g1_candidate.json'),scene=source.artifact(candidate/spec['scene']),
        changed_properties=[dict(path=p,property=k)for p,k in changes],applied_max_force_Nm=applied,composed_prims=len(before),
        all_other_native_properties_schemas_relationships_identical=True,original_three_role_actions_and_checkers_exact=True,
        geometric_path_reuse='Identical04 targets and collision geometry; dynamic tracking under new lower effort limits remains unqualified until fresh P/F/F.',
        limitations=analysis['limitations'],task_or_persona_success_inherited=False,new_models=0,new_simulations=0,
        conditions=source.artifact(out/'source_control_conditions.json'),inputs=refs,executed_native_sources=source.artifact(out/'cpu_executed_sources.json'))
    source.write(out/'proof.json',proof);print(json.dumps(dict(proof=source.artifact(out/'proof.json'),changed_properties=len(changes))))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--analysis',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();prepare(a.analysis.resolve(),a.out.resolve())
