"""Explicit thumb-only damping candidate; original406 commands and criteria stay fixed."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import sys
from pxr import Usd

FROZEN=Path('/home/haichao/code/PersonaRobotBench-arctic416-immutable-producer-20261113')
sys.path.insert(0,str(FROZEN/'scripts'))
import arctic_g1_grasp_run as worker
import prepare_arctic_g1_candidate as base


def properties(stage):
    return {str(p.GetPath()):dict(type=str(p.GetTypeName()),
        attrs={a.GetName():(str(a.GetTypeName()),repr(a.Get())) for a in p.GetAttributes()},
        rels={r.GetName():list(map(str,r.GetTargets())) for r in p.GetRelationships()})
        for p in stage.Traverse()}


def changes(a,b):
    if set(a)!=set(b):raise ValueError('Prim inventory changed')
    changed=[]
    for p in a:
        if a[p]['type']!=b[p]['type'] or a[p]['rels']!=b[p]['rels'] or set(a[p]['attrs'])!=set(b[p]['attrs']):
            raise ValueError('Native prim schema/relationship/inventory changed')
        for attr in a[p]['attrs']:
            if a[p]['attrs'][attr]!=b[p]['attrs'][attr]:changed.append((p,attr))
    return sorted(changed)


def prepare(old_package,inertia_path,out):
    out.mkdir(parents=True,exist_ok=False)
    original=json.loads(old_package.read_text());old=Path(original['candidate']);spec=base.preflight(old)
    inertia=json.loads(inertia_path.read_text())
    assert spec['number']==inertia['source']==406 and inertia['rows']==1080
    for ref in inertia['inputs']:assert base.artifact(ref['path'])==ref
    names={n for n in spec['joints'] if n.startswith('right_thumb_')}
    assert set(inertia['joints'])==names and len(names)==5
    copied=out/'adapter_source.py';shutil.copyfile(__file__,copied)
    candidate=out/'candidate';candidate.mkdir();shutil.copyfile(old/spec['scene'],candidate/spec['scene'])
    original_stage=Usd.Stage.Open(str(old/spec['scene']));stage=Usd.Stage.Open(str(candidate/spec['scene']))
    before=properties(original_stage);expected=[]
    for n,row in inertia['joints'].items():
        assert row['proposed_damping_ratio_at_max_locked_inertia']==2.
        path=spec['joints'][n]['path'];attr=stage.GetPrimAtPath(path).GetAttribute('drive:angular:physics:damping')
        assert abs(attr.Get()-.8)<1e-6
        value=row['proposed_usd_angular_damping_per_degree'];assert 0<value<.8
        attr.Set(value);expected.append((path,'drive:angular:physics:damping'))
    stage.GetRootLayer().Save()
    after=properties(stage);assert changes(before,after)==sorted(expected),'Only five original thumb damping fields may change'
    fresh=copy.deepcopy(spec);fresh['scene_sha256']=base.digest(candidate/spec['scene'])
    fresh['engineering_control_adapter']=dict(schema='arctic406.thumb_damping_inertia_v1',
        generator=base.artifact(copied),inertia_diagnosis=base.artifact(inertia_path),original_package=base.artifact(old_package),
        rule='D_rad=4*sqrt(K_live_rad*max_locked_descendant_inertia_over_original07_actual_path), then D_USD=D_rad*pi/180',
        selected_ratio=2.,exact_changed_properties=[dict(path=p,property=k) for p,k in sorted(expected)],
        scope='Engineered actuator damping candidate, not a human-source motion modification or inherited qualification',
        source_task_persona_physical_thresholds_unchanged=True)
    fresh['preparation_sources']=[*fresh['preparation_sources'],base.artifact(copied),base.artifact(inertia_path)]
    base.save(candidate/'g1_candidate.json',fresh);base.preflight(candidate)
    refs=[]
    for mode in ('positive','no_action','wrong_action'):
        oldjob=json.loads((Path(original['jobs'][mode])/'job.json').read_text())
        plan=None if mode=='no_action' else Path(oldjob['motor_plan_file']['path'])
        job=worker.prepare(candidate,out/mode,mode=mode,motor_plan=plan,
            selected='right_middle_elastomer',opposing='right_thumb_elastomer',part='base')
        same=['number','mode','sensors','reset_state','motor_plan','initial_settle_s','final_hold_s','motor_interpolation','clock','model_calls_allowed']
        assert all(job[k]==oldjob[k] for k in same),'Original command/sensor/checker/reset altered'
        refs.append(dict(job=str(out/mode)))
    base.save(out/'source_control_conditions.json',refs)
    proof=dict(schema='arctic406.thumb_damping_candidate/1',status='CPU_PREPARED_NOT_EXECUTED',source=406,
        original_package=base.artifact(old_package),inertia=base.artifact(inertia_path),candidate=base.artifact(candidate/'g1_candidate.json'),
        scene=base.artifact(candidate/spec['scene']),composed_prim_count=len(before),changed_properties=[dict(path=p,property=a) for p,a in changes(before,after)],
        all_other_composed_prims_attributes_relationships_identical=True,original_three_role_commands_and_sensors_identical=True,
        source_checkers_limits_force_caps_stiffness_contact_selection_geometry_materials_solver_unchanged=True,
        command_path_screen_reused='Original07 exact commanded joint path/geometry; changed dynamic tracking is explicitly unqualified until new native controls.',
        task_success_inherited=False,persona_success_inherited=False,model_calls=0,new_simulations=0,
        controls=[base.artifact(Path(x['job'])/'job.json') for x in refs],generator=base.artifact(copied))
    base.save(out/'proof.json',proof);print(json.dumps({'status':proof['status'],'candidate':proof['candidate'],'changed_properties':len(proof['changed_properties'])}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('old-package','inertia','out'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();prepare(a.old_package.resolve(),a.inertia.resolve(),a.out.resolve())
