"""Freeze one measured-response406 proposal into original native control roles."""
import argparse
import copy
import json
from pathlib import Path
import sys
FROZEN=Path('/home/haichao/code/PersonaRobotBench-arctic416-immutable-producer-20261113')
sys.path.insert(0,str(FROZEN/'scripts'))
import arctic_g1_grasp_run as worker
import prepare_arctic_g1_candidate as base


def prepare(package_path,response,out):
    old=json.loads(package_path.read_text());proof=json.loads((response/'proof.json').read_text())
    assert proof['source']==406 and proof['status']=='CPU_ONLY_NOT_NATIVE_QUALIFIED' and proof['additional_normal_target_m']<=.001
    for ref in proof['inputs']:assert base.artifact(ref['path'])==ref
    candidate=Path(old['candidate']);spec=base.preflight(candidate)
    positive=json.loads((response/'positive_motor_plan.json').read_text())
    before=json.loads((Path(old['jobs']['positive'])/'job.json').read_text())
    assert positive['steps'][:-1]==before['motor_plan']['steps'] and len(positive['steps'])==7
    assert set(positive['steps'][-1]['joint_targets_rad'])=={n for n in spec['joints'] if n.startswith('right_thumb_')}
    path=json.loads((response/'positive_path.json').read_text());assert len(path['samples'])==175 and path['native_robot_colliders']==88 and not path['table_or_nonright_hand_intersections']
    for ref in path['inputs']:assert base.artifact(ref['path'])==ref
    out.mkdir(parents=True,exist_ok=False)
    previous_wrong=json.loads((Path(old['jobs']['wrong_action'])/'job.json').read_text())
    wrong=json.loads(Path(previous_wrong['motor_plan_file']['path']).read_text())
    wrong=dict(wrong,steps=[*wrong['steps'],copy.deepcopy(positive['steps'][-1])])
    worker.validate_plan(wrong,spec);base.save(out/'wrong_motor_plan.json',wrong)
    refs=[]
    for role in ('positive','no_action','wrong_action'):
        plan=None if role=='no_action' else response/'positive_motor_plan.json' if role=='positive' else out/'wrong_motor_plan.json'
        fresh=worker.prepare(candidate,out/role,mode=role,motor_plan=plan,selected='right_middle_elastomer',opposing='right_thumb_elastomer',part='base')
        prior=json.loads((Path(old['jobs'][role])/'job.json').read_text())
        for key in ('number','mode','sensors','reset_state','initial_settle_s','final_hold_s','motor_interpolation','clock','model_calls_allowed'):
            assert fresh[key]==prior[key]
        refs.append(dict(job=str(out/role)))
    base.save(out/'source_control_conditions.json',refs)
    base.save(out/'conditions_proof.json',dict(schema='arctic406.loaded_response_conditions/1',source=406,status='CPU_PREPARED_NATIVE_AND_WRONG_PATH_REQUIRED',
        scene_identical_to08=True,original_checker_sensors_reset_identical=True,
        change='Positive and outside-reset wrong action each append the same2s thumb-only motor step; no-action unchanged. No matched-horizon claim.',
        positive_command_samples=175,original_robot_colliders=88,positive_table_or_nonhand_intersections=0,
        maximum_input_hull_intersection_m=path['maximum_input_intersection_radius_m'],
        old_package=base.artifact(package_path),response=base.artifact(response/'proof.json'),positive_path=base.artifact(response/'positive_path.json'),
        code=base.artifact(__file__),model_calls=0,new_simulations=0,qualification=False))
    print(json.dumps({'status':'CPU_CONDITIONS_READY_WRONG_PATH_STILL_REQUIRED','controls':str(out/'source_control_conditions.json')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('package','response','out'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();prepare(a.package.resolve(),a.response.resolve(),a.out.resolve())
