"""Replace only406's colliding diagonal approach with an outside descent."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import arctic_persona_pilot as common
import arctic_g1_kinematics as ik
import arctic_g1_grasp_run as worker
import arctic_persona20_box_path as audit


def prepare(author,geometry,out):
    preparation=json.loads((author/'preparation.json').read_text());candidate=Path(preparation['candidate'])
    common.verify(preparation['candidate_spec']);model,spec=ik.load_candidate(candidate)
    original=json.loads((author/'positive_motor_plan.json').read_text());target_q={**spec['initial_joint_positions_rad'],**original['steps'][0]['joint_targets_rad']}
    target=model.forward(target_q,model.palm_body);q=dict(spec['initial_joint_positions_rad']);steps=[];fits=[]
    for dx,duration in ((.10,3.),(.05,2.),(0.,2.)):
        pose=target.copy();pose[0,3]+=dx;record=ik.matrix_pose(pose)
        fit=model.solve(q,record['position_m'],record['orientation_wxyz'],max_nfev=450,restarts=3,position_tolerance_m=1e-6,orientation_tolerance_rad=1e-5)
        common.require(fit['success'],'Outside-descent native arm IK unreached')
        targets={n:float(v) for n,v in fit['joint_targets_rad'].items()};q.update(targets)
        steps.append({'joint_targets_rad':targets,'duration_s':duration});fits.append(fit)
    steps+=copy.deepcopy(original['steps'][1:]);plan={'schema_version':original['schema_version'],'steps':steps};worker.validate_plan(plan,spec)
    out.mkdir(parents=True,exist_ok=False);common.write(out/'positive_motor_plan.json',plan)
    proof={'source':406,'status':'CPU_OUTSIDE_DESCENT_REPAIR_PENDING_PATH_SCREEN','candidate':preparation['candidate_spec'],
        'old_plan':common.artifact(author/'positive_motor_plan.json'),'plan':common.artifact(out/'positive_motor_plan.json'),
        'old_path':common.artifact(author/'positive_path.json'),'native_ik':fits,
        'change':'Descend at+100mm outwardX before horizontal entry through+50mm. Same reset, original final open/close targets, source/object/support/checkers/native limits.',
        'source_arrays_changed':False,'new_simulations':0,'model_calls':0,'inputs':[common.artifact(p) for p in (Path(__file__),Path(audit.__file__),geometry)]}
    common.write(out/'preparation.json',proof)
    audit.screen(candidate,out/'positive_motor_plan.json',geometry,out/'positive_path.json')
    # The generic reused auditor's historical wording names a three-step path;
    # this explicit five-step authored plan has125 actual samples, as retained.
    result=json.loads((out/'positive_path.json').read_text());result['scope']='25 samples per native motor step (125 total here), all enabled robot colliders versus own measured passive bodies and explicit shorter support; no continuous/self-collision/cooked/dynamic certificate.'
    result['approach_author']=common.artifact(Path(__file__));(out/'positive_path.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--author',type=Path,required=True);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();prepare(a.author.resolve(),a.geometry.resolve(),a.out.resolve())
