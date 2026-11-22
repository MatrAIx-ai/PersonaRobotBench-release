"""Source-bound G1 policy adapter for35 additional B07 ARCTIC queries.

Shares measured physics/sensors/control with the laptop implementation, while
freezing distinct intent-aware functional criteria and approved family assets.
Original source arrays and native replay are never replaced by this adapter.
"""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation
import v2d_laptop_episode as core
from v2d_arctic_policy_reference import IDS,expected_action,validate_binding
from v2d_arctic_policy_checker import contract_for,score_trace
from v2d_profile_handoff import load_public_handoff
from v2d_episode_persona import freeze_persona,score_persona
from persona_bridge.v2d import V2DHandoff
from persona_bridge.astra import atomic_json


def public_fixture_description(build,clip_id):
    """Authored asset semantics only; never publish poses, forces or criteria."""
    if clip_id!=457 or not build.get('adapted_object'):return ''
    paths={r.get('path') for r in build.get('added_colliding_solids',[])}
    if (paths!={'/World/object/bottom/G1GripFaceLeft','/World/object/bottom/G1GripFaceRight'}
        or build.get('native_object_geometry_preserved') is not True
        or build.get('runtime_hand_object_constraints')!=0):
        raise ValueError('Unsupported adapted-base public geometry description')
    return ('The two upright side grip faces are rigid parts of the laptop base and may be grasped as part of that base. '
            'They move with the base and are not separate loose objects.')


def setup(root,handoff,scene,output,clip_id):
    if clip_id not in IDS:raise ValueError('Unsupported B07 generic ARCTIC policy ID')
    root=Path(root).resolve();scene=Path(scene).resolve(strict=True);out=Path(output).resolve()
    payload,_=load_public_handoff(handoff,clip_id,root)
    if payload['semantic_action']!=expected_action(clip_id):raise ValueError('Source intent differs from the registered task')
    build=json.loads((scene.parent/'build.json').read_text());environment=validate_binding(root,scene,build,clip_id)
    contract=contract_for(clip_id);out.mkdir(parents=True,exist_ok=False)
    atomic_json(out/'frozen_contract.json',contract);atomic_json(out/'frozen_environment_binding.json',environment)
    original=V2DHandoff(json.dumps(payload));persona_binding=freeze_persona(handoff,original,out);adapted=original.payload
    adapted['raw_instruction']=contract['instruction']
    adapted['personalized_instruction']=contract['instruction']+'\nSource conditioning context:\n'+original.instruction
    description=public_fixture_description(build,clip_id)
    if description:
        adapted['personalized_instruction']=contract['instruction']+'\nPublic scene context:\n'+description+'\nSource conditioning context:\n'+original.instruction
        atomic_json(out/'public_scene_context.json',{'schema':'b07_public_scene_context.v1','scene_sha256':core.sha(scene),
            'description':description,'scope':'Authored asset semantics only; no private poses, forces, success thresholds or persona criteria.'})
    adapted['instruction_origin']='Benchmark-authored functional G1 task on source CAD; base handoff SHA256 '+original.sha256+'. Not an upstream success label or persona preference.'
    policy_handoff=V2DHandoff(json.dumps(adapted));atomic_json(out/'policy_handoff.private.json',policy_handoff.payload)
    return {'root':root,'scene':scene,'out':out,'clip_id':clip_id,'contract':contract,'environment_binding':environment,
        'handoff':policy_handoff,'source_handoff_sha256':original.sha256,'persona_binding':persona_binding,'family':expected_action(clip_id),
        'policy_folder':f'v2d_arctic_{contract["object_family"]}{clip_id}',
        'build':build,'source_scene_sha256':core.sha(scene),'time_s':0.,'trace':[],'terminated':False,'action_log':[],'model_status':'NOT_RUN','policy':None}


def initial_task_gate(c):
    row=c['trace'][-1];q=row['object_quaternion_wxyz']
    relative=Rotation.from_quat(q[0][[1,2,3,0]]).inv()*Rotation.from_quat(q[1][[1,2,3,0]])
    angle=float(abs(relative.as_rotvec()[2]));passed=angle<=c['contract']['closed_rad']
    atomic_json(c['out']/'initial_task_gate.json',{'passed':passed,'closed_angle_rad':angle,'maximum_rad':c['contract']['closed_rad'],'scope':'Authored closed-object task initialization, not success'})
    if not passed:raise RuntimeError('Task requires a closed initial articulation')


def score(c):
    x={key:np.asarray([r[key] for r in c['trace']]) for key in c['trace'][0]}
    result=score_trace(x,start_index=c['start_index'],limits=c['limits'],provenance=c['provenance'],contract=c['contract'],geometry=c['geometry'])
    return score_persona(c,result,checker='v2d_arctic_policy_checker:score_trace')


reset=core.reset
observe=core.observe
act=core.act
terminate=core.terminate
replay=core.replay


if __name__=='__main__':
    raise SystemExit(core.main(setup_fn=setup,score_fn=score,allowed_ids=IDS,entrypoint_path=__file__,post_reset_fn=initial_task_gate,description=__doc__,
        dependency_modules=('v2d_laptop_episode','v2d_arctic_policy_reference','v2d_arctic_policy_checker')))
