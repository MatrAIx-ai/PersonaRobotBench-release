"""Engineering replay of a retained454 action prefix at an explicit physics rate.

No new model inference,no expert action,no source-human trajectory playback.
The historical scene,actions,contract and runtime are hash-bound and preserved.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

from audit_b07_astra_evidence import read,sha,canonical


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--source-episode',type=Path,required=True)
    parser.add_argument('--retained-actions',type=int,required=True)
    parser.add_argument('--physics-hz',type=int,choices=(240,480,960),required=True)
    args,remaining=parser.parse_known_args()
    source=args.source_episode.resolve(strict=True);old=read(source);folder=source.parent
    if old['id']!=454 or old['status']!='MEASURED_POLICY_EPISODE' or old.get('source_replay'):
        raise ValueError('Explicit measured454 independent-policy source required')
    count=args.retained_actions
    if not 1<=count<=len(old['actions']):raise ValueError('Unavailable retained action prefix')
    for flag,value in [('--id','454'),('--mode','external'),('--max-decisions',str(count))]:
        if flag not in remaining or remaining[remaining.index(flag)+1]!=value:
            raise ValueError('Explicit retained-prefix configuration required:'+flag)
    if float(remaining[remaining.index('--horizon')+1])!=old['horizon_s']:
        raise ValueError('Decision horizon must remain unchanged')
    runtime=folder/'driver_snapshot.py'
    if sha(runtime)!=old['driver_sha256']:raise ValueError('Historical direct laptop runtime differs')
    spec=importlib.util.spec_from_file_location('b07_retained_laptop_prefix_core',runtime)
    core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
    sys.modules['v2d_laptop_episode']=core
    for module,expected in old['dependency_sha256'].items():
        if sha(Path(sys.modules[module].__file__))!=expected:
            raise ValueError('Historical runtime dependency differs:'+module)
    actions=[];action_hashes=[]
    for i in range(count):
        exchange=folder/'policy_exchange'/f'{i:03d}'
        action=read(exchange/'action.json');receipt=read(exchange/'invocation.json')
        if (sha(exchange/'action.json')!=receipt['response_sha256'] or action!=old['actions'][i]['action']
            or receipt['model']!='gpt-6-astra' or receipt['reasoning_effort']!='medium'
            or read(exchange/'request.json')['decision_horizon_s']!=old['horizon_s']):
            raise ValueError('Retained action/receipt/horizon binding differs')
        actions.append(action);action_hashes.append(sha(exchange/'action.json'))
    original_setup=core.setup;original_publish=core.atomic_json
    def setup(*positional,**keywords):
        c=original_setup(*positional,**keywords)
        if (c['source_scene_sha256']!=old['source_scene_sha256'] or canonical(c['contract'])!=old['contract_sha256']
            or c['source_handoff_sha256']!=old['source_handoff_sha256']
            or c['handoff'].sha256!=old['policy_handoff_sha256']):
            raise ValueError('Retained scene/contract/source/policy handoff differs')
        c.update(physics_hz=args.physics_hz,
            solver_position_iterations=old['provenance']['robot_solver_iterations']['position'],
            solver_velocity_iterations=old['provenance']['robot_solver_iterations']['velocity'])
        return c
    class FixedPrefix:
        def __init__(self,*unused,**options):self.calls=[];self.index=0
        def step(self,observation,dt):
            if self.index>=count:raise ValueError('Retained prefix exhausted')
            action=actions[self.index];self.index+=1
            return json.loads(json.dumps(action))
    def publish(path,payload):
        if Path(path).name=='episode.json':
            payload=dict(payload)
            payload.update(mode='retained_prefix_engineering_replay',scope=__doc__,
                model_calls=0,completed_model_turns=0,fresh_astra_inference=False,
                source_model_episode=str(source),source_model_episode_sha256=sha(source),
                source_action_sha256s=action_hashes,retained_action_count=count,
                retained_runtime_sha256=sha(runtime),explicit_physics_hz=args.physics_hz,
                original_motion_modified=False,source_contract_unchanged=True)
            if payload['status']=='MEASURED_POLICY_EPISODE':payload['status']='MEASURED_RETAINED_PREFIX_ENGINEERING_REPLAY'
            elif payload['status'] in ('WAITING_FOR_ASTRA','EXECUTING_ASTRA'):payload['status']='EXECUTING_RETAINED_PREFIX'
        return original_publish(path,payload)
    core.ExternalPolicy=FixedPrefix;core.atomic_json=publish
    sys.argv[1:]=remaining
    return core.main(setup_fn=setup,score_fn=core.score,entrypoint_path=__file__,
        dependency_modules=('v2d_laptop_episode',),allowed_ids=(454,),description=__doc__)


if __name__=='__main__':raise SystemExit(main())
