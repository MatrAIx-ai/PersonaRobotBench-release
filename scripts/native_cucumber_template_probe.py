"""Fresh CPU-only explicit cucumber source versus121 mechanics/interface proof."""
import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',type=Path,required=True)
    parser.add_argument('--clip',type=int,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();job=args.job.resolve();sys.path.insert(0,str(job/'scripts'))
    import components_food as food
    import components_food_g1 as native
    import components_cucumber_template_g1 as wrapper
    from native_food_equivalence_probe import normalized_stage_hash
    from native_cucumber_template_equivalence import SCHEMA,source_for,validate_proof
    source_for(args.clip)  # Use the prepared job's exact allowlist, never a broad action alias.
    from food_fullrate_trace import native_header
    from pxr import Usd
    for module in (food,native,wrapper):
        if Path(module.__file__).resolve().parent!=job/'scripts':raise ValueError('Probe imported a different producer')
    original=dict(groups=copy.deepcopy(food.FOOD_GROUPS),build=food.build_scene,environment=food.FoodEnvironment,
        budget=food.episode_seconds,scope=food.SCOPE,native=food.NATIVE_G1)
    rows=[]
    with tempfile.TemporaryDirectory(prefix='cucumber-template-cpu-') as temporary:
        for number in (121,args.clip):
            folder=Path(temporary)/str(number);folder.mkdir();stage=Usd.Stage.CreateNew(str(folder/'initial.usda'))
            if number==121:spec,_=native.build_scene(stage,121,folder,**wrapper.build_options())
            else:spec,_=wrapper.build_scene(stage,number,folder)
            source=spec['source_sample'];targets=[f'peel_strip_{i:02d}' for i in range(16)]
            response=food.food_response_schema(121,['observe','hold','done','peel_strip'],targets)
            config=json.loads((job/'success_check/configs/task_configs/actionsense'/(source['sample_id']+'.json')).read_text())
            if config['sample']!={k:source[k] for k in ('dataset','sample_id')}:raise ValueError('CPU target checker sample differs')
            excluded=('number','source_sample','source_clip_id','mechanics_template_clip_id','asset_provenance')
            rows.append(dict(clip_id=number,source=source,scene_hash=normalized_stage_hash(folder/'initial_flattened.usda'),
                mechanics={k:v for k,v in spec.items() if k not in excluded},geometry=food.peel_geometry(121),path=food.peel_path(121),
                original_criteria={k:v for k,v in config.items() if k!='sample'},response_schema=response,
                model_budget=wrapper.BUDGET,termination_contract=wrapper.TERMINATION))
            if number!=121:
                if spec['number']!=spec['source_clip_id'] or spec['mechanics_template_clip_id']!=121:raise ValueError('Public scene identity differs')
                public=wrapper.public_observation(dict(time_s=12.5,clip_id=121,episode_sim_budget_s=140),source)
                task=wrapper.task_contract(source,spec,dict(id='A',source='designed_explicit_preference_not_source_identity'))
                for value in (task,public):
                    if not value['clip_id']==value['source_clip_id']==number:raise ValueError('Public template source identity differs')
                    if value['source_sample']!=source or value['mechanics_template_clip_id']!=121:raise ValueError('Public template binding differs')
                if public['episode_sim_budget_s']!=300 or public['remaining_sim_seconds']!=287.5:raise ValueError('Native public budget differs')
                rows[-1]['public_contract_example']=dict(task=task,observation=public,
                    fullrate_header=native_header(number,list(spec['g1_controller']['initial_joint_positions_rad'])),
                    checker_sample=config['sample'],checker_provenance_run_id=f'interaction-{number}',asset_provenance=spec['asset_provenance'])
            del stage
    unchanged=(food.FOOD_GROUPS==original['groups'] and food.build_scene is original['build'] and food.FoodEnvironment is original['environment']
        and food.episode_seconds is original['budget'] and food.SCOPE==original['scope'] and food.NATIVE_G1==original['native'])
    result=dict(schema=SCHEMA,status='CPU_EXPLICIT_TEMPLATE_EQUAL_NOT_TARGET_SUCCESS',source_clip_id=args.clip,source=source_for(args.clip),
        mechanics_template_clip_id=121,rows=rows,qualified_physics_globals_unchanged=unchanged,new_model_calls=0,new_physics_trials=0,
        target_task_success=None,target_physical_success=None,source_persona_success=None,
        normalization='USD root-layer documentation path only; source identity is compared separately, no scene property removed')
    validate_proof(result,source_for(args.clip))
    with args.out.open('x') as stream:stream.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status=result['status'],source_clip_id=args.clip,mechanics_template_clip_id=121,new_model_calls=0,new_physics_trials=0)))


if __name__=='__main__':main()
