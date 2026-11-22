"""Bind existing food criteria to modeled objects without changing thresholds.

Binding is resource metadata, not proof that required result measurements or
successful demonstrations exist. NTU sports retain explicit missing criteria.
"""
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
base=ROOT/'motion_player/task_models'
index=json.loads((base/'index.json').read_text())
catalog=json.loads((ROOT/'motion_player/success_criteria.json').read_text())
bindings=[]
for item in index['samples']:
    folder=base/'clips'/f"{item['number']:03d}"
    scene=json.loads((ROOT/item['scene']/'scene.json').read_text())
    record=catalog['samples'].get(item['key'])
    group=item['task_group']
    if record:
        config=copy.deepcopy(record['config'])
        logical='food_core' if group.startswith('peel_') else 'food_segments' if group.startswith('slice_') else 'bread_slice' if group.startswith('spread_') else 'receiving_cup'
        original_targets=copy.deepcopy(config['target_rules'])
        config['target_rules']={logical:config['target_rules']['_unassigned']}
        assert config['target_rules'][logical]==original_targets['_unassigned']
        targets=[n for n in scene['objects'] if n.startswith('food_segment_')] if logical=='food_segments' else [logical]
        binding=dict(number=item['number'],task_group=group,status='OBJECT_BINDING_ONLY',
                     criteria_source='unchanged upstream success_check',criteria_commit=catalog['commit'],
                     logical_target=logical,physical_target_paths=[scene['objects'][n]['path'] for n in targets],
                     tool_paths=[o['path'] for n,o in scene['objects'].items() if n in ['knife','peeler','spreader','pitcher']],
                     bound_config=config,required_observations=record['group'].get('requirements',[]),
                     thresholds_unchanged=True,task_outcome='NOT_EVALUABLE',
                     missing_evidence=scene['missing_success_evidence'])
    else:
        requirements={
            'shoot_at_basket':['Measured ball release from hands','Downward ball passage entirely through the modeled hoop'],
            'bounce_ball':['Measured prior hand contact','Ball/floor impact followed by a measured rebound'],
            'tennis_bat_swing':['Measured grasp on the racket handle','Actual racket movement during the swing'],
            'juggle_table_tennis':['Measured airborne balls and hand catches','Distinct ball identities and alternating catch events'],
        }
        binding=dict(number=item['number'],task_group=group,status='MISSING_UPSTREAM_SUCCESS_CRITERIA',
                     criteria_source=None,bound_config=None,task_outcome='NOT_EVALUABLE',
                     authored_object_goal_requirements=requirements[group],
                     note='Requirements describe authored task intent, not a published upstream scorer or a validated threshold.')
    (folder/'criteria_binding.json').write_text(json.dumps(binding,indent=2)+'\n')
    bindings.append(dict(number=item['number'],status=binding['status'],thresholds_unchanged=binding.get('thresholds_unchanged')))
(base/'criteria_bindings.json').write_text(json.dumps(dict(clip_count=62,bindings=bindings),indent=2)+'\n')
print('BOUND_EXISTING_CRITERIA',sum(r['status']=='OBJECT_BINDING_ONLY' for r in bindings),
      'MISSING_UPSTREAM',sum(r['status']=='MISSING_UPSTREAM_SUCCESS_CRITERIA' for r in bindings),flush=True)
