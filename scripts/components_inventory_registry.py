"""Authored inventory fixtures bound to each ActionSense sample's original rules.

These fixtures preserve explicit source counts. They are not source reconstruction
or G1 controllers. Missing source geometry/persona evidence stays missing.
"""
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path

INVENTORY_CLIPS = {136:'retrieve_items',137:'clear_board',141:'retrieve_items',
    150:'retrieve_place_settings',151:'set_table',152:'stack_dishes',
    153:'load_dishwasher',158:'retrieve_items',176:'retrieve_replace_items'}

def inventory_spec(root, number):
    root=Path(root)
    if number not in INVENTORY_CLIPS: raise ValueError('Unsupported inventory clip')
    sample=next(s for s in json.loads((root/'motion_player/index.json').read_text())['samples'] if s['number']==number)
    path=root/f"success_check/configs/task_configs/actionsense/{sample['sample_id']}.json"
    original=json.loads(path.read_text());group=INVENTORY_CLIPS[number]
    if original['sample']['sample_id']!=sample['sample_id'] or original['task_group_id']!=group:
        raise ValueError('Source/checker identity mismatch')
    counts=original['task_rules']['class_counts'] or ({'board_item':2} if number==137 else {'supply_box':1})
    source='board' if number==137 else 'source';target='destination'
    objects={};goals={};links={}
    for cls,count in counts.items():
        for i in range(count):
            name=f'{cls}_{i:02d}';j=len(objects)
            size=([.09,.09,.028] if 'plate' in cls else [.07,.07,.06] if cls in ('bowl','mug','glass') else [.07,.055,.04])
            pos=[-.48+(j%3)*.15,-.44+(j//3)*.17,.7+size[2]/2+.002]
            goal=[.25+(j%3)*.15,-.44+(j//3)*.17,.7+size[2]/2]
            parent=f'{cls}_{i-1:02d}' if number==152 and i else 'table'
            if number==152:goal=[.36,-.32+list(counts).index(cls)*.25,.7+size[2]*(i+.5)]
            objects[name]=dict(path='/World/Objects/'+name,class_id=cls,size=size,initial=pos,target=goal,
                               kind='cylinder' if cls in ('large_plate','small_plate','bowl','mug','glass') else 'box')
            goals[name]=dict(class_id=cls,initial_region=source,final_region=target,mode='placed',support_id=parent,holder_id='none')
            links[name]=parent
    if original['task_rules']['class_counts'] is not None and dict(Counter(g['class_id'] for g in goals.values()))!=original['task_rules']['class_counts']:
        raise ValueError('Original object counts must be preserved')
    config=copy.deepcopy(original)
    if number==152:config['task_rules']['stack_links']=links
    spec=dict(number=number,clip=number,sample=sample,task_group=group,objects=objects,goals=goals,
        checker='board_clearing' if number==137 else 'dish_stacking' if number==152 else 'object_placement',
        regions={source:dict(min=[-.65,-.62,.69],max=[.04,.62,1.4]),target:dict(min=[.09,-.62,.69],max=[.73,.62,1.4])},
        original_config_path=str(path.relative_to(root)),original_config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        embodiment='Cartesian XYZ parallel-jaw fixture; drive-only frictional acquisition',
        source_environment_reconstructed=False,source_motion_replayed=False,source_persona='NOT VALIDATED',
        assumptions=['Authored open work surface; cabinet doors and dishwasher enclosure are excluded.',
          'Solid rigid dish proxies; original explicit object classes and counts are retained.',
          'Generic supply labels use one authored supply box; broad get/replace label uses placement scope.',
          'Clear board contains two discrete objects and no loose residue; no wiping claim.',
          'Only gripper joints receive commands; object poses/velocities are never set after initialization.',
          'Persona A/B is an explicit authored pause preference, not a recovered participant trait.'])
    if number==137:
        from components_board_residue import residue_spec
        spec['residue']=residue_spec()
        spec['scene_revision']='clear_board_measured_residue_velocity1_v8'
        spec['physics_dt']=1/480
        spec['assumptions']=[s for s in spec['assumptions'] if not s.startswith('Clear board contains')]
        spec['assumptions'].append('Clear board includes 12 physically simulated rigid crumbs, a mounted sweep bar and a receiving tray. No cloth or wet-cleaning reconstruction.')
        spec['assumptions'].append(spec['residue']['contact_model_note'])
    return spec,config

def designed_persona_result(variant, names, acquisitions, pauses, order, clear=False):
    missing=set(names)-set(acquisitions)
    good=not missing and all(pauses.get(n,0)>=2 if variant=='A' else pauses.get(n,0)<.2 for n in names)
    if clear:good &= order[:2]==(['board_item_00','board_item_01'] if variant=='A' else ['board_item_01','board_item_00'])
    return dict(outcome='PASS' if good else 'FAIL',source='designed_explicit_preference',
                measured_stationary_pause_s=pauses,missing_acquisition=sorted(missing),acquisition_order=order)
