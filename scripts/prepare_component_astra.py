"""Freeze an isolated execution job for the newly modeled V2D task variants.

Preparation is not readiness or success evidence. The commands use the existing
Astra broker/AutonomousPlanner protocol and require an actual PhysX trial.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from component_assets import resolve_hand_asset
from b01_task_catalog import ARTICULATED_IDS, CONTACT_IDS, TASK_ONLY_IDS, task_config
from components_material_registry import MATERIAL_GROUPS,NEW_MATERIAL_CLIPS,SPREAD_CLIPS
from components_spread_profile import PROFILE,PROFILES,PROFILE_CLIPS,profile_args,validate_sources as validate_spread_sources
from components_inventory_registry import INVENTORY_CLIPS
from components_tap_metrics import CLIPS as TAP_CLIPS
from components_jar_cycle_metrics import CLIPS as JAR_CYCLE_CLIPS
from component_source_context import DRIVERS as SOURCE_CONTEXT_DRIVERS, VERSION as SOURCE_CONTEXT_VERSION, prepare_context
from components_b05_registry import VERSION as B05_VERSION, FOOD_CLIPS as B05_FOOD_CLIPS, FOOD_GROUPS as B05_FOOD_GROUPS, MATERIAL_IDS as B05_MATERIAL_IDS, routes as b05_routes

ROOT = Path(__file__).resolve().parents[1]
COMPONENTS = {
    140: ('components_board.py', ['--clip', '140'], 'board_components', 'fixed board and rigid slices; mounted Cartesian tool robot'),
    104: ('components_food.py', ['--clip', '104'], 'food_components', 'mounted Cartesian tool robot'),
    113: ('components_food.py', ['--clip', '113'], 'food_components', 'mounted Cartesian tool robot'),
    121: ('components_food.py', ['--clip', '121'], 'food_components', 'mounted Cartesian peeler; fixed cucumber core'),
    122: ('components_food.py', ['--clip', '122', '--max-decisions', '20'], 'food_components', 'mounted Cartesian slicer; authored cucumber sorting board'),
    123: ('components_food.py', ['--clip', '123'], 'food_components', 'mounted Cartesian peeler; fixed potato core'),
    126: ('components_food.py', ['--clip', '126'], 'food_components', 'mounted Cartesian peeler; fixed cucumber core'),
    128: ('components_food.py', ['--clip', '128'], 'food_components', 'mounted Cartesian peeler; fixed potato core'),
    130: ('components_food.py', ['--clip', '130'], 'food_components', 'mounted Cartesian slicer; authored bread sorting board'),
    131: ('components_food.py', ['--clip', '131'], 'food_components', 'mounted Cartesian peeler; fixed cucumber core'),
    133: ('components_food.py', ['--clip', '133'], 'food_components', 'mounted Cartesian peeler; fixed potato core'),
    135: ('components_food.py', ['--clip', '135'], 'food_components', 'mounted Cartesian slicer; authored bread sorting board'),
    161: ('components_food.py', ['--clip', '161'], 'food_components', 'mounted Cartesian peeler; fixed cucumber core'),
    164: ('components_food.py', ['--clip', '164'], 'food_components', 'mounted Cartesian tool robot'),
    165: ('components_food.py', ['--clip', '165'], 'food_components', 'mounted Cartesian slicer; authored bread sorting board'),
    168: ('components_food.py', ['--clip', '168'], 'food_components', 'mounted Cartesian peeler; fixed potato core'),
    169: ('components_food.py', ['--clip', '169'], 'food_components', 'mounted Cartesian tool robot'),
    170: ('components_food.py', ['--clip', '170'], 'food_components', 'mounted Cartesian slicer; authored bread sorting board'),
    171: ('components_food.py', ['--clip', '171'], 'food_components', 'mounted Cartesian peeler; fixed cucumber core'),
    173: ('components_food.py', ['--clip', '173'], 'food_components', 'mounted Cartesian peeler; fixed potato core'),
    175: ('components_food.py', ['--clip', '175'], 'food_components', 'mounted Cartesian slicer; authored bread sorting board'),
    181: ('components_food.py', ['--clip', '181'], 'food_components', 'mounted Cartesian peeler; fixed cucumber core'),
    183: ('components_food.py', ['--clip', '183'], 'food_components', 'mounted Cartesian peeler; fixed potato core'),
    127: ('components_food.py', ['--clip', '127', '--max-decisions', '32'], 'food_components', 'mounted Cartesian tool robot'),
    118: ('components_spread_clean.py', ['--clip', '118'], 'material_components', 'explicit tool mount; declared material proxy'),
    148: ('components_spread_clean.py', ['--clip', '148'], 'material_components', 'explicit tool mount; loose dry residue proxy'),
    649: ('components_hands.py', ['--number', '649'], 'thumb_up', 'fixed-wrist articulated Sharpa Wave hand'),
    651: ('components_hands.py', ['--number', '651'], 'thumb_up', 'same fixed-wrist hand fixture as 649'),
    685: ('components_hands_nail.py', [], 'nail_proxy', 'joint-driven cutter and breakable nail proxy'),
}
COMPONENTS.update({n:('components_spread_clean.py',['--clip',str(n)]+(['--spread-confinement','--spread-cross-axis','--spread-clearance-m','0.0055'] if n in SPREAD_CLIPS else []),'material_components','explicit mounted tool; authored material proxy') for n in NEW_MATERIAL_CLIPS})
COMPONENTS.update({n: ('components_articulated.py', ['--clip', str(n)], 'articulated_components',
                      'authored articulated furniture; Cartesian contact tool') for n in ARTICULATED_IDS})
COMPONENTS.update({n: ('components_remaining.py', ['--clip', str(n)], 'contact_components',
                      'authored contact/material fixture; measured task-specific quantities') for n in CONTACT_IDS})
RESOURCES = ['data', 'motion_player', 'success_check', 'persona_robot_bench', 'supply_rack', 'manifests']
COMPONENTS.update({n:('components_inventory.py',['--clip',str(n)],'inventory_components','Cartesian parallel-jaw authored fixture; original inventory counts') for n in INVENTORY_CLIPS})
COMPONENTS.update({n:('components_tap.py',['--clip',str(n),'--max-decisions','4'],'tap_components','Cartesian contact-driven passive valve; no source-motion or fluid reconstruction') for n in TAP_CLIPS})
COMPONENTS.update({n:('components_jar_cycle.py',['--clip',str(n),'--max-decisions','4'],'jar_cycle_components','Authored full open-recap cycle; clamped jar, contact jaws, compliant thread; source endpoint not certified') for n in JAR_CYCLE_CLIPS})


# Disjoint B05 additions are available by ID. Shared historical IDs keep the
# reviewed pilot implementation; callers opt into B05 explicitly.
LEGACY_COMPONENTS = dict(COMPONENTS)
B05_COMPONENTS = b05_routes()
B05_DEFAULT_IDS = tuple(sorted(set(B05_COMPONENTS) - set(LEGACY_COMPONENTS)))
COMPONENTS.update({number: B05_COMPONENTS[number] for number in B05_DEFAULT_IDS})


def component_route(number, implementation=None):
    if implementation not in (None, 'legacy', 'b05'):
        raise ValueError('Unknown component implementation')
    version = 'b05' if implementation == 'b05' or (implementation is None and number in B05_DEFAULT_IDS) else 'legacy'
    catalog = B05_COMPONENTS if version == 'b05' else LEGACY_COMPONENTS
    if number not in catalog:
        raise ValueError(f'Unknown component task {number} for implementation {version}')
    return catalog[number], version


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_component(number, destination, persona=None, embodiment=None, root=ROOT, hand_asset=None, slice_dual_tool=False, spread_profile=None, request_budget=None, implementation=None):
    (driver, extra, key, scope), selected_implementation = component_route(number, implementation)
    material_variant = number in (B05_MATERIAL_IDS if selected_implementation == 'b05' else MATERIAL_GROUPS)
    if request_budget is not None and (number not in JAR_CYCLE_CLIPS or type(request_budget) is not int or not 1<=request_budget<=4):
        raise ValueError('Request budget applies only to jar cycles and must be an integer from 1 to 4')
    if number in TASK_ONLY_IDS and persona is not None:
        raise ValueError(f'Clip {number} has no persona checker; omit --persona and report N/A')
    if persona is None and number not in TASK_ONLY_IDS:
        persona = 'A'
    if number not in TASK_ONLY_IDS and persona not in ('A', 'B'):
        raise ValueError('Persona must be A or B')
    if slice_dual_tool and number != 122:
        raise ValueError('Dual cutting/separation tool is scoped to clip 122')
    if material_variant and embodiment not in ('fixture', 'g1'):
        raise ValueError('Explicit --embodiment fixture or g1 is required for this material variant')
    if not material_variant and embodiment is not None:
        raise ValueError('Embodiment override does not apply to this task')
    if spread_profile is not None:
        if selected_implementation == 'b05':
            raise ValueError('B03 spreading profiles cannot be mixed with B05 material physics')
        if spread_profile not in PROFILES or number not in PROFILE_CLIPS or embodiment!='fixture':
            raise ValueError('Spreading profile requires a supported B03 clip and Cartesian fixture')
        validate_spread_sources(root)
    if hand_asset is not None and number not in (649, 651):
        raise ValueError('Hand asset applies only to gesture clips649/651')
    root = Path(root).resolve(); destination = Path(destination).resolve()
    resources = [name for name in RESOURCES if name != 'data' or (root/name).is_dir()]
    for name in resources:
        if not (root/name).is_dir():
            raise FileNotFoundError(root/name)
    asset = resolve_hand_asset(hand_asset, root=root) if number in (649, 651) else None
    if spread_profile:
        extra=['--clip',str(number),*profile_args(spread_profile)]
        scope='Cartesian mounted blade; authored adhesive-particle spreading proxy'
    if not (root/'scripts'/driver).is_file():
        raise FileNotFoundError(root/'scripts'/driver)
    sample = next(x for x in json.loads((root/'motion_player/index.json').read_text())['samples'] if x['number']==number)
    source_context = prepare_context(root, number) if driver in SOURCE_CONTEXT_DRIVERS else None
    destination.mkdir(parents=True, exist_ok=False)
    for name in resources:
        frozen_inputs = source_context['input_sha256'] if source_context else {}
        if any(relative.startswith(name+'/') for relative in frozen_inputs):
            (destination/name).mkdir()
            for child in (root/name).iterdir():
                target = destination/name/child.name
                relative = str(target.relative_to(destination)).replace('\\', '/')
                if relative in frozen_inputs:
                    shutil.copy2(child, target)
                    if sha(target) != frozen_inputs[relative]:
                        raise ValueError('Source metadata changed during preparation: '+relative)
                else:
                    target.symlink_to(os.path.relpath(child,target.parent),target_is_directory=child.is_dir())
        else:
            (destination/name).symlink_to(os.path.relpath(root/name,destination),target_is_directory=True)
    scripts=destination/'scripts';scripts.mkdir()
    for path in sorted((root/'scripts').glob('*.py')):
        shutil.copy2(path,scripts/path.name)
    if source_context is not None:
        sample = next(x for x in json.loads((destination/'motion_player/index.json').read_text())['samples'] if x['number']==number)
    args=['scripts/'+driver,*extra,'--mode','astra','--out','evidence','--planner-spool','spool']
    if persona is not None:args+=['--persona',persona]
    if embodiment is not None:args+=['--embodiment',embodiment]
    if asset is not None:args+=['--hand-asset',str(asset)]
    if slice_dual_tool:
        args+=['--slice-dual-tool']
        scope='mounted Cartesian cutter and separate fixed thin blade; both colliders remain present'
    manifest=dict(schema_version=1,clip_id=number,task_key=f'v2d_clip{number}_{key}',
                  status='PREPARED_NOT_EXECUTED',source_sample=sample,persona=persona,
                  component_implementation=B05_VERSION if selected_implementation=='b05' else 'pilot_legacy',
                  persona_source='N/A_no_checker' if number in TASK_ONLY_IDS else 'designed_explicit_preference_not_inferred_human_trait',
                  embodiment=embodiment or scope,scope=scope,
                  original_source_scene_reconstruction=False,
                  model='gpt-6-astra',reasoning_effort='medium',
                  termination_contract='measured_task_and_designed_persona_v1' if number in (104, 121, 122, 123, 126, 128, 130, 131, 133, 135, 161, 164, 165, 168, 169, 170, 171, 173, 175, 181, 183) else 'measured_task_and_designed_persona_v1' if number in (*NEW_MATERIAL_CLIPS,*INVENTORY_CLIPS) else 'model_done_or_budget',
                  simulation_command=['python',*args],
                  broker_command=['python','scripts/astra_broker.py','--host','local','--remote-spool','spool',
                                  '--work','inference','--reasoning-effort','medium','--workers','1',
                                  '--task-filter',f'v2d_clip{number}_{key}','--prompt-policy','v1',
                                  '--max-requests',str(12 if number in (*NEW_MATERIAL_CLIPS,*INVENTORY_CLIPS,*ARTICULATED_IDS) else 32 if number == 127 else 15 if number in (104, 121, 123, 126, 128, 130, 131, 133, 135, 161, 164, 165, 168, 169, 170, 171, 173, 175, 181, 183) else 20),'--drain-file','broker.drain'],
                  resources=resources,
                  external_assets=({'right_sharpa_wave': {'path':str(asset),'entrypoint_sha256':sha(asset),
                      'scope':'External converted USD; keep referenced payloads/textures. Entry hash is not a dependency-closure hash.'}} if asset is not None else {}),
                  source_files={str(p.relative_to(destination)):sha(p) for p in scripts.glob('*.py')},
                  source_index_sha256=sha(root/'motion_player/index.json'),
                  base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
                  working_tree_patch_sha256=hashlib.sha256(subprocess.check_output(['git','diff','--binary'],cwd=root)).hexdigest(),
                  notes=['Source scripts are frozen in this job. Resource symlinks are input-only.',
                         'Keep generated evidence, raw media and model credentials out of Git and the public web root.',
                         'Use the shared Isaac lock and configured local driver wrapper; GPU index is environment-specific.',
                         'Only schema-validated returned model actions execute; no reference fallback.'])
    if selected_implementation == 'b05':
        manifest['notes'].append('Explicit B05 implementation: preserves delivered physics; historical PASS does not certify this new frozen job. Source persona remains N/A.')
        manifest['termination_contract'] = 'model_done_or_budget'
        if number in B05_FOOD_CLIPS:
            params = B05_FOOD_GROUPS[B05_FOOD_CLIPS[number][0]]
            manifest['broker_command'][manifest['broker_command'].index('--max-requests')+1] = str(params['max_requests'])
            if B05_FOOD_CLIPS[number][0].startswith('peel_'):
                manifest.update(strip_core_collision=bool(params.get('strip_core_collision')),
                                core_radius=params.get('core_radius'), clamp_size=params.get('clamp_size'))
        elif number in B05_MATERIAL_IDS:
            manifest['broker_command'][manifest['broker_command'].index('--max-requests')+1] = '12'
    if slice_dual_tool:
        manifest['controller_options']={'slice_dual_tool':True}
        manifest['notes'].append('Clip 122 dual-tool variant: physical validation is required for this geometry; preparation is not a passing trial.')
    if spread_profile:
        manifest.setdefault('controller_options',{})['spread_profile']=spread_profile
        manifest['notes'].append('Spreading profile supplies scene/tool/material parameters only; no reference trajectory or stroke order. Source rheology, motion and persona remain unvalidated.')
    if source_context is not None:
        context_path = destination/'source_user.json'
        context_path.write_text(json.dumps(source_context,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        manifest['source_context'] = dict(version=SOURCE_CONTEXT_VERSION,sha256=sha(context_path),
            source_persona_evaluation='N/A')
        manifest['source_files'].update(source_context['input_sha256'])
        manifest['source_files']['source_user.json'] = sha(context_path)
        manifest['notes'].append('Source-user bundle, motion index and selected dataset manifest are frozen and hash-checked. Other resource symlinks are not immutable snapshots.')
    if number in (*TAP_CLIPS,*JAR_CYCLE_CLIPS):
        manifest['broker_command'][manifest['broker_command'].index('--max-requests')+1]='4'
        manifest['termination_contract']='measured_task_and_designed_persona_v1'
    if request_budget is not None:
        manifest['broker_command'][manifest['broker_command'].index('--max-requests')+1]=str(request_budget)
        manifest['simulation_command'][manifest['simulation_command'].index('--max-decisions')+1]=str(request_budget)
        manifest['model_request_budget']=request_budget
    if number in TASK_ONLY_IDS:
        (destination/'source_sample.json').write_text(json.dumps(sample,indent=2)+'\n')
        original=root/'success_check/configs/task_configs'/sample['dataset']/(sample['sample_id']+'.json')
        config,origin=task_config(number,root)
        if original.exists():shutil.copy2(original,destination/'task_config.json')
        else:(destination/'task_config.json').write_text(json.dumps(config,indent=2)+'\n')
        manifest['criteria_origin']=origin
        for name in ['source_sample.json','task_config.json']:
            manifest['source_files'][name]=sha(destination/name)
    (destination/'prepared.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip',type=int,choices=sorted(COMPONENTS),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--persona',choices=['A','B'],help='Defaults to A for existing persona tasks; omit for task-only B01 clips (N/A)')
    p.add_argument('--embodiment',choices=['fixture','g1'])
    p.add_argument('--hand-asset',type=Path,help='Converted right Sharpa Wave USD for649/651; alternatively PERSONA_SHARPA_USD')
    p.add_argument('--slice-dual-tool',action='store_true',help='Clip 122: freeze the optional fixed cutter/separator geometry')
    p.add_argument('--spread-profile',choices=PROFILES,help='Freeze the reviewed Cartesian spreading configuration for B03 clips')
    p.add_argument('--implementation',choices=['legacy','b05'],help='Explicit implementation; existing clip defaults stay unchanged')
    a=p.parse_args()
    result=prepare_component(a.clip,a.out,a.persona,a.embodiment,hand_asset=a.hand_asset,slice_dual_tool=a.slice_dual_tool,spread_profile=a.spread_profile,implementation=a.implementation)
    print(json.dumps({k:result[k] for k in ['status','clip_id','task_key','simulation_command','broker_command']},indent=2))


if __name__=='__main__':main()
