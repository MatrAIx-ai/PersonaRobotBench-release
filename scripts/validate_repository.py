"""Check legacy task evidence, all furnished layers, and publication integrity.

Document/expansion task semantics have their own validators. This check opens
every furnished task layout without claiming new robot execution.
"""
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import shutil
from validate_previews import validate as validate_previews
from pxr import Usd, UsdPhysics

ROOT=Path(__file__).resolve().parent.parent
HOME=ROOT/'home_backgrounds'
sys.path.insert(0,str(ROOT))
from scripts.task_registry import FOLDERS as NEW_TASKS
from home_backgrounds.task_scope import BACKGROUND_EXCLUSIONS, BACKGROUND_TASKS
from home_backgrounds.publish_hd_previews import validate as validate_hd_previews
TASKS=('shared_desk','glass_organization','lift_table','travel_packing','coffee_station','kitchen_organization','shoe_storage','laundry_organization',
       'dining_table','bedside_table','mug_handover','living_room')
HISTORICAL_HOME_TASKS=TASKS
TASKS=TASKS+("beverage_selection",)
# Local pilot data, external pipelines and model/tool caches are not published
# task assets. Prune these before walking or copying: data can be a large symlink.
GENERATED_DIRS={'.git','.runtime','.isaacsim-tools','.tools','__pycache__',
                'installation_logs','outputs','tmp','data','external',
                'checkpoints','weights','logs','.pytest_cache'}

def excluded_name(name):
    return name in GENERATED_DIRS or name.startswith('.venv') or name.endswith('.egg-info')

def publishable_files(root):
    for current,dirs,files in os.walk(root,followlinks=False):
        dirs[:]=[name for name in dirs if not excluded_name(name)]
        # Include unexpected directory symlinks so the existing no-symlink check
        # rejects them, but never descend into their external targets.
        for name in dirs[:]:
            path=Path(current)/name
            if path.is_symlink():
                yield path
                dirs.remove(name)
        for name in files:
            if not excluded_name(name):
                yield Path(current)/name

def main():
    checks={}
    def check(name,condition):
        checks[name]=bool(condition)
        if not condition:
            raise AssertionError(name)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
    counts={}
    for folder in TASKS+tuple(NEW_TASKS):
        path=ROOT / "tasks" / folder
        subprocess.run([sys.executable,str(path/'validate.py')],cwd=path,env=env,check=True)
        validation=json.loads((path/'validation_report.json').read_text())
        check(folder+'_task_validator_passed',all(validation['checks'].values()))
        counts[folder]=validation['passed']
        check(folder+'_license_retained',(path/'assets/vendor/LICENSE.unitree').is_file() and (path/'THIRD_PARTY_NOTICES.md').is_file())
        manifest=json.loads((path/'assets/vendor/provenance.json').read_text())
        for item in manifest['files']:
            check(folder+'_vendor_'+Path(item['path']).name,hashlib.sha256((path/item['path']).read_bytes()).hexdigest()==item['sha256'])
        for file in path.glob('scenes/*.usda'):
            text=file.read_text()
            check(folder+'_'+file.name+'_portable_references',all(not ref.startswith(('/', 'http:', 'https:', 'omniverse:')) and not re.match(r'^[A-Za-z]:',ref) for ref in re.findall(r'@([^@]+)@',text)))
    for folder in NEW_TASKS:
        path=ROOT / "tasks" / folder
        runtime=json.loads((path/'runtime_report.json').read_text())
        personas=json.loads((path/'config/personas.json').read_text())
        check(folder+'_runtime_goal_fixtures_pass',all(runtime['direct_goal_fixtures'][p]['success_after_settling'] for p in personas))
        check(folder+'_runtime_initial_not_success',not runtime['initial_action_smoke']['initial_task_success'])
        realism=json.loads((path/'assets/realism.json').read_text())
        for item in realism['items']:
            check(folder+'_asset_'+item['key'],(path/'scenes'/item['asset']).is_file() and (path/'assets/GENERATED_ASSETS.json').is_file())
    check('all_isaac_previews_verified',validate_previews()['verified_hashes']>=100)
    # The new publication must match the current furnished scenes. It validates
    # all shared-background packages / configured layouts and their reviewed 4K images,
    # composed layers, textures, encoding, camera and renderer provenance.
    hd_report=validate_hd_previews()
    check('all_current_home_previews_verified',not hd_report['failed'] and hd_report['passed']>0)
    subprocess.run([sys.executable,str(HOME/'validate_backgrounds.py')],cwd=ROOT,env=env,check=True)
    background_report=json.loads((ROOT/'validation/home_backgrounds_report.json').read_text())
    check('all_current_home_backgrounds_verified',background_report['summary']['checks_failed']==0)
    check('all_current_home_packages_checked',background_report['summary']['selected_tasks']==len(BACKGROUND_TASKS))
    check('background_exclusions_recorded',background_report['background_exclusions']==BACKGROUND_EXCLUSIONS)
    expected_home_layouts=[(folder,layout) for _,_,folder in BACKGROUND_TASKS
                          for layout in ('initial',*json.loads((ROOT / "tasks" / folder/'config/personas.json').read_text()))]
    check('all_current_home_layouts_checked',background_report['summary']['layouts_checked']==len(expected_home_layouts))
    # Older PNGs remain historical render artifacts. Verify their images and
    # sheets, preserving the original recorded scene hashes as provenance;
    # those hashes must NOT be asserted to match the upgraded current scenes.
    home_manifest=json.loads((HOME/'previews/all_twelve_render_manifest.json').read_text())
    captures=home_manifest['captures']
    check('historical_home_capture_count',len(captures)==len(HISTORICAL_HOME_TASKS))
    for folder in HISTORICAL_HOME_TASKS:
        record=captures[folder]
        image=HOME/'previews'/record['image']
        check(folder+'_historical_home_image_hash',hashlib.sha256(image.read_bytes()).hexdigest()==record['image_sha256'])
    persona_manifest=json.loads((HOME/'previews/home_persona_capture_manifest.json').read_text())
    persona_captures=persona_manifest['captures']
    sheet_manifest=json.loads((HOME/'previews/home_persona_overview_manifest.json').read_text())
    comparisons=sheet_manifest['comparisons']
    overview=sheet_manifest['overview']
    check('historical_home_persona_task_count',len(persona_captures)==len(HISTORICAL_HOME_TASKS))
    check('historical_home_comparison_count',len(comparisons)==len(HISTORICAL_HOME_TASKS))
    for folder in HISTORICAL_HOME_TASKS:
        layouts=persona_captures[folder]
        check(folder+'_historical_home_three_layouts',set(layouts)=={'initial','A','B'})
        for layout in ('initial','A','B'):
            record=layouts[layout]
            check(folder+'_historical_home_'+layout+'_render_hash',
                  hashlib.sha256((HOME/'previews'/record['image']).read_bytes()).hexdigest()==record['image_sha256'])
        check(folder+'_historical_home_persona_renders_distinct',
              layouts['A']['image_sha256']!=layouts['B']['image_sha256'])
        comparison=comparisons[folder]
        check(folder+'_historical_home_comparison_hash',
              hashlib.sha256((HOME/'previews'/comparison['image']).read_bytes()).hexdigest()==comparison['image_sha256'])
    check('historical_home_overview_hash',
          hashlib.sha256((HOME/'previews'/overview['image']).read_bytes()).hexdigest()==overview['image_sha256'])
    check('historical_home_overview_has_36_frames',len(overview['sources'])==len(HISTORICAL_HOME_TASKS)*3)
    for source in overview['sources']:
        record=persona_captures[source['task']][source['layout']]
        check('historical_home_overview_'+source['task']+'_'+source['layout'],
              source['image']==record['image'] and source['sha256']==record['image_sha256'])
    for item in json.loads((HOME/'texture_sources.json').read_text()):
        check('home_texture_'+Path(item['file']).name,
              hashlib.md5((HOME/item['file']).read_bytes()).hexdigest()==item['md5'])
    # Validate a moved copy so missing parent-workspace dependencies cannot be hidden.
    with tempfile.TemporaryDirectory(prefix='persona_github_check_') as temp:
        moved=Path(temp)/'repository'
        shutil.copytree(ROOT,moved,symlinks=True,ignore=shutil.ignore_patterns(*GENERATED_DIRS,'.venv*','*.egg-info'))
        for folder in TASKS+tuple(NEW_TASKS):
            for scene in (moved / "tasks" / folder/'scenes').glob('*.usda'):
                stage=Usd.Stage.Open(str(scene))
                name=folder+'_'+scene.name
                check(name+'_relocated_composition',stage is not None and not stage.GetCompositionErrors())
                check(name+'_layers_inside_repository',all(not layer.realPath or Path(layer.realPath).resolve().is_relative_to(moved.resolve()) for layer in stage.GetUsedLayers()))
                if scene.stem.endswith('_g1') or scene.stem.startswith('goal_'):
                    robot=stage.GetPrimAtPath('/World/Robot')
                    check(name+'_relocated_43_joints',sum(p.IsA(UsdPhysics.RevoluteJoint) for p in Usd.PrimRange(robot))==43)
        home_stages=[moved/'home_backgrounds'/f'{folder}_home_{layout}.usda'
                     for folder,layout in expected_home_layouts]
        check('home_relocated_all_configured_layouts',len(home_stages)==len(expected_home_layouts) and all(p.is_file() for p in home_stages))
        for scene in home_stages:
            stage=Usd.Stage.Open(str(scene))
            name=scene.stem
            check(name+'_relocated_composition',stage is not None and not stage.GetCompositionErrors())
            check(name+'_layers_inside_repository',
                  all(not layer.realPath or Path(layer.realPath).resolve().is_relative_to(moved.resolve())
                      for layer in stage.GetUsedLayers()))
            robot=stage.GetPrimAtPath('/World/Robot')
            check(name+'_relocated_43_joints',
                  sum(p.IsA(UsdPhysics.RevoluteJoint) for p in Usd.PrimRange(robot))==43)
    files=list(publishable_files(ROOT))
    for p in files:
        check('no_symlink_'+p.relative_to(ROOT).as_posix(),not p.is_symlink())
    check('files_below_GitHub_100_MiB_limit',all(p.stat().st_size<=100*1024**2 for p in files))
    for name in ('README.md','PUBLISHING.md','.gitignore','.gitattributes','open_task.sh','run_task.sh','install_isaacsim.sh'):
        check('repository_'+name,(ROOT/name).is_file())
    ignore=(ROOT/'.gitignore').read_text().splitlines()
    check('runtime_installation_paths_ignored',all(pattern in ignore for pattern in ('.venv*/','.runtime/','.isaacsim-tools/','installation_logs/'))) 
    report={'passed':len(checks),'checks':checks,'task_offline_checks':counts,'task_offline_checks_total':sum(counts.values()),
            'background_packages':len(BACKGROUND_TASKS),'background_layouts':len(expected_home_layouts),
            'background_exclusions':BACKGROUND_EXCLUSIONS,
            'background_geometry_checks':background_report['summary']['checks_passed'],
            'background_publication_checks':hd_report['passed'],
            'historical_background_previews':'Image/sheet integrity only; recorded scene hashes describe the older captures, not current upgraded scenes.',
            'largest_file_bytes':max(p.stat().st_size for p in files),'scope':'Legacy task offline validators and recorded runtime evidence; current geometry, reviewed 4K publication and relocation checks for every furnished task layout. No new physics rollout. Document/expansion task semantics have separate validators.'}
    (ROOT/'validation').mkdir(exist_ok=True)
    (ROOT/'validation/repository_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'Repository passed {len(checks)} checks; task validators passed {sum(counts.values())} checks.')

if __name__=='__main__':
    main()
