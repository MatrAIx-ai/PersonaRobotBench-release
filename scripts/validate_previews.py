"""Verify actual Isaac Sim captures and their derived comparison/overview images."""
import hashlib
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
BASE_TASKS=('shared_desk','glass_organization','lift_table','travel_packing','coffee_station',
            'kitchen_organization','shoe_storage','laundry_organization','dining_table','bedside_table','mug_handover','living_room')

import sys
sys.path.insert(0,str(ROOT))
from scripts.task_registry import FOLDERS as NEW_TASKS
from scripts.repository_paths import repository_path

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def validate():
    checks={};captures=0;comparisons=0;renderers=set()
    def check(name,ok):
        checks[name]=bool(ok)
        if not ok:raise AssertionError(name)
    for folder in BASE_TASKS+tuple(NEW_TASKS):
        manifest=json.loads((ROOT / "tasks" / folder/'previews/isaac_capture_manifest.json').read_text())
        personas=tuple(json.loads((ROOT / "tasks" / folder/'config/personas.json').read_text()))
        for layout in ('initial',*personas):
            record=manifest['captures'][layout]
            check(folder+'_'+layout+'_source',digest(repository_path(record['scene'], ROOT))==record['scene_sha256'])
            check(folder+'_'+layout+'_image',digest(repository_path(record['image'], ROOT))==record['image_sha256'])
            renderers.add(record['renderer'])
            captures+=1
        record=manifest['comparison']
        check(folder+'_comparison',digest(repository_path(record['image'], ROOT))==record['image_sha256'])
        comparisons+=1
    overview=json.loads((ROOT/'previews/all_tasks_manifest.json').read_text())
    check('overview_image',digest(ROOT/overview['image'])==overview['image_sha256'])
    check('overview_has_all_frames',len(overview['sources'])==len(BASE_TASKS)*3)
    for source in overview['sources']:
        check('overview_source_'+source['task']+'_'+source['layout'],digest(repository_path(source['image'], ROOT))==source['sha256'])
    readme=(ROOT/'README.md').read_text()
    # Current furnished views are verified by publish_hd_previews.validate().
    # The old 12-room images remain historical artifacts: their source scenes
    # have since received new materials/cameras, so do not imply they are current.
    overview_path='home_backgrounds/previews/4k/overview.jpg'
    embedded = re.findall(r'!\[[^]]*\]\(([^)]+)\)',readme)
    check('current_root_preview_embedded_once',embedded.count(overview_path)==1)
    check('embedded_preview_links_resolve',all((ROOT / path).is_file() for path in embedded))
    check('current_home_overview_link_valid',(ROOT/overview_path).is_file())
    check('current_home_gallery_link_valid','](home_backgrounds/previews/4k/README.md)' in readme and (ROOT/'home_backgrounds/previews/4k/README.md').is_file())
    check('historical_home_overview_retained',(ROOT/'home_backgrounds/previews/all_tasks_home.png').is_file())
    check('historical_home_initial_sheet_retained',(ROOT/'home_backgrounds/previews/all_twelve_home_contact_sheet.png').is_file())
    check('persona_comparison_link_valid','](previews/all_tasks.png)' in readme and (ROOT/'previews/all_tasks.png').is_file())
    new_overview=json.loads((ROOT/'previews/new_tasks_manifest.json').read_text())
    check('new_tasks_overview_image',digest(ROOT/new_overview['image'])==new_overview['image_sha256'])
    expected_new_frames=sum(1+len(json.loads((ROOT / "tasks" / folder/'config/personas.json').read_text())) for folder in NEW_TASKS)
    check('new_tasks_overview_has_all_frames',len(new_overview['sources'])==expected_new_frames)
    for source in new_overview['sources']:
        check('new_overview_source_'+source['task']+'_'+source['layout'],digest(repository_path(source['image'], ROOT))==source['sha256'])
    check('new_tasks_overview_link_valid','](previews/new_tasks.png)' in readme)
    report={'captured_frames':captures,'comparison_sheets':comparisons,'overview_sheets':2,
            'renderers':sorted(renderers),'verified_hashes':len(checks),'checks':checks}
    (ROOT/'validation/isaac_preview_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'Preview validation passed: {captures} captures, {comparisons} comparisons, two overviews.')
    return report

if __name__=='__main__':validate()
