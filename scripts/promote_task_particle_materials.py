"""Use tested PBD variants as the three default material scenes.

Requires matching measured particle motion and no-action containment. This
promotes material resource readiness only, never successful task execution.
"""
import hashlib
import json
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
base=ROOT/'motion_player/task_models'
report=json.loads((ROOT/'outputs/task_models62/material_validation.json').read_text())
assert report['status']=='PASS'
rows={r['task_group']:r for r in report['groups']}
index=json.loads((base/'index.json').read_text())
for group in ['pour_water','spread_almond_butter','spread_jelly']:
    folder=base/'groups'/group
    variant=folder/'material_initial.usda'
    row=rows[group]
    assert row['status']=='PASS' and row['particles']['containment_fraction']>.98 and row['particles']['max_motion_m']>1e-5
    digest=hashlib.sha256(variant.read_bytes()).hexdigest()
    assert digest==row['scene_sha256']
    shutil.copyfile(folder/'initial.usda',folder/'rigid_only_initial.usda')
    shutil.copyfile(folder/'scene.json',folder/'rigid_only_scene.json')
    shutil.copyfile(variant,folder/'initial.usda')
    spec=json.loads((folder/'material_scene.json').read_text())
    spec['initial_usd_sha256']=digest
    spec['scene_revision']='procedural_task_props_v3_PBD_material'
    spec['resource_validation']='PBD moves and >98% remains inside the source vessel in a no-action test'
    (folder/'scene.json').write_text(json.dumps(spec,indent=2)+'\n')
    for item in index['samples']:
        if item['task_group']!=group:continue
        item['initial_usd_sha256']=digest
        clip=base/'clips'/f"{item['number']:03d}"/'scene.json'
        clip.write_text(json.dumps(item,indent=2)+'\n')
    print('PBD_DEFAULT',group,row['particles']['containment_fraction'],flush=True)
(base/'index.json').write_text(json.dumps(index,indent=2)+'\n')
