"""Explicit source bindings for authored material tasks; no source-fidelity claim."""
from pathlib import Path
import json

MATERIAL_GROUPS = {118:'spread_jelly',138:'spread_almond_butter',139:'spread_jelly',
    142:'spread_almond_butter',143:'spread_jelly',147:'clean_plate_towel',
    148:'clean_pan_towel',149:'clean_pan_sponge',155:'spread_almond_butter',156:'spread_jelly',178:'spread_almond_butter',179:'spread_jelly'}
SPREAD_CLIPS=tuple(n for n,g in MATERIAL_GROUPS.items() if g.startswith('spread_'))
CLEAN_CLIPS=tuple(n for n,g in MATERIAL_GROUPS.items() if g.startswith('clean_'))
NEW_MATERIAL_CLIPS=(138,139,142,143,147,149,155,156,178,179)

def source_binding(root,number):
    if number not in MATERIAL_GROUPS:raise ValueError('Unsupported material clip')
    root=Path(root)
    sample=next(s for s in json.loads((root/'motion_player/index.json').read_text())['samples'] if s['number']==number)
    expected=MATERIAL_GROUPS[number]
    config_path=root/f"success_check/configs/task_configs/actionsense/{sample['sample_id']}.json"
    config=json.loads(config_path.read_text()) if config_path.exists() else None
    if number in SPREAD_CLIPS:
        if config is None or config['task_group_id']!=expected:raise ValueError('Source/checker family mismatch')
        if config['sample']['sample_id']!=sample['sample_id']:raise ValueError('Source/checker identity mismatch')
    return sample,config_path,config

def substance(number):
    if number not in SPREAD_CLIPS:raise ValueError('Not a spreading task')
    return MATERIAL_GROUPS[number].removeprefix('spread_')
