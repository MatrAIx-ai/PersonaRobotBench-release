"""Explicit B01 authored-adapter registration; source repair is a separate status."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTICULATED = {
    'open_cupboard': [501, 502, 516, 524, 531],
    'close_cupboard': [503, 504, 511, 526, 541, 542],
    'open_drawer': [505, 506, 517, 525, 532],
    'open_fridge': [518, 519, 533, 534, 539],
    'close_fridge': [512, 513, 527, 528, 540, 543, 544],
}
ARTICULATED_IDS = sorted(n for ids in ARTICULATED.values() for n in ids)
CONTACT = {'take_plate': [509, 510, 520, 535], 'clean_plate': [146, 160], 'slice_bread': [195], 'pour_water':[145]}
CONTACT.update(turn_on_tap=[507,508,523,538],turn_off_tap=[521,522,536,537],dry_hand=[514,515,529,530])
CONTACT['spread_jelly']=[199]
CONTACT_IDS = sorted(n for ids in CONTACT.values() for n in ids)
TASK_ONLY_IDS = [140, *ARTICULATED_IDS, *CONTACT_IDS]


def task_group(number):
    if number == 140:return 'clear_board'
    return next(group for group, ids in {**ARTICULATED, **CONTACT}.items() if number in ids)


def registered_source(number, root=ROOT):
    if number not in TASK_ONLY_IDS:raise ValueError('Unregistered task-only ID')
    sample = next(s for s in json.loads((Path(root)/'motion_player/index.json').read_text())['samples'] if s['number'] == number)
    if number in ARTICULATED_IDS + CONTACT_IDS and sample['dataset'] == 'epic_kitchens' and sample['action'].replace(' ', '_').replace('-', '_') != task_group(number):
        raise ValueError('Registered action differs from published source identity')
    if number in (146,160) and (sample['dataset'] != 'actionsense' or sample['action'] != 'Clean a plate with a sponge'):
        raise ValueError('Plate cleaning source identity differs')
    if number == 195 and (sample['dataset'] != 'actionsense' or sample['action'] != 'Slice bread'):
        raise ValueError('Bread source identity differs')
    if number == 145 and (sample['dataset'] != 'actionsense' or sample['action'] != 'Pour water from a pitcher into a glass'):
        raise ValueError('Pouring source identity differs')
    if number == 199 and (sample['dataset'] != 'actionsense' or sample['action'] != 'Spread jelly on a bread slice'):
        raise ValueError('Spreading source identity differs')
    if number == 140 and (sample['dataset'], sample['sample_id'], sample['user_id']) != ('actionsense', 'S02_split2_label016', 'S02'):
        raise ValueError('Board source identity differs')
    return sample


def component_key(number):
    return f'v2d_clip{number}_' + ('board_components' if number == 140 else 'contact_components' if number in CONTACT_IDS else 'articulated_components')


def task_config(number, root=ROOT):
    """Original criteria where available; explicitly proposed criteria otherwise."""
    root=Path(root);sample=registered_source(number,root)
    path=root/'success_check/configs/task_configs'/sample['dataset']/(sample['sample_id']+'.json')
    if path.exists():return json.loads(path.read_text()),'ORIGINAL_SAMPLE_CONFIG'
    if number not in (146,160):raise FileNotFoundError(path)
    from components_spread_clean_metrics import CLEAN
    return dict(schema_version='b01_authored_cleaning_v1',sample={k:sample[k] for k in ['dataset','sample_id']},
                task_group_id='clean_plate',criteria_status='PROPOSED_REVIEW_REQUIRED',
                description='Rigid sponge-pad removes conserved loose dry residue from a fixed plate; no wet-film or cloth claim',
                thresholds=dict(CLEAN)), 'PROPOSED_AUTHORED_CRITERIA'
