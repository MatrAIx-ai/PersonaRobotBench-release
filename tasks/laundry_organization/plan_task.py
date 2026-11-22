"""Preference-conditioned high-level plans; external grasp/motion control is required."""
import argparse
import json
from task_logic import CONFIG, PERSONAS, read_config

def plan(persona):
    preferences = PERSONAS[persona]['preferences']
    matched = next(key for key,value in PERSONAS.items() if value['preferences'] == preferences)
    targets = read_config('reference_goals.json')[matched]
    actions = []
    for name,target in targets.items():
        storage = preferences.get(name+'_storage')
        if storage == 'drawer':
            actions.append({'action':'fold_passive_panels_with_robot_contacts','object':name,
                            'fold_angles_rad':target['fold_angles_rad']})
        if storage == 'hanger':
            actions.append({'action':'hang_and_release','object':name,'support':'/World/Closet/Hanger',
                            'target_position_m':target['position'],'target_orientation_wxyz':target['orientation_wxyz']})
        else:
            placement = {'action':'pick_place_and_release','object':name,
                         'target_position_m':target['position'],'target_orientation_wxyz':target['orientation_wxyz']}
            if target.get('fold_angles_rad'):
                placement['example_fold_angles_rad'] = target['fold_angles_rad']
                placement['folding_required'] = storage == 'drawer'
            actions.append(placement)
    return {'instruction':CONFIG['instruction'],'preferences':preferences,
            'execution_status':'plan_only_requires_grasp_and_motion_controller','actions':actions}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--persona',choices=['A','B'],default='A')
    print(json.dumps(plan(parser.parse_args().persona),indent=2))
