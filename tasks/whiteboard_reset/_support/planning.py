"""Preference-conditioned plans, never executable robot actions or evidence."""
import argparse
import importlib
import json


def make_plan(folder, persona):
    logic = importlib.import_module(folder + '.task_logic')
    profile = logic.PERSONAS[persona]
    arrangement = logic.CONFIG.get('arrangements', {}).get(persona)
    actions = [{'action': 'preserve', 'regions': ['header', arrangement]}]
    actions += [{'action': 'erase_by_contact', 'region': name} for name in logic.CONFIG['mark_cells']
                if name not in ('header', arrangement)]
    actions += [{'action': 'return_eraser', 'destination': 'holder'}]
    return {'instruction': logic.CONFIG['instruction'], 'persona': persona,
            'preferences': profile['preferences'], 'preference_text': profile['preference_text'],
            'execution_status': 'plan_only_requires_grasp_and_motion_controller', 'actions': actions}


def cli(folder):
    logic = importlib.import_module(folder + '.task_logic')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--persona', choices=list(logic.PERSONAS), default='A')
    print(json.dumps(make_plan(folder, parser.parse_args().persona), indent=2))
