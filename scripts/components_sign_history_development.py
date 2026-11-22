"""Register one explicitly rebound authored HEAVY control; keep source identity intact.

The four qualified native physics/checker modules remain unchanged. This wrapper
adds only the exact prospective authored action list retained under its original
control identity, separately bound to a fresh253/293 control contract.
"""
import copy
import json
from pathlib import Path
import sys

import components_sign_humanoid as native
from components_sign_run import sha


def install(job):
    job = Path(job)
    manifest = json.loads((job / 'prepared.json').read_text())
    recipe_path = job / 'history_control_recipe.json'
    if sha(recipe_path) != manifest['frozen_source_hashes']['history_control_recipe.json']:
        raise ValueError('Authored control recipe changed')
    recipe = json.loads(recipe_path.read_text())
    target = recipe['target_clip']
    if (recipe['origin_clip'], recipe['mode']) != {
        253: (214, 'history_amplitude_repeated_lowering'),
        293: (294, 'history_amplitude_wide_lowering')}.get(target):
        raise ValueError('Unknown exact-source authored control binding')
    if manifest['clip_id'] != target or manifest['mode'] not in ('positive', 'no_action', recipe['mode']):
        raise ValueError('Development control wrapper does not admit model execution or other sources')
    for name, digest in manifest['reused_control_runtime']['pin']['modules'].items():
        if sha(job / 'scripts' / name) != digest:
            raise ValueError('Qualified native mechanics changed')
    original_environment = native.SignHumanoidEnvironment

    class DevelopmentControlEnvironment(original_environment):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            criterion = self.contract.get('source_persona_candidate', {}).get('criterion', {})
            if (criterion.get('clip_id') != target or self.contract['source_condition'] != recipe['target_source_condition']
                    or self.contract.get('family') != 'two_hand_lower'):
                raise ValueError('Authored recipe cannot replace the target source/task contract')
            self.controls = {**self.controls, recipe['mode']: copy.deepcopy(recipe['authored_actions'])}

    native.SignHumanoidEnvironment = DevelopmentControlEnvironment
    return recipe


def main():
    install(Path(__file__).resolve().parents[1])
    return native.main()


if __name__ == '__main__':
    raise SystemExit(main())
