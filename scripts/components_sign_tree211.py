"""Isolated TREE211 source-manual development driver over native sign skills.

The original native producer and legacy TREE checker remain byte-identical.
This wrapper extends only its own process. Model execution is not admitted.
"""
import sys

import components_sign_humanoid as native
from sign_tree211 import FAMILY, measurements, score, validate_contract

LOCATIONS = {'tree_upper': (.24, -.14, .14), 'tree_lower_across': (.21, .06, -.15)}
MODES = ('positive', 'no_action', 'wrong_handshape_s', 'palms_down', 'right_hand_only')


def controls():
    action = native.action
    upper = lambda shape='5', palm='palm_forward': [action('hands', 'left'), action('handshape', shape, duration=1.),
                                                   action('place_hand', 'tree_upper', palm, 2.)]
    lower = [action('hands', 'right'), action('handshape', 'B', duration=1.),
             action('place_hand', 'tree_lower_across', 'fingers_across_palm_down', 2.)]
    hold = [action('hold', duration=1.), action('done')]
    return {'positive': upper() + lower + hold,
            'no_action': [action('done')],
            'wrong_handshape_s': upper('S') + lower + hold,
            'palms_down': upper(palm='palm_down') + lower + hold,
            'right_hand_only': lower + hold}


class TreeEnvironment(native.SignHumanoidEnvironment):
    def __init__(self, names, read_joints, advance, sample, spec, model, contract, out, hz):
        validate_contract(contract)
        super().__init__(names, read_joints, advance, sample, spec, model, contract, out, hz)
        self.controls = controls()
        self.locations = {**self.locations, **LOCATIONS}


def install():
    native.CONTACT_FAMILIES = (*native.CONTACT_FAMILIES, FAMILY)
    native.FACE_FAMILIES = (*native.FACE_FAMILIES, FAMILY)
    native.FACE_LOCATIONS[FAMILY] = LOCATIONS
    native.FACE_ORIENTATIONS[FAMILY] = {}
    native.CONTROLS = {**native.CONTROLS, **controls()}
    native.SignHumanoidEnvironment = TreeEnvironment
    native.measurements = measurements
    native.score = score


def main():
    if '--help' not in sys.argv and ('--mode' not in sys.argv or sys.argv[sys.argv.index('--mode') + 1] not in MODES):
        raise ValueError('Only prospectively declared TREE211 development controls are admitted')
    install()
    return native.main()


if __name__ == '__main__':
    raise SystemExit(main())
