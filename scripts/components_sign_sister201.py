"""Isolated zero-model SISTER201 controls over unchanged native sign skills."""
import sys

import components_sign_humanoid as native
from sign_sister201 import FAMILY, measurements, score, validate_contract

MODES = ('positive', 'no_action', 'wrong_action')
ORIENTATIONS = {'sister_fingers_up_toward_chin': ((-.6427876096865393, 0., .766044443118978),
                                                (-.7198463103929542, .3420201433256687, -.6040227735550536))}
LOCATIONS = {'sister_prechin': (.205, .01, -.03)}


def controls():
    a = native.action
    shape = [a('fold', f) for f in ('ring', 'little')] + [a('extend', f) for f in ('index', 'middle')]
    shape += [a('spread', target='together'), a('thumb', target='across_fingers')]
    contact = [a('place_hand', 'neutral_space_chin_height', 'sister_fingers_up_toward_chin', 2.),
               a('place_hand', 'sister_prechin', 'sister_fingers_up_toward_chin', 2.),
               a('touch', 'chin', 'index_tip', 1.), a('hold', duration=.6), a('release', duration=.6)]
    end = [a('hold', duration=1.), a('done')]
    return dict(positive=shape + contact + [a('move', 'up', 'large', 1.)] + end,
                no_action=[a('done')],
                wrong_action=shape + contact + [a('fold', 'index'), a('move', 'up', 'large', 1.)] + end)


class SisterEnvironment(native.SignHumanoidEnvironment):
    def __init__(self, names, read_joints, advance, sample, spec, model, contract, out, hz):
        validate_contract(contract)
        super().__init__(names, read_joints, advance, sample, spec, model, contract, out, hz)
        self.controls = controls()


def install():
    native.CONTACT_FAMILIES = (*native.CONTACT_FAMILIES, FAMILY)
    native.FACE_FAMILIES = (*native.FACE_FAMILIES, FAMILY)
    native.FACE_LOCATIONS[FAMILY] = LOCATIONS
    native.FACE_ORIENTATIONS[FAMILY] = ORIENTATIONS
    native.CONTROLS = {**native.CONTROLS, **controls()}
    native.SignHumanoidEnvironment = SisterEnvironment
    native.measurements, native.score = measurements, score


def main():
    if '--help' not in sys.argv and ('--mode' not in sys.argv or sys.argv[sys.argv.index('--mode') + 1] not in MODES):
        raise ValueError('Only prospectively declared SISTER201 development controls are admitted')
    install()
    return native.main()


if __name__ == '__main__':
    raise SystemExit(main())
