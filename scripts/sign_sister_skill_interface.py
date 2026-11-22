"""Expose existing body-contact skills for the explicit SISTER manual contract.

This changes the planner vocabulary only. Native execution, motion planning,
contact guards, source bindings, scoring and action budgets are untouched.
"""
FAMILY = 'sister201_paired_fingers_chin_then_rise'


def expose_body_contact(native, contract):
    if contract.get('family') != FAMILY or contract.get('hands') != 'two':
        raise ValueError('Body-contact skill exposure requires the explicit two-hand SISTER manual contract')
    if FAMILY not in native.CONTACT_FAMILIES:
        raise ValueError('SISTER contact execution must be installed before exposing its skills')
    # Native touch/release are deliberately not SIDED_SKILLS: the existing
    # executor always operates the right hand, independent of hand selection.
    # Describe that actual behavior rather than introducing new mechanics.
    if any(name in native.SIDED_SKILLS for name in ('touch', 'release')):
        raise ValueError('Native body-contact hand-selection semantics changed')
    native.TWO_HAND_SKILLS = {
        **native.TWO_HAND_SKILLS,
        **{name: native.CONTACT_SKILLS[name] +
           ' This body-contact primitive operates the right hand only, regardless of the hands selection; the left hand stays still.'
           for name in ('touch', 'release')},
    }
