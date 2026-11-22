"""Physical WLASL YES adapter: G1 torso and right arm with the mounted Sharpa hand.

Astra chooses bounded sign-component skills (place, handshape, thumb, wrist,
path move, hold); PhysX joint drives execute them. Only measured rigid-body
poses enter the checker. No source trajectory or reference motion is replayed.
"""
import argparse
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import traceback

import numpy as np
from scipy.spatial.transform import Rotation

from components_sign_humanoid_kinematics import PALM_SKIN, HandModel, forward, hand_frame, joint_graph
from components_sign_humanoid_metrics import (HAND_REGIONS, WRIST_BODIES, WRITING_FINGER_BODIES, deepest_hand_pair, hands_separation, hull_arrays, hull_distance, measurements,
                                             score, score_contact,
                                             score_contact_sequence,
                                             score_contact_motion, score_index_stroke, score_neutral_twist, score_swing,
                                             score_circle, score_face_stroke, score_handshape_face_stroke, score_location_hold,
                                             score_site_squeeze, score_site_turn_away,
                                             score_lateral_shake, score_neutral_stroke_down, score_palm_offer, score_point_stroke_down, score_site_carry,
                                             score_two_hand_book, score_two_hand_lower, score_two_hand_wrist_cross,
                                             score_two_hand_opening,
                                             score_two_hand_alternate, score_two_hand_circle, score_two_hand_depart,
                                             score_two_hand_forearm_pass, score_two_hand_forearm_rest, score_two_hand_high_rest,
                                             score_two_hand_palm_stroke, score_two_hand_site_palm_stroke, score_two_hand_arc_meet,
                                             score_two_hand_orbit_land, score_two_hand_rest, score_two_hand_shake)
from components_sign_humanoid_scene import CONTACT_SITES, MAX_VISUAL_GAP_M, build_scene, surface_point

ROOT = Path(__file__).resolve().parents[1]
FINGERS = ('thumb', 'index', 'middle', 'ring', 'little')
KEYS = {'thumb': 'thumb', 'index': 'index', 'middle': 'middle', 'ring': 'ring', 'little': 'pinky'}
CLOSED = {'MCP_FE': 1.45, 'PIP': 1.6, 'DIP': 1.0}
THUMB_JOINTS = ('CMC_FE', 'CMC_AA', 'MCP_FE', 'MCP_AA', 'IP')
# Thumb drive targets from robot forward kinematics with the four fingers closed
# (tests/test_sign_humanoid.py rechecks the resulting landmarks).
THUMB = {'across_fingers': (1.106, -.25, .923, -.21, 1.31),
         'beside_index': (.42, -.099, .669, .313, 1.461),
         'extended': (0., 0., 0., 0., 0.)}
THUMB_FOLD = (0., 0., .9, 0., 1.3)
# Palm-centre targets in the body frame: origin midway between the shoulder
# joints, x forward, y to the robot's left, z up (metres).
LOCATIONS = {
    'neutral_space_shoulder_height': (.26, -.10, 0.),
    'neutral_space_chin_height': (.24, -.07, .10),
    'neutral_space_waist_height': (.24, -.10, -.30),
    'nondominant_side': (.24, .12, 0.),
    'touch_chin': (.10, -.02, .07),
    'touch_forehead': (.10, -.02, .20),
    'touch_chest': (.13, -.03, -.12),
    'rest': None,
}
# (metacarpal direction, palm direction) in the body frame.
ORIENTATIONS = {
    'palm_forward': ((0., 0., 1.), (1., 0., 0.)),
    'palm_down': ((1., 0., 0.), (0., 0., -1.)),
    'palm_toward_body': ((0., 0., 1.), (-1., 0., 0.)),
    'palm_contralateral': ((0., 0., 1.), (0., 1., 0.)),
    'palm_up': ((1., 0., 0.), (0., 0., 1.)),
}
WRIST_AXES = ('nod', 'wave', 'twist')
WRIST = {'positive_small': .30, 'negative_small': -.30, 'positive_large': .55, 'negative_large': -.55, 'neutral': 0.}
MOVES = {'up': (0., 0., 1.), 'down': (0., 0., -1.), 'forward': (1., 0., 0.), 'backward': (-1., 0., 0.),
         'toward_midline': (0., 1., 0.), 'away_from_midline': (0., -1., 0.)}
STEPS = {'small': .04, 'large': .08}
# Released sign datasets this driver runs, with the language its instruction names. AUTSL (Turkish Sign Language, TID)
# releases a class id and no variation index, so its identity carries variation_id None, as the unified registry builds it
# (persona_bridge.v2d_registry._condition).
SIGN_LANGUAGES = {'wlasl': 'American Sign Language', 'autsl': 'Turkish Sign Language'}
# Controller acceptance of an approximate IK pose; scoring uses measured poses.
IK_TOLERANCE = {'position_m': .015, 'rotation_rad': .12}
ARM_SPEED_RAD_S, WRIST_SPEED_RAD_S, TRACKING_TOLERANCE_RAD = 1.5, 2.5, .12
SKILLS = {
    'place_hand': 'Move the right hand: object is a named body location, target a palm orientation. Arm joint drives follow an IK solution; '
                  'unreachable requests, and placements that would push the hand into the body at the target or on the way, fail without moving.',
    'fold': 'Close one named finger (index, middle, ring, little) at its knuckle, middle and end joints; target half bends it halfway '
            '(a curved finger, as around a ball). For the thumb, flex its two outer joints only. A finger motion that would push part of '
            'the hand into the body fails without moving: move the hand away first.',
    'extend': 'Straighten one named finger or the thumb. Fails without moving if the finger would enter the body.',
    'thumb': 'Place the thumb: across_fingers (lies across the front of the closed fingers), beside_index (along the index side) or extended. '
             'Fails without moving if the thumb would enter the body (as when the hand stands close to the chin).',
    'wrist': 'Rotate the hand at the wrist relative to its last placement. object nod: positive bends toward the palm, negative bends back; '
             'wave: positive toward the thumb side; twist: rotation about the forearm axis. target: positive/negative small (0.30 rad), large (0.55 rad), or neutral.',
    'move': 'Translate the hand along a body direction (object: up, down, forward, backward, toward_midline, away_from_midline) by small (4 cm) or large (8 cm), keeping its orientation.',
    'hold': 'Keep current targets for duration_s; physics continues.',
    'observe': 'Read the measured hand, finger, thumb and wrist state.',
    'done': 'Finish, holding targets for one second; an independent checker scores the measured trace.',
}


def action(skill, obj='none', target='none', duration=1.):
    return {'skill': skill, 'object': obj, 'target': target, 'duration_s': duration, 'speed_scale': 1., 'grip_scale': 1.}


HANDSHAPE_S = [action('fold', f) for f in ('index', 'middle', 'ring', 'little')] + [action('thumb', target='across_fingers')]
YES_PLACE = action('place_hand', 'neutral_space_shoulder_height', 'palm_forward', 2.)
NODS = [action('wrist', 'nod', t, .5) for t in ('positive_large', 'neutral', 'positive_large', 'neutral')]
FINISH = [action('hold', duration=.6), action('done')]
CONTROLS = {
    'positive': HANDSHAPE_S + [YES_PLACE] + NODS + FINISH,
    'no_action': [action('done')],
    'static_location': HANDSHAPE_S + [YES_PLACE, action('hold', duration=2.)] + FINISH,
    'wrong_handshape_a': HANDSHAPE_S[:4] + [action('thumb', target='beside_index'), YES_PLACE] + NODS + FINISH,
    'wrong_handshape_open': [action('thumb', target='extended'), YES_PLACE] + NODS + FINISH,
    'wrong_location_waist': HANDSHAPE_S + [action('place_hand', 'neutral_space_waist_height', 'palm_down', 2.)] + NODS + FINISH,
    'wrong_location_nondominant': HANDSHAPE_S + [action('place_hand', 'nondominant_side', 'palm_forward', 2.)] + NODS + FINISH,
    'wrong_orientation_contralateral': HANDSHAPE_S + [action('place_hand', 'neutral_space_shoulder_height', 'palm_contralateral', 2.)] + NODS + FINISH,
    'wrong_motion_twist': HANDSHAPE_S + [YES_PLACE] + [action('wrist', 'twist', t, .5) for t in ('positive_large', 'neutral', 'positive_large', 'neutral')] + FINISH,
    'wrong_motion_wave': HANDSHAPE_S + [YES_PLACE] + [action('wrist', 'wave', t, .5) for t in ('positive_large', 'neutral', 'positive_large', 'neutral')] + FINISH,
    'wrong_motion_arm': HANDSHAPE_S + [YES_PLACE] + [action('move', d, 'small', .5) for d in ('down', 'up', 'down', 'up')] + FINISH,
}


# Contact-sign family (for example MOTHER, FINE). YES keeps the tables above.
# Spread signs from forward kinematics: negative MCP_AA turns a finger thumbward.
SPREAD = {'spread': {'index': -.3, 'middle': 0., 'ring': .18, 'pinky': .34}, 'together': {k: 0. for k in ('index', 'middle', 'ring', 'pinky')}}
CONTACT_POINTS = {'thumb_tip': 'right_thumb_fingertip', 'index_tip': 'right_index_fingertip', 'palm': PALM_SKIN}
APPROACH_M, SURFACE_OFFSET_M = .05, .004  # fingertip link origins sit a few millimetres inside the pad
# Contact poses favour position: the point must land within 5 mm; the hand axes may yield up to 20 degrees.
CONTACT_TOLERANCE = {'position_m': .005, 'rotation_rad': .35}
CONTACT_LOCATIONS = {**LOCATIONS, 'neutral_space_chest_height': (.24, -.06, -.10),
                     # 5 cm out from the palm centre of an index-tip touch at forehead_left (BLACK)
                     'neutral_space_forehead_height': (.21, -.06, .18),
                     # Beside the dominant side of the head, for a palm laid on the side of the face (BED): approached from
                     # in front of the face, the hand sweeps 21 mm into the head hull on the way.
                     'beside_head_right': (.08, -.15, .12),
                     # Beside the dominant hip at the lowest height the arm reaches (0.30 m below the shoulders): a backswing (BOWLING).
                     'beside_hip_right': (.03, -.18, -.28),
                     # Beside the dominant side of the head at eye level, clear of it by 6 cm: a hand circling there (COMPUTER).
                     'beside_head_eye': (.10, -.17, .16),
                     # In front of the dominant shoulder at its joint height: a fist held there, its fingers at the shoulder (BEFORE,
                     # variation 0). With the fist upright, palm toward the body and the midline, the knuckles reach the shoulder surface.
                     'front_of_shoulder_right': (.09, -.12, -.01)}
_DIAGONAL = (0., .70710678, .70710678)  # fingers up toward the non-dominant shoulder
CONTACT_ORIENTATIONS = {**ORIENTATIONS, 'fingers_up_left_palm_forward': (_DIAGONAL, (1., 0., 0.)),
                        'fingers_up_left_palm_toward_body': (_DIAGONAL, (-1., 0., 0.)),
                        # index toward the non-dominant side, 35 degrees toward the body: across the forehead
                        # with only the fingertip near the head (straight across buries the index base)
                        'index_across_palm_down': ((-.57357644, .81915204, 0.), (0., 0., -1.)),
                        # fingers (metacarpals) up, the palm toward the body and the midline at 45 degrees: the upright fist that the
                        # arm can hold in front of its own shoulder (palm straight toward the body is out of reach there)
                        'fingers_up_palm_back_left': ((0., 0., 1.), (-.70710678, .70710678, 0.)),
                        # two-handed signs: a hand lying across the body, fingers toward the midline, palm up (a base palm for
                        # HELP), and a fist with the fingers forward and the palm toward the midline (thumb up, little finger down)
                        'fingers_across_palm_up': ((0., 1., 0.), (0., 0., 1.)),
                        'fingers_forward_palm_contralateral': ((1., 0., 0.), (0., 1., 0.)),
                        'fingers_forward_left_palm_up': ((.70710678, .70710678, 0.), (0., 0., 1.)),
                        'fingers_across_palm_toward_body': ((0., 1., 0.), (-1., 0., 0.)),
                        # a hand lying across the body palm down, fingers toward the midline: its forearm across the lower chest as
                        # a base for the other hand to move along (COMPUTER, variation 0)
                        'fingers_across_palm_down': ((0., 1., 0.), (0., 0., -1.)),
                        # palm down, fingers forward and 15 degrees down: a flat hand that can still flex toward the body and
                        # extend about 30 degrees at the wrist (WALK: flexed, the palm faces the body at about 47 degrees)
                        'palm_down_tilted': ((.96592583, 0., -.25881905), (-.25881905, 0., -.96592583))}
HEAD_SITES = ('chin', 'mouth', 'nose', 'forehead', 'cheek_right', 'ear_right')
# Each family observes only the finger angles its checker scores: the unsigned
# knuckle angle includes sideways spread (0.44 rad on a spread little finger),
# so an extension limit read against it looks violated when the hand is correct.
YES_FINGER_FIELDS = ('mcp_flexion_rad', 'pip_flexion_rad')
CONTACT_FINGER_FIELDS = ('mcp_palmar_flexion_rad', 'pip_flexion_rad')
# The observation field behind every contact criterion, sent with the criteria.
CONTACT_CRITERIA_FIELDS = {
    'finger_extension_max_rad': 'fingers.<finger>.mcp_palmar_flexion_rad and fingers.<finger>.pip_flexion_rad, each at most this '
                                '(palmward bend only; sideways spread is not flexion)',
    'finger_fan_min_rad': 'contact.finger_fan_rad (the sum of contact.finger_spread_rad), at least this',
    'thumb_extension_min_m': 'contact.thumb_extension_m, at least this',
    'palm_axis, palm_axis_min': 'hand.palm_normal_body dotted with palm_axis, at least palm_axis_min',
    'contact_site, contact_point, contact_normal_band_m, contact_lateral_max_m, contact_min_s':
        'a contact counts while contact.site_offsets_m[contact_site][contact_point].normal_m is inside the band and its lateral_m '
        'is at most the maximum, with the handshape and palm conditions met, for at least contact_min_s',
    'release_min_m, min_contacts': 'normal_m must reach release_min_m between separate contacts; at least min_contacts contacts; '
                                   'the handshape must hold from the first contact to the last',
    'penetration_max_m': 'contact.hand_hull_distance_min_m never below -penetration_max_m',
    'final_hold_s, final_hold_speed_max_m_s, final_hold_angular_speed_max_rad_s':
        'over the last final_hold_s the palm centre and hand orientation stay below these speeds',
    'base_anchor_max_error_m, joint_limit_tolerance_rad, max_sample_gap_s': 'robot-side validity checks (welded base, joint limits, sampling)',
}
_SHARED = ('palm_axis, palm_axis_min', 'penetration_max_m', 'final_hold_s, final_hold_speed_max_m_s, final_hold_angular_speed_max_rad_s',
           'base_anchor_max_error_m, joint_limit_tolerance_rad, max_sample_gap_s')
SEQUENCE_CRITERIA_FIELDS = {
    'sequence, contact_point, contact_normal_band_m, contact_lateral_max_m, contact_min_s':
        'steps in order: a step counts while contact.site_offsets_m[step site][contact_point].normal_m is inside the band and its '
        'lateral_m is at most the maximum, with that step\'s handshape and the palm condition, for at least contact_min_s',
    'release_min_m': 'normal_m at the previous step\'s site must reach release_min_m before the next step\'s contact',
    'finger_extension_max_rad, finger_fan_min_rad, thumb_extension_min_m': 'handshape 5 steps: as for one-site contact signs '
        '(fingers.<finger>.mcp_palmar_flexion_rad and pip_flexion_rad at most the first, contact.finger_fan_rad and '
        'contact.thumb_extension_m at least the others)',
    'finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad': 'handshape A steps: fingers.<finger>.mcp_palmar_flexion_rad and '
        'fingers.<finger>.pip_flexion_rad, each at least these; handshape 1 steps: the same for middle, ring and little',
    'index_extension_max_rad': 'handshape 1 steps: fingers.index.mcp_palmar_flexion_rad and pip_flexion_rad at most this',
    'sequence_any_order': 'if true, the steps may occur in either order',
    'thumb_cross_max_m': 'handshape A steps: thumb.cross_m above this (thumb beside the index, not across the fingers)',
    **{k: CONTACT_CRITERIA_FIELDS[k] for k in _SHARED},
}
STROKE_CRITERIA_FIELDS = {
    'index_extension_max_rad, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad':
        'handshape 1: fingers.index.mcp_palmar_flexion_rad and pip_flexion_rad at most the first; middle, ring and little at least the others',
    'stroke_point, surface_band_m, stroke_height_m': 'contact.hand_point_hull_distance_m[stroke_point] inside the band and '
        'contact.hand_points_body_m[stroke_point][2] inside the height band',
    'stroke_start_y_min_m, stroke_end_y_max_m': 'in one continuous run meeting the above, contact.hand_points_body_m[stroke_point][1] '
        'first at least the start value (non-dominant side) and later at most the end value (dominant side)',
    **{k: CONTACT_CRITERIA_FIELDS[k] for k in _SHARED if k != 'palm_axis, palm_axis_min'},
}
SITE_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad, finger_together_max_rad':
        'handshape B: fingers.<finger>.mcp_palmar_flexion_rad and pip_flexion_rad each at most finger_extension_max_rad, and every '
        'contact.finger_spread_rad value at most finger_together_max_rad in absolute value (fingers together)',
    'contact_site, contact_point, contact_normal_band_m, contact_lateral_max_m, contact_min_s':
        'a contact counts while contact.site_offsets_m[contact_site][contact_point].normal_m is inside the band and its lateral_m '
        'is at most the maximum, with the handshape and palm conditions met, for at least contact_min_s; contact_point palm is the '
        'middle of the palm surface (contact.hand_points_body_m.palm)',
    **{k: CONTACT_CRITERIA_FIELDS[k] for k in ('palm_axis, palm_axis_min', 'release_min_m, min_contacts', 'penetration_max_m',
                                               'final_hold_s, final_hold_speed_max_m_s, final_hold_angular_speed_max_rad_s',
                                               'base_anchor_max_error_m, joint_limit_tolerance_rad, max_sample_gap_s')},
}
SWING_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad, finger_fan_min_rad, thumb_extension_min_m':
        'handshape C5 (curved 5): fingers.<finger>.mcp_palmar_flexion_rad and pip_flexion_rad each above finger_extension_max_rad and '
        'below the flexion minimums (bent, neither straight nor closed), contact.finger_fan_rad at least finger_fan_min_rad and '
        'contact.thumb_extension_m at least thumb_extension_min_m',
    'swing_start_x_max_m, swing_start_z_max_m, swing_end_x_min_m, swing_end_z_m, swing_forward_min_m, swing_up_min_m, swing_max_s':
        'the swing starts with hand.palm_center_body_m x at most swing_start_x_max_m and z at most swing_start_z_max_m, ends with x at '
        'least swing_end_x_min_m and z inside swing_end_z_m, and gains at least swing_forward_min_m in x and swing_up_min_m in z, '
        'within swing_max_s and with the handshape held throughout',
    'palm_up_min': 'hand.palm_normal_body z at least this at the end of the swing',
    **{k: CONTACT_CRITERIA_FIELDS[k] for k in _SHARED if k != 'palm_axis, palm_axis_min'},
}
TWIST_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad, finger_fan_min_rad, thumb_extension_min_m':
        'handshape 5: fingers.<finger>.mcp_palmar_flexion_rad and pip_flexion_rad each at most finger_extension_max_rad, '
        'contact.finger_fan_rad at least finger_fan_min_rad and contact.thumb_extension_m at least thumb_extension_min_m',
    'location_box_body_m, no_contact_clearance_min_m':
        'hand.palm_center_body_m inside the box and hand.body_clearance_m at least no_contact_clearance_min_m (clear of the body)',
    'twist_min_rad, twist_reversals_min, twist_reversal_min_rad, twist_run_min_s, twist_axis_dominance_min':
        'within one run of at least twist_run_min_s with the handshape held inside the box, the hand turns about its finger axis '
        '(hand.palm_normal_body rotating about hand.metacarpal_body; the wrist skill with object twist turns it) over at least '
        'twist_min_rad, reversing at least twist_reversals_min times; a moment counts only while the turn about the finger axis is '
        'at least twist_axis_dominance_min times the change of hand.metacarpal_body direction, so turning that comes with raising '
        'or moving the hand does not count',
    **{k: CONTACT_CRITERIA_FIELDS[k] for k in _SHARED if k != 'palm_axis, palm_axis_min'},
}
_MIRROR_SHARED = {
    'hands_gap_min_m': 'hands_gap_m (the closest right-hand and left-hand link origins) never below hands_gap_min_m',
    'penetration_max_m': 'contact.hand_hull_distance_min_m and left_hand_mirrored.hand_hull_distance_min_m never below -penetration_max_m',
    'final_hold_s, final_hold_speed_max_m_s, final_hold_angular_speed_max_rad_s':
        'over the last final_hold_s the palm centre and orientation of both hands stay below these speeds, and both hands '
        'keep the family-required end handshape and location (also palms up for two_hand_shake) throughout this window',
    'base_anchor_max_error_m, joint_limit_tolerance_rad, max_sample_gap_s':
        CONTACT_CRITERIA_FIELDS['base_anchor_max_error_m, joint_limit_tolerance_rad, max_sample_gap_s'],
}
_MIRROR_FIVE = ('handshape 5: fingers.<finger>.mcp_palmar_flexion_rad and pip_flexion_rad each at most finger_extension_max_rad, '
                'contact.finger_fan_rad at least finger_fan_min_rad and contact.thumb_extension_m at least thumb_extension_min_m; the '
                'left hand the same in left_fingers and left_hand_mirrored')
_MIRROR_BOX = ('hand.palm_center_body_m inside the box and hand.body_clearance_m at least no_contact_clearance_min_m; the left hand must '
               'meet the same bounds as its mirror image in left_hand_mirrored (its y, like the right hand\'s, is negative on its own side)')
OPENING_CRITERIA_FIELDS = {
    'handshape_start, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad, thumb_front_min_m, thumb_cross_max_m, thumb_contact_max_m':
        'handshape S (fist): fingers.<finger>.mcp_flexion_rad (the whole knuckle angle) at least finger_mcp_flexion_min_rad and '
        'pip_flexion_rad at least finger_pip_flexion_min_rad; thumb.front_m at least thumb_front_min_m, thumb.cross_m at most '
        'thumb_cross_max_m and thumb.contact_m at most thumb_contact_max_m; the left hand the same in left_fingers and left_thumb',
    'handshape_end, finger_extension_max_rad, finger_fan_min_rad, thumb_extension_min_m': _MIRROR_FIVE,
    'location_box_body_m, no_contact_clearance_min_m': _MIRROR_BOX,
    'opening_max_s, sync_max_s, openings_min':
        'each hand goes from the start handshape to the end handshape inside the box within opening_max_s; a right-hand opening '
        'counts when the left hand opens within sync_max_s of it; at least openings_min such openings; at the end of the episode '
        'both hands must hold the end handshape inside the box throughout final_hold_s',
    **_MIRROR_SHARED,
}
SHAKE_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad, finger_fan_min_rad, thumb_extension_min_m': _MIRROR_FIVE,
    'palm_up_min': 'hand.palm_normal_body z and left_hand_mirrored.palm_normal_body z at least palm_up_min (palms up)',
    'location_box_body_m, no_contact_clearance_min_m': _MIRROR_BOX,
    'shake_amplitude_min_m, shake_reversals_min, shake_reversal_min_m, shake_run_min_s, shake_lateral_dominance_min':
        'within one run of at least shake_run_min_s with the handshape, palms up and the box held, hand.palm_center_body_m moves '
        'sideways (y) over at least shake_amplitude_min_m and reverses direction at least shake_reversals_min times, a reversal '
        'counting after shake_reversal_min_m of return; only moments whose sideways motion is at least shake_lateral_dominance_min '
        'times the rest of the motion count, so carrying the hand into place does not; the left hand the same as its mirror image, '
        'in the same run, counting only moments in which both palms move faster than final_hold_speed_max_m_s or both stand still '
        '(one hand shaking while the other waits does not count; move with toward_midline or away_from_midline moves both hands in '
        'or out); at the end of the episode both hands must hold the handshape palms up inside the box throughout final_hold_s',
    **_MIRROR_SHARED,
}
LOWER_CRITERIA_FIELDS = {
    'handshape, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad':
        'handshape unclosed (open hands, straight or loosely curved): fingers.<finger>.mcp_palmar_flexion_rad below '
        'finger_mcp_flexion_min_rad and pip_flexion_rad below finger_pip_flexion_min_rad for every finger (none closed); the left '
        'hand the same in left_fingers; the spread of the fingers and the thumbs are not scored',
    'palm_carry_axis, palm_carry_min':
        'carrying: hand.palm_normal_body and left_hand_mirrored.palm_normal_body, each dotted with palm_carry_axis, at least '
        'palm_carry_min (the palm up, toward the body, or between the two; not down, forward or sideways)',
    'location_box_body_m, no_contact_clearance_min_m': _MIRROR_BOX,
    'start_z_min_m, start_min_s':
        'the start: both hands carrying with the handshape inside the box, and hand.palm_center_body_m z and '
        'left_hand_mirrored.palm_center_body_m z at or above start_z_min_m (shoulder height), for at least start_min_s',
    'palm_up_min, end_z_max_m, lower_drop_min_m, lower_max_s, together_max_m, lower_vertical_dominance_min':
        'then lowered: at most lower_max_s after the start, both palm normals have z at least palm_up_min (palms up) with both '
        'palm centres at or below end_z_max_m and at least lower_drop_min_m below their highest point of the start; in '
        'between both hands keep carrying with the handshape inside the box, their two heights never more than together_max_m '
        'apart (one hand lowered before the other does not count), and each palm centre moves sideways and forward by at most '
        '1 / lower_vertical_dominance_min of its drop (move with down lowers both hands); at the end of the episode both hands '
        'must hold the handshape, palms up, at or below end_z_max_m throughout final_hold_s',
    **_MIRROR_SHARED,
}
CIRCLE_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad, finger_together_max_rad, thumb_extension_min_m':
        'handshape C: fingers.<finger>.mcp_palmar_flexion_rad and pip_flexion_rad each between finger_extension_max_rad and the flexion '
        'minimums (curved), the absolute values of contact.finger_spread_rad at most finger_together_max_rad (together) and '
        'contact.thumb_extension_m at least thumb_extension_min_m',
    'location_box_body_m, no_contact_clearance_min_m':
        'hand.palm_center_body_m inside the box and hand.body_clearance_m at least no_contact_clearance_min_m (clear of the body)',
    'circle_plane, circle_radius_min_m, circles_min, circle_run_min_s':
        'within one run of at least circle_run_min_s with the handshape held inside the box, the path of hand.palm_center_body_m '
        'projected on circle_plane (yz: sideways and up) must enclose at least circles_min loops, each loop counted as the area of a '
        'circle of circle_radius_min_m; moving back and forth along a line encloses nothing (move with small steps in two '
        'directions in turn, e.g. up, toward_midline, down, away_from_midline, traces one loop); at the end of the episode the hand '
        'must still be in the box with the handshape',
    'circle_start_speed_max_m_s, circle_start_still_s':
        'loops are counted from the first stretch of circle_start_still_s inside the box in which hand.palm_center_body_m moves at most '
        'circle_start_speed_max_m_s (hold briefly after placing the hand); the approach into the box adds nothing',
    **{k: CONTACT_CRITERIA_FIELDS[k] for k in _SHARED if k != 'palm_axis, palm_axis_min'},
}
HOLD_CRITERIA_FIELDS = {
    'handshape, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad, thumb_cross_max_m, thumb_extension_min_m':
        'handshape 10: fingers.<finger>.mcp_palmar_flexion_rad and pip_flexion_rad each at least the flexion minimums (a fist), '
        'thumb.cross_m above thumb_cross_max_m (the thumb beside the fist, not across the fingers) and contact.thumb_extension_m at '
        'least thumb_extension_min_m (the thumb extended away from the fist)',
    'location_box_body_m, near_body_max_m': 'hand.palm_center_body_m inside the box and hand.body_clearance_m at most near_body_max_m '
                                            '(the hand at the body there, not in front of it)',
    'palm_back_min, thumb_up_min_m': 'hand.palm_normal_body x at most -palm_back_min (palm toward the body) and '
                                     'contact.hand_points_body_m.thumb_tip z at least thumb_up_min_m above hand.palm_center_body_m z',
    'hold_min_s, hold_speed_max_m_s': 'all of the above held for at least hold_min_s while hand.palm_center_body_m moves at most '
                                      'hold_speed_max_m_s',
    **{k: CONTACT_CRITERIA_FIELDS[k] for k in _SHARED if k != 'palm_axis, palm_axis_min'},
}
TURN_AWAY_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad, finger_fan_min_rad, thumb_extension_min_m':
        SWING_CRITERIA_FIELDS['handshape, finger_extension_max_rad, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad, '
                              'finger_fan_min_rad, thumb_extension_min_m'],
    'near_site, near_point, near_normal_max_m, near_lateral_max_m, palm_axis, palm_axis_min, near_min_s':
        'at the site: contact.site_offsets_m[near_site][near_point].normal_m at most near_normal_max_m and its lateral_m at most '
        'near_lateral_max_m, with hand.palm_normal_body dotted with palm_axis at least palm_axis_min (the palm toward the face) and '
        'the handshape, for at least near_min_s; touching the site is neither required nor excluded',
    'away_min_m, away_palm_axis_max, turn_away_max_s':
        'then away: at most turn_away_max_s after the hand was last at the site, near_point is at least away_min_m from the site '
        'point (normal_m and lateral_m combined) while hand.palm_normal_body dotted with palm_axis is at most away_palm_axis_max '
        '(the palm turned away from the face), the handshape held until then',
    **{k: CONTACT_CRITERIA_FIELDS[k] for k in _SHARED if k != 'palm_axis, palm_axis_min'},
}
FACE_STROKE_CRITERIA_FIELDS = {
    'contact_site, contact_points, contact_normal_band_m, contact_lateral_max_m, contact_min_s':
        'a contact counts while, for one of contact_points, contact.site_offsets_m[contact_site][point].normal_m is inside the band and '
        'its lateral_m is at most the maximum, for at least contact_min_s; any handshape',
    'stroke_max_s, stroke_drop_min_m, stroke_end_z_max_m, stroke_lateral_dominance_min':
        'within stroke_max_s after a contact\'s last frame, hand.palm_center_body_m z must lie at least stroke_drop_min_m below its height '
        'at that frame and at or below stroke_end_z_max_m, its sideways (y) change at most 1/stroke_lateral_dominance_min of the drop '
        '(slide to a lower site, or move or re-place the hand down)',
    **{k: CONTACT_CRITERIA_FIELDS[k] for k in _SHARED if k != 'palm_axis, palm_axis_min'},
}
_FLAT = ('handshape flat (an open hand): fingers.<finger>.mcp_palmar_flexion_rad and pip_flexion_rad each at most '
         'finger_extension_max_rad (the four fingers straight); the spread of the fingers and the thumb are not scored')
LATERAL_SHAKE_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad': _FLAT,
    'palm_up_min': 'hand.palm_normal_body z at least palm_up_min (palm up)',
    'location_box_body_m, no_contact_clearance_min_m': TWIST_CRITERIA_FIELDS['location_box_body_m, no_contact_clearance_min_m'],
    'shake_amplitude_min_m, shake_reversals_min, shake_reversal_min_m, shake_run_min_s, shake_lateral_dominance_min':
        'within one run of at least shake_run_min_s with the handshape, the palm up and the box held, hand.palm_center_body_m moves '
        'sideways (y) over at least shake_amplitude_min_m and reverses direction at least shake_reversals_min times, a reversal '
        'counting after shake_reversal_min_m of return; only moments whose sideways motion is at least shake_lateral_dominance_min '
        'times the rest of the motion count, so carrying the hand into place does not (move with toward_midline or '
        'away_from_midline moves it sideways); at the end of the episode the hand must hold the handshape palm up inside the box '
        'throughout final_hold_s',
    **{k: CONTACT_CRITERIA_FIELDS[k] for k in _SHARED if k != 'palm_axis, palm_axis_min'},
}
STROKE_DOWN_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad, thumb_cross_max_m':
        'handshape I: fingers.pinky mcp_palmar_flexion_rad and pip_flexion_rad at most finger_extension_max_rad (the little finger '
        'straight), fingers.index, middle and ring at least finger_mcp_flexion_min_rad and finger_pip_flexion_min_rad (closed) and '
        'thumb.cross_m at most thumb_cross_max_m (the thumb across them)',
    'midline_max_m': 'hand.palm_center_body_m y within midline_max_m of 0 (the hand in front of the middle of the body)',
    'start_min_s, stroke_drop_min_m, stroke_vertical_dominance_min':
        'within one run of at least start_min_s with the handshape on the midline, hand.palm_center_body_m z comes down at least '
        'stroke_drop_min_m from its highest value of that run, its sideways and forward (x, y) change from there at most '
        '1 / stroke_vertical_dominance_min of the drop (move down lowers the hand); at the end of the episode the hand must still '
        'hold the handshape on the midline, in the same run and at least stroke_drop_min_m below that highest value, throughout '
        'final_hold_s',
    **{k: CONTACT_CRITERIA_FIELDS[k] for k in _SHARED if k != 'palm_axis, palm_axis_min'},
}
PALM_OFFER_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad': _FLAT,
    'contact_site, contact_point, contact_normal_band_m, contact_lateral_max_m, palm_axis, palm_axis_min, contact_min_s':
        'a contact counts while contact.site_offsets_m[contact_site][contact_point].normal_m is inside the band and its lateral_m '
        'is at most the maximum, with hand.palm_normal_body dotted with palm_axis at least palm_axis_min (the palm toward the '
        'body) and the handshape, for at least contact_min_s; contact_point palm is the middle of the palm surface '
        '(contact.hand_points_body_m.palm); a thumb held beside the index stands 15 mm in front of the palm and keeps the palm '
        'off a flat surface, so touch refuses it there',
    'palm_up_min, offer_forward_min_m, offer_lateral_max_m, offer_max_s':
        'then offered: at most offer_max_s after the contact, hand.palm_normal_body z is at least palm_up_min (palm up) while '
        'contact.site_offsets_m[contact_site][contact_point].normal_m is at least offer_forward_min_m (the hand carried forward, '
        'away from the site) and its lateral_m at most offer_lateral_max_m, the handshape held until then; at the end of the '
        'episode the hand must still be offered like that, with the handshape, throughout final_hold_s',
    **{k: CONTACT_CRITERIA_FIELDS[k] for k in _SHARED if k != 'palm_axis, palm_axis_min'},
}
POINT_STROKE_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad':
        'handshape index_led: fingers.index.mcp_palmar_flexion_rad and pip_flexion_rad each at most finger_extension_max_rad (the '
        'index straight), fingers.ring and fingers.pinky each at least the flexion minimums (closed); the middle finger and the '
        'thumb are not scored',
    'contact_site, contact_point, contact_normal_band_m, contact_lateral_max_m, contact_min_s':
        'a contact counts while contact.site_offsets_m[contact_site][contact_point].normal_m is inside the band and its lateral_m '
        'is at most the maximum, with the handshape, for at least contact_min_s; contact_site is offered to this contract only',
    'stroke_max_s, stroke_drop_min_m, stroke_lateral_dominance_min':
        'within stroke_max_s after a contact\'s last frame, contact.hand_points_body_m[contact_point] z must lie at least '
        'stroke_drop_min_m below its highest value during that contact, its sideways (y) change from there at most '
        '1/stroke_lateral_dominance_min of the drop, the handshape held until then (slide to a lower site, or move the hand down)',
    **{k: CONTACT_CRITERIA_FIELDS[k] for k in _SHARED if k != 'palm_axis, palm_axis_min'},
}
SITE_CARRY_CRITERIA_FIELDS = {
    'handshape, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad, thumb_cross_max_m, thumb_extension_min_m':
        HOLD_CRITERIA_FIELDS['handshape, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad, thumb_cross_max_m, thumb_extension_min_m'],
    'contact_site, contact_point, contact_normal_band_m, contact_lateral_max_m, thumb_up_min_m, contact_min_s':
        'a contact counts while contact.site_offsets_m[contact_site][contact_point].normal_m is inside the band and its lateral_m '
        'is at most the maximum, with the handshape and contact.hand_points_body_m.thumb_tip z at least thumb_up_min_m above '
        'hand.palm_center_body_m z (the thumb up), for at least contact_min_s',
    'carry_min_m, carry_rise_max_m, carry_max_s':
        'then carried: at most carry_max_s after the contact, contact_point is at least carry_min_m from the site point (normal_m '
        'and lateral_m combined) with the thumb still up and hand.palm_center_body_m z at most carry_rise_max_m above its height at '
        'the end of the contact (carried away, not raised), the handshape held until then; at the end of the episode the hand must '
        'still be carried like that, with the handshape, throughout final_hold_s',
    **{k: CONTACT_CRITERIA_FIELDS[k] for k in _SHARED if k != 'palm_axis, palm_axis_min'},
}
SQUEEZE_CRITERIA_FIELDS = {
    'finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad':
        'closed: fingers.<finger>.mcp_palmar_flexion_rad at least finger_mcp_flexion_min_rad and pip_flexion_rad at least '
        'finger_pip_flexion_min_rad, for all four fingers (a fist; the thumb is not scored)',
    'finger_open_max_rad': 'opened: fingers.<finger>.mcp_palmar_flexion_rad and pip_flexion_rad each at most this, for all four fingers '
                           '(fold with target half opens a closed finger that far)',
    'near_site, near_point, near_normal_max_m, near_lateral_max_m, thumb_axis, thumb_axis_min, contact_max_m, near_min_s':
        'at the site: contact.site_offsets_m[near_site][near_point].normal_m at most near_normal_max_m and its lateral_m at most '
        'near_lateral_max_m, hand.thumb_side_body dotted with thumb_axis at least thumb_axis_min (the thumb side of the hand toward the '
        'face) and contact.hand_hull_distance_min_m at most contact_max_m (the hand touching the head), for at least near_min_s',
    'min_closures, closed_min_s, open_min_s':
        'within one such stay the fingers must be closed at least min_closures times, each for at least closed_min_s, and opened for at '
        'least open_min_s between two closures',
    **{k: CONTACT_CRITERIA_FIELDS[k] for k in _SHARED if k != 'palm_axis, palm_axis_min'},
}
HANDSHAPE_FACE_STROKE_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad, thumb_cross_max_m':
        'handshape G: fingers.index.mcp_palmar_flexion_rad and pip_flexion_rad each at most finger_extension_max_rad (the index '
        'straight), the middle, ring and little fingers each at least the flexion minimums (closed), and thumb.cross_m above '
        'thumb_cross_max_m (the thumb beside the index or away from it, not across the fingers)',
    'contact_site, contact_points, contact_normal_band_m, contact_lateral_max_m, contact_min_s':
        'a contact counts while, for one of contact_points, contact.site_offsets_m[contact_site][point].normal_m is inside the band and '
        'its lateral_m is at most the maximum, with the handshape, for at least contact_min_s',
    'stroke_max_s, stroke_drop_min_m, stroke_end_z_max_m, stroke_lateral_dominance_min':
        FACE_STROKE_CRITERIA_FIELDS['stroke_max_s, stroke_drop_min_m, stroke_end_z_max_m, stroke_lateral_dominance_min']
        + '; the handshape must hold from the contact until then',
    **{k: CONTACT_CRITERIA_FIELDS[k] for k in _SHARED if k != 'palm_axis, palm_axis_min'},
}
_HANDS_SHARED = {
    'hands_penetration_max_m': ('hands_separation_m (the smallest signed distance between the two hands and forearms, from their '
                                'collider hulls; negative when they overlap) never below -hands_penetration_max_m'),
    'penetration_max_m': 'contact.hand_hull_distance_min_m and left_hand_mirrored.hand_hull_distance_min_m never below -penetration_max_m',
    'final_hold_s, final_hold_speed_max_m_s, final_hold_angular_speed_max_rad_s':
        'over the last final_hold_s the palm centre and orientation of both hands stay below these speeds',
    'base_anchor_max_error_m, joint_limit_tolerance_rad, max_sample_gap_s': CONTACT_CRITERIA_FIELDS['base_anchor_max_error_m, joint_limit_tolerance_rad, max_sample_gap_s'],
}
REST_CRITERIA_FIELDS = {
    'handshape, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad, thumb_cross_max_m':
        'right hand A: fingers.<finger>.mcp_palmar_flexion_rad and pip_flexion_rad at least the flexion minimums and thumb.cross_m above '
        'thumb_cross_max_m (thumb beside the fist, not across the fingers)',
    'handshape_base, finger_extension_max_rad, finger_together_max_rad':
        'left hand B: left_fingers.<finger>.mcp_palmar_flexion_rad and pip_flexion_rad at most finger_extension_max_rad, fingers together '
        '(each left_hand_mirrored.finger_spread_rad at most finger_together_max_rad)',
    'palm_up_min, base_box_body_m': ('the left palm up and in place: left_hand_mirrored.palm_normal_body z at least palm_up_min and '
                                     'left_hand_mirrored.palm_center_body_m, with its y sign flipped back, inside the box'),
    'contact_region, contact_max_m, above_min_m, contact_hold_min_s':
        'hand_regions_m["<contact_region>|palm"] (right region to the left palm) at most contact_max_m, with hand.palm_center_body_m z '
        'at least above_min_m above the left palm centre, held with the handshapes for at least contact_hold_min_s',
    'landing_drop_min_m, landing_window_s': ('a landing: within landing_window_s before the rest begins, hand.palm_center_body_m z was '
                                             'at least landing_drop_min_m higher (come down onto the palm from above it)'),
    'thumb_side_up_min': 'during the rest hand.thumb_side_body z at least thumb_side_up_min (the right fist upright, thumb side up)',
    'rest_speed_max_m_s': ('during the rest hand.palm_center_body_m moves at most rest_speed_max_m_s relative to the left palm centre '
                           '(the fist stays on the palm; touching and leaving at once is no rest)'),
    **_HANDS_SHARED,
}
# GRADUATE: the REST checker with a right G hand, after a high approach (family two_hand_high_rest).
HIGH_REST_CRITERIA_FIELDS = {
    'handshape, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad, thumb_cross_max_m':
        'right hand G: fingers.index mcp_palmar_flexion_rad and pip_flexion_rad at most finger_extension_max_rad (index straight), '
        'fingers.middle, ring and pinky at least the flexion minimums (closed), and thumb.cross_m above thumb_cross_max_m (the thumb '
        'beside the index, not across the fingers)',
    **{k: v for k, v in REST_CRITERIA_FIELDS.items() if not k.startswith('handshape, ')},
    'high_approach_z_min_m, high_approach_window_s': ('a high approach: within high_approach_window_s before the rest begins, '
                                                      'hand.palm_center_body_m z (body frame) was at least high_approach_z_min_m, in any '
                                                      'orientation (the hand comes down from shoulder height or above)'),
    'thumb_side_up_min': 'during the rest hand.thumb_side_body z at least thumb_side_up_min (the right G hand upright, thumb side up)',
    'hands_guard_margin_m': ('not a scored criterion: the planning margin kept for the physical motion. Hand-to-hand motions are planned '
                             'at most hands_penetration_max_m less hands_guard_margin_m into the other hand, and a touch stops short of its '
                             'site by up to 1 cm plus the margin above 2 mm; refusals and stopped_short_because quote the resulting limit. '
                             'The scored bound stays hands_penetration_max_m (hands_separation_m never below it)'),
}
TWO_CIRCLE_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad, finger_fan_min_rad, thumb_extension_min_m':
        'open hand on both hands: index, ring and little fingers.<finger>.mcp_palmar_flexion_rad and pip_flexion_rad at most '
        'finger_extension_max_rad (the middle finger free), contact.finger_fan_rad at least finger_fan_min_rad and '
        'contact.thumb_extension_m at least thumb_extension_min_m; the left hand the same in left_fingers and left_hand_mirrored',
    'palm_forward_min, fingers_up_min': ('hand.palm_normal_body x at least palm_forward_min and hand.metacarpal_body z at least '
                                         'fingers_up_min (palm forward, fingers up); the left hand the same in left_hand_mirrored'),
    'location_box_body_m, no_contact_clearance_min_m': _MIRROR_BOX,
    'circle_plane, circle_radius_min_m, circles_min, circle_run_min_s, circle_start_speed_max_m_s, circle_start_still_s':
        'for each hand, within one run of at least circle_run_min_s with the handshape, palm and box held, the palm path projected '
        'on circle_plane (yz: sideways and up; the left hand as its mirror image) encloses at least circles_min loops of a circle of '
        'circle_radius_min_m, counted from the first stretch of circle_start_still_s in which the palm moves at most '
        'circle_start_speed_max_m_s (hold briefly after placing the hands); both hands in the same run, counted from the later of '
        'their first standstills and only over moments in which both palms move faster than circle_start_speed_max_m_s or both '
        'stand still (one hand circling while the other waits does not count; move up, toward_midline, down, away_from_midline in '
        'small steps traces one loop with each hand)',
    **_MIRROR_SHARED,
}
ORBIT_CRITERIA_FIELDS = {
    'handshape, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad, thumb_front_min_m, thumb_cross_max_m, thumb_contact_max_m':
        'handshape S on both hands: fingers.<finger>.mcp_flexion_rad (the whole knuckle angle) and pip_flexion_rad at least the flexion '
        'minimums; thumb.front_m at least thumb_front_min_m, thumb.cross_m at most thumb_cross_max_m and thumb.contact_m at most '
        'thumb_contact_max_m (thumb across the fingers); the left hand the same in left_fingers and left_thumb',
    'contact_region, base_region, contact_max_m, above_min_m, contact_hold_min_s':
        'a landing: hand_regions_m["<contact_region>|<base_region>"] (right little-finger side to the top of the left fist) at most '
        'contact_max_m, with hand.palm_center_body_m z at least above_min_m above the left palm centre (left_hand_mirrored, its y sign '
        'flipped back), both handshapes held, for at least contact_hold_min_s',
    'thumb_side_up_min': 'during the landing hand.thumb_side_body z at least thumb_side_up_min (the right fist upright, thumb side up)',
    'below_min_m, lateral_max_m, orbit_window_s':
        'within orbit_window_s before the landing begins, hand.palm_center_body_m z was first at least above_min_m above the left palm '
        'centre and then at least below_min_m below it while within lateral_max_m of it sideways, hand.palm_center_body_m z itself having '
        'come down by at least above_min_m + below_min_m in between (the right fist loops from above the left one down past it before '
        'landing on it; coming up from rest does not count)',
    **_HANDS_SHARED,
}
DEPART_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad, finger_together_max_rad':
        'handshape B on both hands: fingers.<finger>.mcp_palmar_flexion_rad and pip_flexion_rad at most finger_extension_max_rad and '
        'each contact.finger_spread_rad at most finger_together_max_rad; the left hand the same in left_fingers and '
        'left_hand_mirrored.finger_spread_rad',
    'palm_back_min': 'hand.palm_normal_body x and left_hand_mirrored.palm_normal_body x at most -palm_back_min (both palms toward the body)',
    'contact_region, base_region, contact_max_m, contact_min_s':
        'a contact: hand_regions_m["<contact_region>|<base_region>"] (right fingers to left fingers) at most contact_max_m, with the '
        'handshapes and palms held, for at least contact_min_s',
    'depart_min_m, depart_window_s, base_still_max_m, base_follow_ratio_max':
        'within depart_window_s after the contact, hand.palm_center_body_m reaches depart_min_m from where it was at the end of the '
        'contact while the left palm centre stays within base_still_max_m of its own place then and has moved at most '
        'base_follow_ratio_max times as far as the right one (the right hand moves away from the left hand, which stays as a base)',
    **_HANDS_SHARED,
}
# THIN (variation 0): the depart family with I hands, the little fingers touching and a departure along a body direction.
I_DEPART_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad, thumb_cross_max_m':
        'handshape I on both hands: fingers.pinky mcp_palmar_flexion_rad and pip_flexion_rad at most finger_extension_max_rad (the '
        'little finger straight), fingers.index, middle and ring at least finger_mcp_flexion_min_rad and finger_pip_flexion_min_rad '
        '(closed) and thumb.cross_m at most thumb_cross_max_m (the thumb across them); the left hand the same in left_fingers and '
        'left_hand_mirrored',
    'contact_region, base_region, contact_max_m, contact_min_s':
        'a contact: hand_regions_m["<contact_region>|<base_region>"] (the right little-finger edge to the left one) at most '
        'contact_max_m, with the handshapes held, for at least contact_min_s (the palm directions are not scored)',
    'depart_min_m, depart_window_s, base_still_max_m, base_follow_ratio_max, depart_direction_body, depart_direction_min':
        DEPART_CRITERIA_FIELDS['depart_min_m, depart_window_s, base_still_max_m, base_follow_ratio_max'][:-1]
        + ', and the right palm centre\'s displacement then points along depart_direction_body (body frame: [0, 0, -1] is straight '
        'down) with a cosine of at least depart_direction_min)',
    **_HANDS_SHARED,
}
ARC_MEET_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad, index_curve_min_rad, thumb_index_tip_max_m':
        'handshape F on both hands: fingers.middle, ring and pinky mcp_palmar_flexion_rad and pip_flexion_rad at most '
        'finger_extension_max_rad (straight), fingers.index mcp_palmar_flexion_rad at least index_curve_min_rad (curved) and '
        'thumb.index_tip_m at most thumb_index_tip_max_m (the thumb tip on the index tip); the left hand the same in left_fingers and '
        'left_hand_mirrored',
    'palm_forward_min, contact_max_m, contact_min_s':
        'a start: both palms forward (hand.palm_normal_body x and left_hand_mirrored.palm_normal_body x at least palm_forward_min) '
        'and hand_regions_m["index_side|index_side"] at most contact_max_m, with the handshapes held, for at least contact_min_s',
    'apart_min_m, out_min_m': ('after the start, the palm centres at least apart_min_m apart with each at least out_min_m from the '
                               'midline (hand.palm_center_body_m y at most -out_min_m, the left one mirrored the same)'),
    'palm_back_min, end_hold_s': ('then an end: both palms toward the body (palm normal x at most -palm_back_min on both hands) '
                                  'and hand_regions_m["little_side|little_side"] at most contact_max_m, with the handshapes held, '
                                  'for at least end_hold_s'),
    **_HANDS_SHARED,
}
PALM_STROKE_CRITERIA_FIELDS = {
    'handshape, index_extension_max_rad, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad':
        'right hand 1: fingers.index mcp_palmar_flexion_rad and pip_flexion_rad at most index_extension_max_rad (the index straight), '
        'fingers.middle, ring and pinky at least the flexion minimums (closed)',
    'handshape_base, finger_extension_max_rad, finger_together_max_rad':
        'left hand B: left_fingers.<finger> mcp_palmar_flexion_rad and pip_flexion_rad at most finger_extension_max_rad and '
        'left_hand_mirrored.finger_spread_rad at most finger_together_max_rad',
    'base_palm_side_min': ('the left palm toward the right: left_hand_mirrored.palm_normal_body y at least base_palm_side_min (the '
                           'mirror image of a left palm facing the right faces the left)'),
    'contact_region, base_regions, contact_max_m, contact_min_s':
        'a contact: the smallest of hand_regions_m["<contact_region>|<region>"] over base_regions (the right fingers to the left palm '
        'or fingers) at most contact_max_m, with the handshapes and the left palm side held, for at least contact_min_s',
    'stroke_min_m, stroke_direction_body, stroke_direction_min, base_still_max_m':
        'within one contact, hand.palm_center_body_m reaches stroke_min_m from where it was when the contact began, its displacement '
        'along stroke_direction_body (body frame: [0, 0, -1] is straight down) with a cosine of at least stroke_direction_min, while '
        'the left palm centre stays within base_still_max_m of its own place then (the index moves along the palm)',
    **_HANDS_SHARED,
}
SITE_PALM_STROKE_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad':
        'right hand, index and middle fingers selected: fingers.index mcp_palmar_flexion_rad and pip_flexion_rad and fingers.middle '
        'pip_flexion_rad at most finger_extension_max_rad (the index straight, the middle finger straight at its middle joint; its '
        'knuckle is free), fingers.ring and pinky at least the flexion minimums (closed); the thumb is not scored',
    'handshape_base, base_palm_up_min':
        'left hand flat with its palm up: left_fingers.<finger> mcp_palmar_flexion_rad and pip_flexion_rad at most '
        'finger_extension_max_rad, and left_hand_mirrored.palm_normal_body z at least base_palm_up_min',
    'contact_site, contact_point, contact_normal_band_m, contact_lateral_max_m, site_contact_min_s':
        'the site contact: contact.site_offsets_m[contact_site][contact_point] with normal_m inside contact_normal_band_m and '
        'lateral_m at most contact_lateral_max_m, with the right handshape, for at least site_contact_min_s',
    'contact_max_m, contact_min_s':
        'the landing: index_middle_gap_m (the signed distance between the right index and middle fingers and the left palm or '
        'fingers, from their collider hulls) at most contact_max_m, with both handshapes and the left palm up, for at least '
        'contact_min_s',
    'stroke_gap_max_m, stroke_min_m, stroke_direction_min, base_still_max_m':
        'from the first moment of a landing, for as long as both handshapes and the left palm hold and index_middle_gap_m stays '
        'at most stroke_gap_max_m (the fingers stay over the left hand; lifting them away ends the stroke), '
        'contact.hand_points_body_m.index_tip moves at least stroke_min_m along the palm: its displacement since the landing '
        'began, less that of the left palm centre, at least stroke_min_m long and along the left fingers '
        '(left_hand_mirrored.metacarpal_body with its y negated, toward the left fingertips) with a cosine of at least '
        'stroke_direction_min, while the left palm centre stays within base_still_max_m of its own place then and moves less '
        'than the fingertip (the fingers move along the palm; slide_hand keeps them at the palm\'s height)',
    'transfer_max_s': 'the landing of the stroke begins after a site contact has ended, at most transfer_max_s later',
    **_HANDS_SHARED,
}
FOREARM_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad, finger_together_max_rad, thumb_extension_min_m':
        CIRCLE_CRITERIA_FIELDS['handshape, finger_extension_max_rad, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad, '
                               'finger_together_max_rad, thumb_extension_min_m'] + ' (the right hand; the left hand is not scored)',
    'forearm_across_min, forearm_level_max, wrist_y_max_m, forearm_height_m':
        'the base: from left_forearm_body_m (left elbow and wrist, body frame) the unit direction from elbow to wrist has y at most '
        '-forearm_across_min (across the body, toward the right) and |z| at most forearm_level_max (level); the wrist y is at most '
        'wrist_y_max_m (at or beyond the midline) and the mean z of elbow and wrist lies inside forearm_height_m',
    'near_forearm_max_m, above_axis_min_m, above_axis_max_m, forearm_margin_m':
        'over the forearm: with the base in place and the handshape held, a right hand region (palm, fingers, little_side, index_side, '
        'thumb) within near_forearm_max_m of the left forearm (hand_regions_m["<region>|forearm"]), hand.palm_center_body_m between '
        'above_axis_min_m and above_axis_max_m above the line from wrist to elbow, and its projection on that line between the wrist '
        'and the elbow (up to forearm_margin_m beyond either end)',
    'start_fraction_max, pass_fraction_min, pass_window_s':
        'a pass: over the forearm at most start_fraction_max of its length from the wrist, then within pass_window_s over it again at '
        'least pass_fraction_min of its length further toward the elbow, hand.palm_center_body_m itself having moved that far along '
        'the forearm (the forearm sliding under a still hand does not count)',
    **_HANDS_SHARED,
}
FOREARM_REST_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad, finger_together_max_rad':
        'right hand B: fingers.<finger>.mcp_palmar_flexion_rad and pip_flexion_rad at most finger_extension_max_rad and each '
        'finger_spread_rad at most finger_together_max_rad (the left hand is not scored)',
    'forearm_across_min, forearm_level_max, wrist_y_max_m, forearm_height_m':
        FOREARM_CRITERIA_FIELDS['forearm_across_min, forearm_level_max, wrist_y_max_m, forearm_height_m'],
    'palm_down_min': 'hand.palm_normal_body z at most -palm_down_min (the right palm down)',
    'contact_regions, contact_max_m, above_axis_min_m, along_min_fraction, forearm_margin_m':
        'on the forearm: with the base in place, hand_regions_m["<region>|forearm"] (a right region in contact_regions to the left '
        'forearm) at most contact_max_m, hand.palm_center_body_m at least above_axis_min_m above the line from wrist to elbow, and '
        'its projection on that line from along_min_fraction of the forearm length from the wrist to forearm_margin_m beyond the '
        'elbow (on the forearm, not on the left wrist or hand)',
    'contact_hold_min_s, rest_speed_max_m_s, rests_min':
        'a rest: on the forearm with the handshape and palm down for at least contact_hold_min_s, hand.palm_center_body_m moving at '
        'most rest_speed_max_m_s relative to the middle of the forearm; at least rests_min rests',
    'landing_drop_min_m, landing_window_s': ('a landing: within landing_window_s before the rest begins, hand.palm_center_body_m z was '
                                             'at least landing_drop_min_m higher (come down onto the forearm from above it)'),
    **_HANDS_SHARED,
}
WRIST_CROSS_CRITERIA_FIELDS = {
    'handshape, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad':
        'handshape unclosed (open hands, straight or loosely curved): fingers.<finger>.mcp_palmar_flexion_rad below '
        'finger_mcp_flexion_min_rad and pip_flexion_rad below finger_pip_flexion_min_rad for every finger (none closed); the left '
        'hand the same in left_fingers; the spread of the fingers and the thumbs are not scored',
    'contact_max_m, wrist_joint_distance_max_m':
        'the wrists together: wrists_gap_m (the signed distance between the wrist bodies of the two arms, from their collider '
        'hulls) at most contact_max_m and never below -hands_penetration_max_m, with the two wrist joints (wrists_body_m.right '
        'and wrists_body_m.left) at most wrist_joint_distance_max_m apart (the wrists meet, not the forearms behind them)',
    'inner_side_min':
        'the inner sides together: along the line from wrists_body_m.left to wrists_body_m.right, the left palm normal '
        '(left_hand_mirrored.palm_normal_body with its y sign flipped back) at least inner_side_min and hand.palm_normal_body at '
        'most -inner_side_min (with the right wrist lying on the left one: the left palm up and the right palm down)',
    'cross_min_rad':
        'the hands crossed: the angle between hand.metacarpal_body and the left metacarpal (left_hand_mirrored.metacarpal_body '
        'with its y sign flipped back) at least cross_min_rad',
    'location_box_body_m': 'wrists_body_m.left inside the box (in front of the abdomen or the lower chest, at the midline)',
    'contact_hold_min_s, rest_speed_max_m_s, holds_min':
        'a hold: all of the above for at least contact_hold_min_s, the right wrist joint moving at most rest_speed_max_m_s '
        'relative to the left one (touch and stay: hold after touch_hand); at least holds_min holds. Which wrist lies on the '
        'other and which way the fingers point are not scored',
    **_HANDS_SHARED,
}
BOOK_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad, finger_together_max_rad':
        'handshape B on both hands: fingers.<finger>.mcp_palmar_flexion_rad and pip_flexion_rad at most finger_extension_max_rad '
        'and finger_spread_rad at most finger_together_max_rad for every finger; the left hand the same in left_hand_mirrored',
    'closed_max_rad, open_min_rad':
        'each hand\'s opening: the angle of its palm normal from facing the other hand toward up, atan2(z, y) of '
        'hand.palm_normal_body (the left hand the same in left_hand_mirrored). Closed: both openings at most closed_max_rad; '
        'open: both at least open_min_rad',
    'contact_max_m': ('the little-finger edges together: hand_regions_m["little_side|little_side"] at most contact_max_m and '
                      'never deeper than hands_penetration_max_m'),
    'location_box_body_m': 'hand.palm_center_body_m inside the box; the left hand the same in left_hand_mirrored',
    'closed_hold_min_s, open_hold_min_s, open_within_s, openings_min':
        'an opening: closed (with the handshape, the edges together and in the box) for at least closed_hold_min_s, then open '
        'for at least open_hold_min_s (0: one measured frame), beginning within open_within_s, every frame between them with the '
        'handshape, the edges together and in the box; at least openings_min openings, each from a new closed hold',
    **_HANDS_SHARED,
}
ALTERNATE_CRITERIA_FIELDS = {
    'handshape, finger_extension_max_rad':
        'index and middle extended on both hands: fingers.index and fingers.middle mcp_palmar_flexion_rad and pip_flexion_rad at '
        'most finger_extension_max_rad (the other fingers and the thumb free); the left hand the same in left_fingers',
    'flat_min, turned_min': ('flat: hand.palm_normal_body z at most -flat_min (palm down); turned in: hand.palm_normal_body x at most '
                             '-turned_min (palm toward the body); the left hand the same in left_hand_mirrored'),
    'location_box_body_m': ('hand.palm_center_body_m inside the box; the left hand meets it as its mirror image in left_hand_mirrored '
                            '(its y, like the right hand\'s, is negative on its own side)'),
    'state_min_s, swap_gap_max_s, swaps_min':
        'a phase: for at least state_min_s one hand flat and the other turned in, both in the box with the handshape; a swap: the '
        'opposite phase begins within swap_gap_max_s after a phase ends; at least swaps_min swaps in a row (a wrist nod with hands '
        'both_opposite flexes one hand while it extends the other)',
    'hands_gap_min_m': _MIRROR_SHARED['hands_gap_min_m'],
    'penetration_max_m': _MIRROR_SHARED['penetration_max_m'],
    'final_hold_s, final_hold_speed_max_m_s, final_hold_angular_speed_max_rad_s':
        'over the last final_hold_s the palm centre and orientation of both hands stay below these speeds',
    'base_anchor_max_error_m, joint_limit_tolerance_rad, max_sample_gap_s': CONTACT_CRITERIA_FIELDS['base_anchor_max_error_m, joint_limit_tolerance_rad, max_sample_gap_s'],
}
MOTION_CRITERIA_FIELDS = {
    'handshape, contact_site, contact_point, contact_normal_band_m, contact_lateral_max_m, contact_min_s':
        'a contact counts while contact.site_offsets_m[contact_site][contact_point].normal_m is inside the band and its lateral_m '
        'is at most the maximum, with the handshape held, for at least contact_min_s',
    'index_extension_max_rad, finger_extension_max_rad, finger_mcp_flexion_min_rad, finger_pip_flexion_min_rad, finger_together_max_rad':
        'handshape 1: fingers.index.mcp_palmar_flexion_rad and pip_flexion_rad at most index_extension_max_rad, middle, ring and '
        'little at least the flexion minimums. Handshape H: index and middle at most finger_extension_max_rad, ring and little at '
        'least the flexion minimums, and the absolute value of contact.finger_spread_rad.index_middle at most finger_together_max_rad',
    'local_movement, twist_min_rad, twist_reversals_min, twist_reversal_min_rad':
        'forearm_twist: within one contact the hand turns about its finger axis (hand.palm_normal_body rotating about '
        'hand.metacarpal_body; the wrist skill with object twist turns it) over at least twist_min_rad and reverses direction at '
        'least twist_reversals_min times, a reversal counting after twist_reversal_min_rad of return',
    'flexion_finger, hand_still_max_m, flexion_span_min_rad, flexion_reversals_min, flexion_reversal_min_rad, flexion_run_min_s':
        'finger_flexion_in_place: at least one contact, and within one run of at least flexion_run_min_s in which hand.palm_center_body_m '
        'stays within hand_still_max_m of where it was at the first contact and the other fingers stay closed, '
        'fingers.<flexion_finger>.mcp_palmar_flexion_rad plus pip_flexion_rad spans at least flexion_span_min_rad and reverses '
        'direction at least flexion_reversals_min times (a reversal counts after flexion_reversal_min_rad of return); the fold skill '
        'with target half and the extend skill bend and straighten one finger while the hand stays',
    'flexion_fingers, flexion_min_rad, bend_onset_rad, brushes_min, brush_window_s, release_min_m':
        'finger_flexion: a brush is a contact after which fingers.<finger>.mcp_palmar_flexion_rad of a flexion finger rises '
        'bend_onset_rad above its value at the contact while normal_m is still below release_min_m, and every flexion finger then '
        'reaches flexion_min_rad within brush_window_s after the contact ends and before the next contact; at least brushes_min brushes',
    **{k: CONTACT_CRITERIA_FIELDS[k] for k in _SHARED if k != 'palm_axis, palm_axis_min'},
}
CONTACT_SKILLS = {
    **SKILLS,
    'wrist': SKILLS['wrist'] + (' While a hand point touches a site, the hand turns about that point: the arm keeps the point where it '
                                'is, and a turn the arm cannot follow, or one that would push the hand into the body, fails without moving.'),
    'spread': 'Spread the four fingers apart (target spread) or bring them together (target together) at their side knuckle joints. '
              'Fails without moving if a finger would enter the body.',
    # The site names come from the scene table, so a new site cannot be left out of the text (ear_right once was).
    'touch': f"Bring a hand point (target {', '.join(list(CONTACT_POINTS)[:-1])} or {list(CONTACT_POINTS)[-1]}; palm is the middle of the "
             'palm surface) onto a named body contact site (object '
             f"{', '.join(list(CONTACT_SITES)[:-1])} or {list(CONTACT_SITES)[-1]}) with the current hand orientation: approach 5 cm out along the "
             'surface normal, then move in to contact. Requires a prior place_hand. Unreachable requests, and poses or motions that '
             'would push a part of the hand more than penetration_max_m into the body (at the target or on the way), fail before that stage.',
    'release': 'Withdraw the touching hand point 5 cm out along the last contact site normal, keeping the hand orientation; '
               'refused if the withdrawal would sweep the hand into the body.',
    'slide': 'Slide the touching hand point along the body surface, 4 mm out, to another named contact site (object), keeping the '
             'hand orientation. Requires a current contact. Unreachable or body-penetrating paths fail before moving.',
}
# Mirrored two-handed signs: every action moves the right side, and the controller copies it onto the left side as its
# mirror image across the body midline (left arm joint = scene MIRROR_SIGNS x right arm joint, same finger joints).
# Self-contact is not simulated, so a motion that would bring the hands closer than HANDS_GAP_MIN_M is refused.
HANDS_GAP_MIN_M, HANDSHAPE_MIN_S = .04, .2
# Two-handed signs with hand contact: the physical motion ends up to about 1.2 mm deeper in the other hand than the kinematic
# prediction (HELP, YEAR and BEFORE controls and episodes, 2026-10-26; the HELP 344 episode failed at 10.1 mm on a 10.0 mm
# prediction). Motions are planned HANDS_GUARD_MARGIN_M inside the contract's bound, and a touch stops short of its site, by
# at most TOUCH_BACKOFF_MAX_M, where another part of the right hand would otherwise press in deeper than that.
# A landing from shoulder height ends further in than that (GRADUATE 398/399, 2026-11-06: planned at most 8 mm, measured 11.3,
# 12.2 and 13.6 mm on a 10 mm bound), so a contract may set a larger margin, criteria.hands_guard_margin_m, which also
# extends the touch back-off by the difference; the bound itself (hands_penetration_max_m) is unchanged.
HANDS_GUARD_MARGIN_M, TOUCH_BACKOFF_MAX_M, TOUCH_BACKOFF_STEP_M = .002, .01, .0005


def part_words(body):
    """A hand or forearm collider body (name without the side prefix) in words, for refusals that name the parts that meet."""
    if body == 'hand_C_MC':
        return 'palm'
    if body.startswith('thumb'):
        return 'thumb'
    for prefix, word in (('index', 'index'), ('middle', 'middle'), ('ring', 'ring'), ('pinky', 'little')):
        if body.startswith(prefix):
            return (f'{word}-finger edge of the palm' if body.endswith('_MC') else f'{word} knuckle' if 'MCP' in body
                    else f'{word} finger')
    return 'forearm'
# A whole hand formed in 0.2-0.3 s lags its drive targets (0.43 rad left after 0.25 s); the handshape skill then keeps the
# targets up to this long and reports the tracking error after it, so a quick opening is not reported as failed.
HANDSHAPE_SETTLE_S = .3
# The right-hand locations put mirrored hands too close together (palms up at chest height they overlap), so two-handed
# signs add locations farther from the midline: each hand in front of its own shoulder (MANY) or out to its side at
# waist height, where palm-up hands can move 8 cm in or out (WHAT).
MIRROR_LOCATIONS = {**CONTACT_LOCATIONS, 'neutral_space_shoulder_height_wide': (.26, -.16, 0.),
                    'neutral_space_waist_height_wide': (.26, -.24, -.25),
                    # In front of the waist, 4 cm to the hand's own side of the midline: a base hand for the other hand to land
                    # on (HELP: the left palm up there, fingers forward and toward the midline, takes the right fist from above).
                    'base_waist_center': (.30, -.04, -.25),
                    # In front of the lower chest on the hand's own side: where the right fist, fingers across and palm toward the
                    # body, starts above that base (the arm reaches this orientation only below chest height).
                    'neutral_space_lower_chest_height': (.24, -.06, -.15),
                    # 20 cm above the other hand's base_waist_center (4 cm past the midline): where a fist starts to come down onto
                    # that base. HELP version 1 started from neutral_space_lower_chest_height and landed from only 3.8 cm.
                    'over_base_waist_center': (.30, .04, -.05),
                    # In front of the lower chest, 3 cm to the hand's own side of the midline: a base fist for the other hand to
                    # circle and land on (YEAR: the left fist there, knuckles toward the midline, thumb side up).
                    'base_chest_center': (.24, -.03, -.15),
                    # 30 cm forward of the shoulders at the same place: a base hand far enough forward for the other hand to fit
                    # between it and the chest (BEFORE, variation 1: the right fingers against the palm side of the left fingers).
                    'base_chest_forward': (.30, -.03, -.15),
                    # In front of the lower chest, 12 cm to the hand's own side: the right hand's start beside that base.
                    'neutral_space_lower_chest_side': (.24, -.12, -.15),
                    # In front of the lower chest, 20 cm past the midline: a forearm held across the body as a base (COMPUTER,
                    # variation 0: the left hand there, fingers across and palm down, holds the forearm about 50 degrees across, which
                    # is about as far across as the G1 arm reaches).
                    'across_body_lower_chest': (.20, .20, -.12),
                    # In front of the body at shoulder height, 8 cm to the hand's own side: 8 cm above the wrist end of that
                    # forearm, where the right C hand waits before coming down onto it.
                    'over_forearm_base_wrist': (.20, -.08, .01)}
MIRROR_SKILLS = {
    **{k: v for k, v in CONTACT_SKILLS.items() if k not in ('touch', 'release', 'slide')},
    'place_hand': ('Move both hands: the right hand to a named body location (object) with a palm orientation (target), the left '
                   'hand to the mirror-image pose on the other side of the body. Unreachable requests fail without moving.'),
    'handshape': ('Form a named handshape with every finger of both hands at once, over duration_s (at least 0.2 s): object 5 '
                  '(fingers and thumb straight, fingers spread), S (fist, thumb across the fingers), B (fingers straight and '
                  'together, thumb beside the index) or 1 (index straight, the other fingers closed, thumb across).'),
}


class HandsTooClose(Exception):
    """A two-handed motion refused before it starts, because the two hands would meet."""


def contact_controls(site, wrong_site, point='thumb_tip'):
    """Scripted checker controls for a one-site repeated-contact sign; never Astra trials.

    Head sites use the vertical, palm-to-midline hand; the chest site uses the
    diagonal hand, the posture that reaches the sternum on this robot. The
    orientation control swaps to palm forward (head) or palm toward the body (chest).
    """
    five = [action('extend', f) for f in ('index', 'middle', 'ring', 'little', 'thumb')] + [action('spread', target='spread')]
    head = site in HEAD_SITES
    near = 'neutral_space_chin_height' if head else 'neutral_space_chest_height'
    palm, other = ('palm_contralateral', 'palm_forward') if head else ('fingers_up_left_palm_forward', 'fingers_up_left_palm_toward_body')
    place = action('place_hand', near, palm, 2.)
    taps = lambda where, what=point, n=2: [a for _ in range(n) for a in (action('touch', where, what, 1.), action('release', duration=.6))]
    closed = [action('extend', f) for f in ('index', 'middle', 'ring', 'little')] + [action('spread', target='together'), action('fold', 'thumb')]
    return {
        'positive': five + [place] + taps(site) + FINISH,
        'no_action': [action('done')],
        'static_near_site': five + [place, action('hold', duration=2.)] + FINISH,
        'wrong_handshape_s': HANDSHAPE_S + [place] + taps(site) + FINISH,
        'wrong_handshape_closed': closed + [place] + taps(site) + FINISH,
        'wrong_location': five + [place] + taps(wrong_site) + FINISH,
        'wrong_contact_point': five + [place] + taps(site, 'index_tip') + FINISH,
        'single_contact': five + [place] + taps(site, n=1) + FINISH,
        'wrong_orientation': five + [action('place_hand', near, other, 2.)] + taps(site) + FINISH,
    }


CONTACT_CONTROL_NAMES = tuple(contact_controls('chin', 'forehead'))

HANDSHAPE_5 = [action('extend', f) for f in ('index', 'middle', 'ring', 'little', 'thumb')] + [action('spread', target='spread')]
# ASL-LEX A for WOMAN's second form: four fingers closed, the selected thumb open.
HANDSHAPE_A = [action('fold', f) for f in ('index', 'middle', 'ring', 'little')] + [action('thumb', target='extended')]
HANDSHAPE_1 = [action('fold', f) for f in ('middle', 'ring', 'little')] + [action('extend', 'index'), action('thumb', target='across_fingers')]
# G (GRADUATE): the index straight, the thumb straight beside it (on the emulator its tip 4.5 cm out, thumb.cross_m 0.025 against
# the 1 hand's -0.015), the other fingers closed.
HANDSHAPE_G = [action('fold', f) for f in ('middle', 'ring', 'little')] + [action('extend', 'index'), action('thumb', target='beside_index')]
# I (THIN, variation 0; ASL-LEX i): the little finger straight, the index, middle and ring fingers closed, the thumb across them.
HANDSHAPE_I = [action('fold', f) for f in ('index', 'middle', 'ring')] + [action('extend', 'little'), action('thumb', target='across_fingers')]
# ASL-LEX open H for CANDY (candy_2): index and middle extended side by side, ring and little closed, thumb open.
HANDSHAPE_H = [action('fold', f) for f in ('ring', 'little')] + [action('extend', f) for f in ('index', 'middle')] + [
    action('spread', target='together'), action('thumb', target='extended')]
HANDSHAPE_V = HANDSHAPE_H[:4] + [action('spread', target='spread'), action('thumb', target='extended')]  # H fingers spread: a control
# ASL-LEX open B (BED, TABLE): the four fingers extended and together, the thumb alongside.
HANDSHAPE_B = [action('extend', f) for f in ('index', 'middle', 'ring', 'little')] + [
    action('spread', target='together'), action('thumb', target='beside_index')]
# Curved 5 (BOWLING): the four fingers spread and bent halfway, the thumb open.
HANDSHAPE_C5 = [action('spread', target='spread')] + [action('fold', f, 'half') for f in ('index', 'middle', 'ring', 'little')] + [
    action('thumb', target='extended')]
# C (COMPUTER): the four fingers together and bent halfway, the thumb open.
HANDSHAPE_C = [action('spread', target='together')] + [action('fold', f, 'half') for f in ('index', 'middle', 'ring', 'little')] + [
    action('thumb', target='extended')]


def _finger_targets(actions):
    """Right-hand finger joint targets that a list of finger actions leaves, starting from the open hand (all zero):
    the values the fold, extend, spread and thumb skills command."""
    q = {f'right_{KEYS[f]}_{j}': 0. for f in FINGERS[1:] for j in (*CLOSED, 'MCP_AA')}
    q.update({f'right_thumb_{j}': v for j, v in zip(THUMB_JOINTS, THUMB['extended'])})
    for a in actions:
        skill, obj, target = a['skill'], a['object'], a['target']
        if skill in ('fold', 'extend') and obj == 'thumb':
            q.update({f'right_thumb_{j}': v for j, v in zip(THUMB_JOINTS, THUMB_FOLD if skill == 'fold' else THUMB['extended'])})
        elif skill in ('fold', 'extend'):
            q.update({f'right_{KEYS[obj]}_{j}': (v * (.5 if target == 'half' else 1.) if skill == 'fold' else 0.) for j, v in CLOSED.items()})
        elif skill == 'spread':
            q.update({f'right_{k}_MCP_AA': v for k, v in SPREAD[target].items()})
        elif skill == 'thumb':
            q.update({f'right_thumb_{j}': v for j, v in zip(THUMB_JOINTS, THUMB[target])})
    return q


# Whole-hand targets of the handshape skill (mirrored two-handed signs only): what the finger skills command for that hand.
HANDSHAPE_TARGETS = {'5': _finger_targets(HANDSHAPE_5), 'S': _finger_targets(HANDSHAPE_S), 'B': _finger_targets(HANDSHAPE_B),
                     '1': _finger_targets(HANDSHAPE_1)}
# Independent two-handed signs (contract hands 'two'): the hands skill chooses which hand the following actions move. A
# left-hand action runs the right-hand skill on the mirror-image robot (right and left arm and finger joints exchanged,
# arm joints by the scene MIRROR_SIGNS), so the left hand takes the mirror image of the named right-hand pose or motion;
# with both hands selected the two motions run at once.
HAND_SELECTIONS = ('right', 'left', 'both_mirrored', 'both_opposite')
SIDED_SKILLS = ('place_hand', 'move', 'wrist', 'fold', 'extend', 'thumb', 'spread', 'handshape')
OPPOSITE_MOVES = {'up': 'down', 'down': 'up', 'forward': 'backward', 'backward': 'forward',
                  'toward_midline': 'away_from_midline', 'away_from_midline': 'toward_midline'}
OPPOSITE_WRIST = {'positive_small': 'negative_small', 'negative_small': 'positive_small', 'positive_large': 'negative_large',
                  'negative_large': 'positive_large', 'neutral': 'neutral'}
TWO_HANDSHAPE_TARGETS = {**HANDSHAPE_TARGETS, 'A': _finger_targets(HANDSHAPE_A), 'C': _finger_targets(HANDSHAPE_C)}
# G only for the contracts that score a G hand (GRADUATE); the other two-hand contracts keep TWO_HANDSHAPE_TARGETS and the
# handshape text of TWO_HAND_SKILLS unchanged.
G_HANDSHAPE_TARGETS = {**TWO_HANDSHAPE_TARGETS, 'G': _finger_targets(HANDSHAPE_G)}
# I only for the contracts that score I hands (THIN, variation 0), with one more left site: the underside of the left
# little-finger edge, where the right little fingertip touches it from below. The other contracts keep their handshapes,
# sites and skill texts unchanged.
I_HANDSHAPE_TARGETS = {**TWO_HANDSHAPE_TARGETS, 'I': _finger_targets(HANDSHAPE_I)}
I_LEFT_SITES = {'left_little_bottom': ('little_side', 'down')}
# Locations for those contracts only (chosen on the kinematic emulator, 2026-11-07; the G1 holds an I hand across in front of
# the face only palm down). base_nose_height_across: 16 cm above the shoulders (nose height), 6 cm past the midline, where the left hand
# lies across palm down, its little finger the front edge pointing to the right. under_base_nose_height: 4 cm below the place where
# an upright right I hand touches that little finger from below, 9 cm to the right of the midline; an 8 cm move down from there
# ends about 12 cm below the touch (a move translates the last placement).
I_LOCATIONS = {'base_nose_height_across': (.22, .06, .16), 'under_base_nose_height': (.22, -.09, -.044)}
# F (FAMILY; ASL-LEX f) only for the contracts that score F hands: the index curved onto the thumb tip, the other three fingers
# straight and spread. The thumb joints put the thumb tip on the index tip (fingertip link origins together) with the index
# at 0.628 of its closed angles, found by optimising the thumb joints within their limits on the kinematic model (2026-11-07).
F_HANDSHAPE_TARGETS = {**TWO_HANDSHAPE_TARGETS, 'F': {**_finger_targets(HANDSHAPE_5), 'right_index_MCP_AA': 0.,
                                                    **{f'right_index_{j}': v * .628 for j, v in CLOSED.items()},
                                                    **{f'right_thumb_{j}': v for j, v in zip(THUMB_JOINTS, (.95, -.301, .705, -.168, 1.111))}}}
# Their locations (kinematic emulator, 2026-11-07): mirrored F hands palms forward with the index-thumb sides touching at the
# midline (together_upper_chest, 6.2 mm apart), out to the sides palms toward the midline (apart_chest_height_wide; turning the palms there keeps
# the wrists on one branch, a turn to palms toward the body there leaves them at their limits and the way in swings the hands
# through each other), and in front of the chest palms toward the body with the little-finger sides touching (together_lower_chest, 2.8 mm).
F_LOCATIONS = {'together_upper_chest': (.26, -.068, -.02), 'apart_chest_height_wide': (.26, -.15, -.04), 'together_lower_chest': (.24, -.09, -.08)}
# Hand-hand contact (two-handed contracts with hand_contact): the right hand touches a site on the left hand. A left site is
# the middle of a left region's outer face along a direction (the left palm's outward normal, or body up); the right hand
# touches it with the point of a right region that faces it. Contact is geometric (collider hulls): the articulation does
# not resolve self-contact, so a motion that would push one hand or forearm into the other is refused.
LEFT_SITES = {'left_palm': ('palm', 'palmar'), 'left_fingers': ('fingers', 'palmar'), 'left_fist_top': ('index_side', 'up')}
RIGHT_TOUCH_REGIONS = ('palm', 'fingers', 'little_side', 'index_side')
TWO_HAND_SKILLS = {
    **{k: v for k, v in CONTACT_SKILLS.items() if k not in ('touch', 'release', 'slide')},
    'hands': ('Choose the hand or hands that the following actions move (object): right; left; both_mirrored (the left hand '
              'makes the mirror image of each action across the body midline); both_opposite (as both_mirrored, but the left '
              'hand moves and turns the opposite way: move forward moves the left hand backward and a positive wrist turn turns '
              'it negative, so the hands alternate). The choice holds until the next hands action; an episode starts with right, '
              'the left hand resting at the side. A left-hand action uses the right-hand names as their mirror image: a location '
              'lies as far left of the midline as the named one lies right of it, palm_contralateral turns the left palm toward '
              'the right, and away_from_midline moves the left hand to the left.'),
    'place_hand': ('Move the selected hand or hands to a named body location (object) with a palm orientation (target); with both '
                   'selected, the left hand takes the mirror-image pose. Arm joint drives follow an IK solution; unreachable requests, '
                   'placements that would push a hand into the body, and motions that would bring the hands within 4 cm of each '
                   'other fail without moving.'),
    'handshape': ('Form a named handshape with every finger of the selected hand or hands at once, over duration_s (at least 0.2 s): '
                  'object 5 (fingers and thumb straight, fingers spread), S (fist, thumb across the fingers), B (fingers straight and '
                  'together, thumb beside the index), 1 (index straight, the other fingers closed, thumb across), A (fist, the thumb '
                  'open beside it, not across the fingers) or C (the four fingers together and bent halfway, the thumb open).'),
}
TWO_HAND_CONTACT_SKILLS = {
    **TWO_HAND_SKILLS,
    'place_hand': TWO_HAND_SKILLS['place_hand'].replace('and motions that would bring the hands within 4 cm of each other',
                                                        'and motions that would push one hand or forearm more than '
                                                        'hands_penetration_max_m less the planning margin kept for the physical motion '
                                                        '(2 mm, or the contract\'s hands_guard_margin_m) into the '
                                                        'other (the refusal names the two parts that would meet)'),
    'touch_hand': ('Bring the right hand onto a site of the left hand (object: left_palm, the middle of the left palm; left_fingers, '
                   'the palm side of the left fingers; left_fist_top, the top of the left hand), touching it with a part of the right '
                   'hand (target: palm, fingers, little_side, the little-finger edge, or index_side, the index and thumb edge), keeping '
                   'the right hand\'s orientation: approach 5 cm out from the site, then move in to contact: the chosen part stops 4 mm '
                   'out from the site, or up to 1 cm earlier where another part of the right hand would otherwise press into the left '
                   'hand deeper than motions may (hands_penetration_max_m less the planning margin: 2 mm, or the contract\'s '
                   'hands_guard_margin_m, which extends that 1 cm by the difference); the result then gives stopped_short_m and the '
                   'parts that met. The right hand must be placed first; the left hand stays where it is. Unreachable requests and '
                   'motions that would push a hand into the body or into the other hand fail before that stage; the refusal names the '
                   'two parts that would meet.'),
    'release_hand': 'Withdraw the right hand 5 cm out from the left-hand site it touches, keeping its orientation.',
}
# Left-forearm sites, offered only to the families scored on the forearm (TABLE): the top of the left forearm above the point
# this fraction of the way from the wrist (wrist_yaw_link origin) to the elbow (elbow_link origin), body up as its normal. The
# other two-hand contact contracts keep LEFT_SITES and the touch_hand text above unchanged. Half way: the G1 reaches the TABLE
# pose only at the edge of its range (2026-11-06, the right B hand palm down from over the wrist end). At half way the physical
# positive control passed, its right wrist 9.3 mm into the left elbow at the deepest (limit 10 mm; 4.4 mm on the kinematic
# emulator). Nearer the elbow, as in both TABLE examples, the physical touch was refused because the right hand would enter the
# body: 11 mm at 0.55, 18 mm at 0.65, 34 mm at 0.8 (limit 10 mm), although the emulator kept it 15 to 31 mm clear.
FOREARM_SITES = {'left_forearm': .5}
FOREARM_SITE_FAMILIES = ('two_hand_forearm_rest',)
FOREARM_SITE_TEXT = ('left_fist_top, the top of the left hand; left_forearm, the top of the left forearm half way from the wrist to '
                     'the elbow)')
FOREARM_REST_SKILLS = {
    **TWO_HAND_CONTACT_SKILLS,
    'touch_hand': TWO_HAND_CONTACT_SKILLS['touch_hand'].replace('onto a site of the left hand (object:', 'onto a site of the left hand '
                                                                'or forearm (object:').replace('left_fist_top, the top of the left hand)',
                                                                                               FOREARM_SITE_TEXT),
    'release_hand': TWO_HAND_CONTACT_SKILLS['release_hand'].replace('left-hand site', 'left-hand or forearm site'),
}
assert all(FOREARM_REST_SKILLS[k] != TWO_HAND_CONTACT_SKILLS[k] for k in ('touch_hand', 'release_hand'))
# TID AILE (two_hand_wrist_cross): one wrist laid on the other. left_wrist is the top of the left forearm at its wrist joint
# (the forearm site at fraction 0: with the left palm up, the inner side of the wrist); the right part that meets it is the
# wrist (the vertex of the right wrist bodies, WRIST_BODIES, that faces the site: with the right palm down, its inner side).
# Site and part are offered to that family only; every other two-hand contract keeps its sites, parts and skill texts.
WRIST_SITES = {'left_wrist': 0.}
WRIST_SITE_FAMILIES = ('two_hand_wrist_cross',)
WRIST_TOUCH_REGIONS = ('wrist',)
WRIST_CROSS_SKILLS = {
    **TWO_HAND_CONTACT_SKILLS,
    'touch_hand': TWO_HAND_CONTACT_SKILLS['touch_hand'].replace(
        'onto a site of the left hand (object:', 'onto a site of the left hand or wrist (object:').replace(
        'left_fist_top, the top of the left hand)', 'left_fist_top, the top of the left hand; left_wrist, the top of the left '
        'wrist at its joint, which is its inner side when the left palm is up)').replace(
        'little_side, the little-finger edge, or index_side, the index and thumb edge)', 'little_side, the little-finger edge, '
        'index_side, the index and thumb edge, or wrist, the side of the right wrist that faces the site: its inner side when the '
        'right palm is down)'),
    'release_hand': TWO_HAND_CONTACT_SKILLS['release_hand'].replace('left-hand site', 'left-hand or wrist site'),
}
assert all(WRIST_CROSS_SKILLS[k] != TWO_HAND_CONTACT_SKILLS[k] and WRIST_CROSS_SKILLS[k].count('wrist') >= 1 for k in ('touch_hand', 'release_hand'))
assert WRIST_CROSS_SKILLS['touch_hand'].count('left_wrist') == 1 and WRIST_CROSS_SKILLS['touch_hand'].count('or wrist, the side') == 1
G_HANDSHAPE_SKILLS = {
    **TWO_HAND_CONTACT_SKILLS,
    'handshape': TWO_HAND_CONTACT_SKILLS['handshape'].replace(
        ' or C (the four fingers together and bent halfway, the thumb open).',
        ', C (the four fingers together and bent halfway, the thumb open) or G (the index straight, the thumb straight beside it, '
        'the other fingers closed).'),
}
assert G_HANDSHAPE_SKILLS['handshape'] != TWO_HAND_CONTACT_SKILLS['handshape']
# WHAT (variation 0): the right index brushes down across the left palm. A move translates the last placement, so after a
# touch it leaves the palm; slide_hand keeps the touching point on the left hand's surface. Offered only to the palm-stroke
# family; the other two-hand contracts keep their skills unchanged.
PALM_STROKE_FAMILIES = ('two_hand_palm_stroke',)
PALM_STROKE_SKILLS = {
    **TWO_HAND_CONTACT_SKILLS,
    'slide_hand': ('After touch_hand, slide the right hand\'s touching point along the left hand\'s surface, keeping its distance '
                   'from the surface (4 mm) and the right hand\'s orientation: object a body direction (up, down, forward, backward, '
                   'toward_midline, away_from_midline; its part across the touched surface is dropped), target small (4 cm) or large '
                   '(8 cm). Past the edge of the touched part the point carries on in the same plane, so the contact ends there. A '
                   'slide whose path would push a hand into the body or into the other hand deeper than motions may '
                   '(hands_penetration_max_m less the planning margin) fails before moving; the refusal names the two parts.'),
}
# SECRETARY: the right index fingertip on the cheek, then the right index and middle fingers on the left palm, drawn along it
# toward its fingertips. The family keeps the palm-stroke skills and adds, for itself only: the body-site touch and release of
# the one-hand contact contracts (the right hand's; they run unchanged in a two-hand scene), the H hand, and one more part of
# the right hand for touch_hand, index_middle: under a level hand the closed ring and little fingers stand lower than the two
# straight ones and would be the part of 'fingers' that lands.
SITE_PALM_STROKE_FAMILIES = ('two_hand_site_palm_stroke',)
WRITING_TOUCH_REGIONS = ('index_middle',)
H_HANDSHAPE_TARGETS = {**TWO_HANDSHAPE_TARGETS, 'H': _finger_targets(HANDSHAPE_H)}
SITE_PALM_STROKE_SKILLS = {
    **PALM_STROKE_SKILLS,
    'handshape': PALM_STROKE_SKILLS['handshape'].replace(
        ' or C (the four fingers together and bent halfway, the thumb open).',
        ', C (the four fingers together and bent halfway, the thumb open) or H (the index and middle fingers straight and together, '
        'the ring and little fingers closed, the thumb open).'),
    'touch': CONTACT_SKILLS['touch'] + ' Always the right hand, whichever hand is selected; the left hand stays where it is.',
    'release': CONTACT_SKILLS['release'] + ' Always the right hand.',
    'touch_hand': PALM_STROKE_SKILLS['touch_hand'].replace(
        'little_side, the little-finger edge, or index_side, the index and thumb edge)',
        'little_side, the little-finger edge, index_side, the index and thumb edge, or index_middle, the index and middle fingers '
        'alone)'),
}
assert all(SITE_PALM_STROKE_SKILLS[k] != PALM_STROKE_SKILLS[k] for k in ('handshape', 'touch_hand'))
BOOK_SKILLS = {
    **{k: v for k, v in TWO_HAND_CONTACT_SKILLS.items() if k not in ('touch_hand', 'release_hand')},
    'hinge': ('Turn both hands together about their little-finger edges, like the two covers of a book (both hands selected '
              'with both_mirrored and placed at book_waist_center with book_closed first): object open (the palms turn up) or '
              'close (the palms turn toward each other, as far as the thumb bases allow); target small (10 degrees for each '
              'hand), large (30 degrees) or full (to the end). Each 10-degree step is a placement of both hands with the checks '
              'of place_hand; a refused step stops the turn there and the result gives the opening reached. Each hand turns '
              'between 20 degrees (closed as far as it goes) and 90 degrees (palm up) from facing the other hand.'),
}
assert SITE_PALM_STROKE_SKILLS['touch_hand'].count('index_middle') == 1 and SITE_PALM_STROKE_SKILLS['handshape'].count(' or H (') == 1
I_HANDSHAPE_SKILLS = {
    **TWO_HAND_CONTACT_SKILLS,
    'handshape': TWO_HAND_CONTACT_SKILLS['handshape'].replace(
        ' or C (the four fingers together and bent halfway, the thumb open).',
        ', C (the four fingers together and bent halfway, the thumb open) or I (the little finger straight, the other fingers '
        'closed, the thumb across them).'),
    'touch_hand': TWO_HAND_CONTACT_SKILLS['touch_hand'].replace(
        'left_fist_top, the top of the left hand)',
        'left_fist_top, the top of the left hand; left_little_bottom, the underside of the left little-finger edge, touched from '
        'below)'),
}
assert all(I_HANDSHAPE_SKILLS[k] != TWO_HAND_CONTACT_SKILLS[k] for k in ('handshape', 'touch_hand'))
F_HANDSHAPE_SKILLS = {
    **TWO_HAND_CONTACT_SKILLS,
    'handshape': TWO_HAND_CONTACT_SKILLS['handshape'].replace(
        ' or C (the four fingers together and bent halfway, the thumb open).',
        ', C (the four fingers together and bent halfway, the thumb open) or F (the index curved onto the thumb tip, a ring; '
        'the middle, ring and little fingers straight and spread).'),
}
assert F_HANDSHAPE_SKILLS['handshape'] != TWO_HAND_CONTACT_SKILLS['handshape']


def sequence_controls(steps, wrong_site, point='thumb_tip'):
    """Scripted checker controls for a two-site contact sequence; never Astra trials.

    Each visit forms the step's handshape, places the hand as in contact_controls
    (vertical palm-to-midline hand at head sites, diagonal hand at the chest),
    touches the site with the point and releases it. An index-tip contract uses the
    BLACK hand across the face at head sites: with the index up, a 1 hand touching
    the chin or the side of the head buries the closed fingers 37-43 mm in the head hull.
    """
    shapes, other = {'5': HANDSHAPE_5, 'A': HANDSHAPE_A, '1': HANDSHAPE_1}, {'5': 'A', 'A': '5', '1': '5'}
    wrong_point = 'index_tip' if point == 'thumb_tip' else 'thumb_tip'
    head_palm = 'index_across_palm_down' if point == 'index_tip' else 'palm_contralateral'
    (first, form1), (second, form2) = ((s['site'], s['handshape']) for s in steps)

    def place(site):
        head = site in HEAD_SITES
        return action('place_hand', 'neutral_space_chin_height' if head else 'neutral_space_chest_height',
                      head_palm if head else 'fingers_up_left_palm_forward', 2.)

    def visit(site, form, what=point, shape=None):  # shape=[] keeps the current handshape
        return (shapes[form] if shape is None else shape) + [place(site), action('touch', site, what, 1.), action('release', duration=.6)]

    closed = [action('extend', f) for f in ('index', 'middle', 'ring', 'little')] + [action('spread', target='together'), action('fold', 'thumb')]
    return {
        'positive': visit(first, form1) + visit(second, form2) + FINISH,
        'no_action': [action('done')],
        'static_near_sites': shapes[form1] + [place(first), action('hold', duration=1.5)] + shapes[form2] + [place(second), action('hold', duration=1.5)] + FINISH,
        'first_site_only': visit(first, form1) + FINISH,
        'second_site_only': visit(second, form2) + FINISH,
        'reversed_order': visit(second, form2) + visit(first, form1) + FINISH,
        'swapped_first_handshape': visit(first, other[form1]) + visit(second, form2) + FINISH,
        'wrong_handshape_closed': visit(first, form1, shape=closed) + visit(second, form2, shape=[]) + FINISH,
        'wrong_contact_point': visit(first, form1, wrong_point) + visit(second, form2, wrong_point) + FINISH,
        'wrong_location': visit(wrong_site, form1) + visit(second, form2) + FINISH,
    }


SEQUENCE_CONTROL_NAMES = tuple(sequence_controls([{'site': 'chin', 'handshape': '5'}, {'site': 'chest', 'handshape': '5'}], 'forehead'))
def stroke_controls(start, end, point='index_tip'):
    """Scripted checker controls for an index stroke across the forehead (BLACK); never Astra trials."""
    place = action('place_hand', 'neutral_space_forehead_height', 'index_across_palm_down', 2.)

    def stroke(a, b, shape=HANDSHAPE_1, where=place):
        return shape + [where, action('touch', a, point, 1.), action('slide', b, point, 1.5), action('release', duration=.6)]

    low = action('place_hand', 'neutral_space_chin_height', 'index_across_palm_down', 2.)
    away = action('move', 'away_from_midline', 'large', 1.)
    return {
        'positive': stroke(start, end) + FINISH,
        'no_action': [action('done')],
        'static_touch': HANDSHAPE_1 + [place, action('touch', start, point, 1.), action('hold', duration=1.5), action('release', duration=.6)] + FINISH,
        'reversed_stroke': stroke(end, start) + FINISH,
        'wrong_handshape_5': stroke(start, end, shape=HANDSHAPE_5) + FINISH,
        'wrong_handshape_closed': stroke(start, end, shape=HANDSHAPE_S) + FINISH,
        'wrong_location': stroke('chin', 'cheek_right', where=low) + FINISH,
        'hover_stroke': HANDSHAPE_1 + [place, away, away] + FINISH,
    }


STROKE_CONTROL_NAMES = tuple(stroke_controls('forehead_left', 'temple_right'))
STROKE_GUARD_SITES = ('chin', 'cheek_right')  # the wrong-location stroke


def motion_controls(c, wrong_site):
    """Scripted checker controls for a one-site contact with a local movement (CANDY); never Astra trials.

    The hand lies across the face as for BLACK, so only the index side meets the head.
    forearm_twist: the index tip rests on the site while the wrist turns +small, -small,
    +small and back. finger_flexion: twice, the fingertips touch the site and the selected
    fingers bend before the hand returns to its placement and forms the handshape again.
    """
    site, point, form = c['contact_site'], c['contact_point'], c['handshape']
    shapes = {'1': HANDSHAPE_1, 'H': HANDSHAPE_H}
    place = lambda: action('place_hand', 'neutral_space_chin_height', 'index_across_palm_down', 2.)
    if c['local_movement'] == 'forearm_twist':
        turns = lambda *targets: [action('wrist', 'twist', t, .6) for t in targets]
        twist = lambda: turns('positive_small', 'negative_small', 'positive_small', 'neutral')
        closed = [action('extend', f) for f in ('index', 'middle', 'ring', 'little')] + [action('spread', target='together'), action('fold', 'thumb')]

        def visit(where=site, what=point, moves=None):
            return [place(), action('touch', where, what, 1.), *(moves or twist()), action('release', duration=.6)]
        return {
            'positive': shapes[form] + visit() + FINISH,
            'no_action': [action('done')],
            'static_touch': shapes[form] + visit(moves=[action('hold', duration=2.)]) + FINISH,
            'single_twist': shapes[form] + visit(moves=turns('positive_small', 'neutral')) + FINISH,
            'twist_without_contact': shapes[form] + [place(), *twist()] + FINISH,
            'wrong_handshape_5': HANDSHAPE_5 + visit() + FINISH,
            'wrong_handshape_closed': closed + visit() + FINISH,
            'wrong_location': shapes[form] + visit(where=wrong_site) + FINISH,
            'wrong_contact_point': shapes[form] + visit(what='thumb_tip' if point == 'index_tip' else 'index_tip') + FINISH,
        }
    skill_name = {'pinky': 'little'}  # the metrics call the little finger pinky
    if c['local_movement'] == 'finger_flexion_in_place':
        finger = skill_name.get(c['flexion_finger'], c['flexion_finger'])
        cycle = lambda n=2: [a for _ in range(n) for a in (action('fold', finger, 'half'), action('extend', finger))]
        visit = lambda where=site, moves=None: [place(), action('touch', where, point, 1.), *(moves if moves is not None else cycle())]
        return {
            'positive': shapes[form] + visit() + FINISH,
            'no_action': [action('done')],
            'static_touch': shapes[form] + visit(moves=[action('hold', duration=2.)]) + FINISH,
            'single_bend': shapes[form] + visit(moves=cycle(1)) + FINISH,
            'bend_without_contact': shapes[form] + [place(), *cycle()] + FINISH,
            'wrong_handshape_h': HANDSHAPE_H + visit() + FINISH,
            'wrong_location': shapes[form] + visit(where=wrong_site) + FINISH,
            'wrong_motion_twist': shapes[form] + visit(moves=[action('wrist', 'twist', t, .6) for t in ('positive_small', 'negative_small', 'neutral')]) + FINISH,
        }
    bend = lambda: [action('fold', skill_name.get(f, f)) for f in c['flexion_fingers']]

    def brush(shape, where=site, release_first=False):
        # Withdraw by re-placing: release would carry the bent fingers into the hull bridge in front of the mouth.
        return [action('touch', where, point, 1.), *([action('release', duration=.6)] if release_first else []), *bend(), place(), *shape]
    taps = [a for _ in range(2) for a in (action('touch', site, point, 1.), action('release', duration=.6))]
    own = shapes[form]
    return {
        'positive': own + [place()] + brush(own) + brush(own) + FINISH,
        'no_action': [action('done')],
        'static_touch': own + [place()] + taps + FINISH,
        'single_brush': own + [place()] + brush(own) + FINISH,
        'flex_without_contact': own + [place()] + bend() + own + bend() + own + FINISH,
        'flex_after_release': own + [place()] + brush(own, release_first=True) + brush(own, release_first=True) + FINISH,
        'wrong_handshape_1': HANDSHAPE_1 + [place()] + brush(HANDSHAPE_1) + brush(HANDSHAPE_1) + FINISH,
        'wrong_handshape_v': HANDSHAPE_V + [place()] + brush(HANDSHAPE_V) + brush(HANDSHAPE_V) + FINISH,
        'wrong_location': own + [place()] + brush(own, wrong_site) + brush(own, wrong_site) + FINISH,
    }


MOTION_CONTROL_NAMES = tuple(dict.fromkeys([
    *motion_controls({'contact_site': 'cheek_right', 'contact_point': 'index_tip', 'handshape': '1', 'local_movement': 'forearm_twist'}, 'chin'),
    *motion_controls({'contact_site': 'chin', 'contact_point': 'index_tip', 'handshape': 'H', 'local_movement': 'finger_flexion',
                      'flexion_fingers': ['index', 'middle']}, 'forehead'),
    *motion_controls({'contact_site': 'chin', 'contact_point': 'index_tip', 'handshape': '1', 'local_movement': 'finger_flexion_in_place',
                      'flexion_finger': 'index'}, 'forehead')]))


def site_contact_controls(c, wrong_site, placement):
    """Scripted checker controls for a one-site contact with a named hand point (BED: the palm on the side of the head);
    never Astra trials.

    placement is the contract's control_placement (location, palm orientation and a wrong orientation); the model
    request does not carry it. Each control touches min_contacts times unless it tests the count.
    """
    site, point, form, n = c['contact_site'], c['contact_point'], c['handshape'], c['min_contacts']
    own = {'B': HANDSHAPE_B, '5': HANDSHAPE_5}[form]
    wrong = placement.get('wrong_location_placement', placement)
    place = lambda orientation=None: action('place_hand', placement['location'], orientation or placement['orientation'], 2.)
    taps = lambda where=site, what=point, k=n: [a for _ in range(k) for a in (action('touch', where, what, 1.), action('hold', duration=.8),
                                                                               action('release', duration=.6))]
    return {
        'positive': own + [place()] + taps() + FINISH,
        'no_action': [action('done')],
        'static_near_site': own + [place(), action('hold', duration=2.)] + FINISH,
        'single_contact': own + [place()] + taps(k=1) + FINISH,
        'wrong_handshape_5': HANDSHAPE_5 + [place()] + taps() + FINISH,
        'wrong_handshape_s': HANDSHAPE_S + [place()] + taps() + FINISH,
        'wrong_location': own + [action('place_hand', wrong['location'], wrong['orientation'], 2.)] + taps(where=wrong_site) + FINISH,
        'wrong_contact_point': own + [place()] + taps(what='index_tip' if point == 'palm' else 'palm') + FINISH,
        'wrong_orientation': own + [place(placement['wrong_orientation'])] + taps() + FINISH,
    }


SITE_CONTROL_NAMES = tuple(site_contact_controls(
    {'contact_site': 'ear_right', 'contact_point': 'palm', 'handshape': 'B', 'min_contacts': 1}, 'chin',
    {'location': 'beside_head_right', 'orientation': 'palm_contralateral', 'wrong_orientation': 'palm_forward'}))


def swing_controls(placement):
    """Scripted checker controls for a neutral-space swing (BOWLING); never Astra trials. placement is the contract's
    control_placement (start and end locations and palm orientations), which the model request does not carry."""
    back = lambda: action('place_hand', placement['start'], placement['start_orientation'], 1.5)
    to = lambda where=None, palm=None: action('place_hand', where or placement['end'], palm or placement['end_orientation'], 1.2)
    curve = [action('fold', f, 'half') for f in ('index', 'middle', 'ring', 'little')]
    return {
        'positive': HANDSHAPE_C5 + [back(), to()] + FINISH,
        'no_action': [action('done')],
        'static_in_front': HANDSHAPE_5 + [to()] + curve + [action('hold', duration=1.5)] + FINISH,
        'reversed_swing': HANDSHAPE_C5 + [to(), back()] + FINISH,
        'palm_down_swing': HANDSHAPE_C5 + [back(), to(palm='palm_down')] + FINISH,
        'wrong_handshape_5': HANDSHAPE_5 + [back(), to()] + FINISH,
        'wrong_handshape_s': HANDSHAPE_S + [back(), to()] + FINISH,
        'flat_swing': HANDSHAPE_C5 + [back(), to(where=placement['flat_end'])] + FINISH,
        'high_swing': HANDSHAPE_C5 + [back(), to(where=placement['high_end'])] + FINISH,
    }


SWING_CONTROL_NAMES = tuple(swing_controls({'start': 'beside_hip_right', 'start_orientation': 'palm_down', 'end': 'neutral_space_chest_height',
                                            'end_orientation': 'palm_up', 'flat_end': 'neutral_space_waist_height',
                                            'high_end': 'neutral_space_shoulder_height'}))


def twist_controls(placement):
    """Scripted checker controls for a forearm twist in neutral space (FINISH, one-handed); never Astra trials.
    placement is the contract's control_placement, which the model request does not carry."""
    place = lambda where=None: action('place_hand', where or placement['location'], placement['orientation'], 2.)
    turn = lambda *targets: [action('wrist', 'twist', t, .6) for t in targets]
    return {
        'positive': HANDSHAPE_5 + [place()] + turn('positive_large') + FINISH,
        'no_action': [action('done')],
        'static_in_place': HANDSHAPE_5 + [place(), action('hold', duration=2.)] + FINISH,
        'small_twist': HANDSHAPE_5 + [place()] + turn('positive_small') + FINISH,
        'wrong_handshape_s': HANDSHAPE_S + [place()] + turn('positive_large') + FINISH,
        'wrong_location': HANDSHAPE_5 + [place(placement['wrong_location'])] + turn('positive_large') + FINISH,
        'wrong_motion_nod': HANDSHAPE_5 + [place()] + [action('wrist', 'nod', t, .6) for t in ('positive_large', 'neutral')] + FINISH,
        'wrong_motion_wave': HANDSHAPE_5 + [place()] + [action('wrist', 'wave', t, .6) for t in ('positive_large', 'neutral')] + FINISH,
    }


TWIST_CONTROL_NAMES = tuple(twist_controls({'location': 'neutral_space_shoulder_height', 'orientation': 'palm_contralateral',
                                            'wrong_location': 'neutral_space_chest_height'}))


def opening_controls(placement):
    """Scripted checker controls for both fists opening together into 5 hands (MANY); never Astra trials.

    placement is the contract's control_placement, which the model request does not carry. right_hand_only switches
    the mirroring off (a control-only switch the model cannot use), so the left hand stays at rest.
    """
    place = lambda where=None, palm=None: action('place_hand', where or placement['location'], palm or placement['orientation'], 2.)
    shape = lambda name, seconds=.25: action('handshape', name, duration=seconds)
    fist = [shape('S', 1.), place(), action('hold', duration=.5)]
    wrong = placement['wrong_location_placement']
    return {
        'positive': fist + [shape('5'), action('hold', duration=.5)] + FINISH,
        'no_action': [action('done')],
        'static_fists': fist + [action('hold', duration=1.)] + FINISH,
        'static_open': [shape('5', 1.), place(), action('hold', duration=1.5)] + FINISH,
        'closing': [shape('5', 1.), place(), action('hold', duration=.5), shape('S'), action('hold', duration=.5)] + FINISH,
        'slow_opening': fist + HANDSHAPE_5 + FINISH,
        'open_together': fist + [shape('B'), action('hold', duration=.5)] + FINISH,
        'wrong_location': [shape('S', 1.), place(wrong['location'], wrong['orientation']), action('hold', duration=.5), shape('5'),
                           action('hold', duration=.5)] + FINISH,
        'right_hand_only': [action('mirror', 'off')] + fist + [shape('5'), action('hold', duration=.5)] + FINISH,
    }


OPENING_CONTROL_NAMES = tuple(opening_controls({'location': 'neutral_space_shoulder_height_wide', 'orientation': 'palm_forward',
                                                'wrong_location_placement': {'location': 'neutral_space_waist_height_wide',
                                                                             'orientation': 'palm_up'}}))


def shake_controls(placement):
    """Scripted checker controls for both 5 hands, palms up, moving in and out together (WHAT, variation 1); never
    Astra trials. placement is the contract's control_placement; right_hand_only switches the mirroring off."""
    place = lambda where=None, palm=None: action('place_hand', where or placement['location'], palm or placement['orientation'], 2.)
    shake = lambda out='away_from_midline', back='toward_midline', size='large': [action('move', out, size, .6), action('move', back, size, .6)]
    five = [action('handshape', '5', duration=1.)]
    return {
        'positive': five + [place()] + shake() + FINISH,
        'no_action': [action('done')],
        'static_palms_up': five + [place(), action('hold', duration=1.5)] + FINISH,
        'one_way': five + [place(), action('move', 'away_from_midline', 'large', .6)] + FINISH,
        'small_shake': five + [place()] + shake(size='small') + FINISH,
        'palms_down': five + [place(palm='palm_down')] + shake() + FINISH,
        'wrong_handshape_s': [action('handshape', 'S', duration=1.), place()] + shake() + FINISH,
        'wrong_location': five + [place(placement['wrong_location'])] + shake() + FINISH,
        'forward_back_shake': five + [place()] + shake('forward', 'backward') + FINISH,
        'right_hand_only': [action('mirror', 'off')] + five + [place()] + shake() + FINISH,
    }


SHAKE_CONTROL_NAMES = tuple(shake_controls({'location': 'neutral_space_waist_height_wide', 'orientation': 'palm_up',
                                            'wrong_location': 'neutral_space_shoulder_height_wide'}))


def lower_controls(placement):
    """Scripted checker controls for both 5 hands, palms up, lowered together from shoulder height (TID AGIR, 'heavy'); never
    Astra trials. placement is the contract's control_placement; right_hand_only switches the mirroring off."""
    place = lambda where=None, palm=None: action('place_hand', where or placement['location'], palm or placement['orientation'], 2.)
    move = lambda way, n=3, size='large': [action('move', way, size, .6)] * n
    five, hold = [action('handshape', '5', duration=1.)], [action('hold', duration=.5)]
    return {
        'positive': five + [place()] + hold + move('down') + FINISH,
        # As the independent examples: the palms toward the body at shoulder height, turned up while lowering.
        'positive_palms_toward_body_first': (five + [place(), place(palm=placement['start_orientation'])] + hold
                                             + [place(placement['low_location'])] + FINISH),
        'no_action': [action('done')],
        'static_high': five + [place(), action('hold', duration=2.)] + FINISH,
        'starts_low': five + [place(placement['low_location']), action('hold', duration=2.)] + FINISH,
        'raised_instead': five + [place(placement['low_location'])] + hold + move('up') + FINISH,
        'small_drop': five + [place()] + hold + move('down', 1) + FINISH,
        'lowered_and_raised_again': five + [place()] + hold + move('down') + hold + move('up') + FINISH,
        'palms_down': five + [place(palm=placement['wrong_orientation'])] + hold + move('down') + FINISH,
        'wrong_handshape_s': [action('handshape', 'S', duration=1.), place()] + hold + move('down') + FINISH,
        'sideways_instead': five + [place()] + hold + move('away_from_midline', 2) + FINISH,
        'right_hand_only': [action('mirror', 'off')] + five + [place()] + hold + move('down') + FINISH,
    }


LOWER_CONTROL_NAMES = tuple(lower_controls({'location': 'shoulder_height_forward_wide', 'orientation': 'palm_up',
                                            'start_orientation': 'fingers_up_palm_back_left', 'low_location': 'abdomen_height_forward_wide',
                                            'wrong_orientation': 'palm_down'}))

# Separate prospective persona-control hypothesis; never part of the task's
# historical calibration set or model skill list. Authored primitives only.
HISTORY_AMPLITUDE_CONTROL_NAMES = ('history_amplitude_repeated_lowering', 'history_amplitude_wide_lowering')


def history_amplitude_controls(contract):
    candidate = contract.get('source_persona_candidate', {}).get('criterion', {})
    if candidate.get('schema') not in ('sign_history_amplitude.v1', 'sign_history_amplitude.v2') or candidate.get('clip_id') not in (214, 294):
        return {}
    if contract.get('family') != 'two_hand_lower':
        raise ValueError('The prospective repeated-lowering control requires the unchanged AGIR task')
    placement = contract['control_placement']
    move = lambda way: [action('move', way, 'large', .6) for _ in range(3)]
    hold = [action('hold', duration=.5)]
    sequence = [action('handshape', '5', duration=1.),
                action('place_hand', placement['location'], placement['orientation'], 2.)] + hold
    if candidate['clip_id'] == 294:
        # Authored before294 outputs: widen by two existing8 cm steps inside
        # the unchanged location box, then finish the original lowering.
        wide = [action('move', 'away_from_midline', 'large', .6) for _ in range(2)]
        return {'history_amplitude_wide_lowering': sequence + wide + hold + move('down') + FINISH}
    # Two extra 24 cm down/up excursions, then the original downward ending.
    # The source path bound is frozen independently. Task PASS and amplitude
    # FAIL are prospective hypotheses, not assumed from commanded positions.
    sequence += (move('down') + hold + move('up') + hold) * 2
    return {'history_amplitude_repeated_lowering': sequence + move('down') + FINISH}


def circle_controls(placement):
    """Scripted checker controls for a hand circling in a location (COMPUTER, one-handed variation); never Astra trials.
    placement is the contract's control_placement, which the model request does not carry. Every placement is followed by a
    0.5 s hold: version 2 counts the loops from the first standstill inside the box."""
    place = lambda where=None: [action('place_hand', where or placement['location'], placement['orientation'], 2.), action('hold', duration=.5)]
    # 1 s per 4 cm step, so the drives complete each square: with 0.5 s steps the first physical pass of the version-2 positive
    # measured 2.03 reference loops for its two loops, while the model's 1.1 to 1.4 s steps measured the ideal 2.56.
    loop = lambda *directions: [action('move', d, 'small', 1.) for d in directions]
    frontal = ('up', 'toward_midline', 'down', 'away_from_midline')
    return {
        'positive': HANDSHAPE_C + place() + loop(*frontal) + loop(*frontal) + FINISH,
        'no_action': [action('done')],
        'static_in_place': HANDSHAPE_C + place() + [action('hold', duration=2.)] + FINISH,
        'half_loop': HANDSHAPE_C + place() + loop(*frontal[:2]) + FINISH,
        'line_only': HANDSHAPE_C + place() + loop('up', 'down', 'up', 'down') + FINISH,
        'wrong_plane': HANDSHAPE_C + place() + loop('forward', 'toward_midline', 'backward', 'away_from_midline') * 2 + FINISH,
        'wrong_handshape_5': HANDSHAPE_5 + place() + loop(*frontal) + loop(*frontal) + FINISH,
        'wrong_handshape_s': HANDSHAPE_S + place() + loop(*frontal) + loop(*frontal) + FINISH,
        'wrong_location': HANDSHAPE_C + place(placement['wrong_location']) + loop(*frontal) + loop(*frontal) + FINISH,
    }


CIRCLE_CONTROL_NAMES = tuple(circle_controls({'location': 'beside_head_eye', 'orientation': 'palm_contralateral',
                                              'wrong_location': 'neutral_space_chest_height'}))


def location_hold_controls(placement):
    """Scripted checker controls for a handshape held at a body location (BEFORE variation 0: a 10 hand at the right shoulder);
    never Astra trials. placement is the contract's control_placement, which the model request does not carry."""
    place = lambda where=None, palm=None: action('place_hand', where or placement['location'], palm or placement['orientation'], 2.)
    hold = [action('hold', duration=1.)]
    thumb_in = HANDSHAPE_A[:4] + [action('fold', 'thumb')]
    return {
        'positive': HANDSHAPE_A + [place()] + hold + FINISH,
        'no_action': [action('done')],
        'brief_visit': HANDSHAPE_A + [place(), place(placement['wrong_location'])] + hold + FINISH,
        # An S or 1 hand at the shoulder is refused (the thumb or index would enter the body): B and a fist with the thumb in reach it.
        'wrong_handshape_b': HANDSHAPE_B + [place()] + hold + FINISH,
        'wrong_handshape_thumb_in': thumb_in + [place()] + hold + FINISH,
        'wrong_location': HANDSHAPE_A + [place(placement['wrong_location'])] + hold + FINISH,
        'wrong_orientation': HANDSHAPE_A + [place(palm=placement['wrong_orientation'])] + hold + FINISH,
    }


# Hand poses in front of the face, each offered only to the family scored there.
# HOT (site_turn_away): in_front_of_mouth is the palm centre 11 cm in front of the mouth site and about 7.5 cm below it. A curved
# hand placed there with fingers_up_palm_toward_face holds its index tip about 2 cm in front of the mouth point, the other
# fingertips toward the non-dominant cheek. That palm faces the face turned 15 degrees toward the midline; squarely toward the
# face the arm reaches no pose with a fingertip at the mouth.
# ORANGE (site_squeeze): close_in_front_of_mouth is the palm centre 4 cm in front of the mouth site, 2 cm to the dominant side
# and 1 cm below it. A fist placed there with palm_contralateral has its thumb side toward the face and the base of its thumb
# about 6 mm from the head collider. With the thumb extended that pose would put the thumb 4 to 6 cm into the head, so it is
# reached with the thumb across the fingers.
FACE_LOCATIONS = {'site_turn_away': {'in_front_of_mouth': (.17, .015, .034)},
                  'site_squeeze': {'close_in_front_of_mouth': (.1, -.02, .1)}}
FACE_ORIENTATIONS = {'site_turn_away': {'fingers_up_palm_toward_face': ((0., 0., 1.), (-.96593, .25882, 0.))},
                     'site_squeeze': {}}
# Hand poses in front of the trunk for the Turkish Sign Language (AUTSL) families, offered in the same way.
# ACIKMAK (neutral_shake): abdomen_height_right is the palm centre 26 cm below the shoulder line, 22 cm forward, 10 cm to the
# dominant side. A flat hand placed there with fingers_across_palm_up can move 8 cm toward the midline and back at that height.
# AFIYET OLSUN (site_offer) needs no pose of its own: touch chest palm lays the palm on the chest site from touch_chest.
# AGIR (two_hand_lower, both hands mirrored): shoulder_height_forward_wide and abdomen_height_forward_wide, 24 cm apart in
# height, 30 cm forward and 14 cm from the midline: palm-up hands reach every height in between there, so move down lowers them.
FACE_LOCATIONS.update({'neutral_shake': {'abdomen_height_right': (.22, -.10, -.26)},
                       'two_hand_lower': {'shoulder_height_forward_wide': (.30, -.14, 0.), 'abdomen_height_forward_wide': (.30, -.14, -.24)}})
FACE_ORIENTATIONS.update({'neutral_shake': {}, 'two_hand_lower': {}})
# AILE (two_hand_wrist_cross, two hands with contact): crossed_abdomen is the palm centre 22 cm below the shoulder line, 30 cm
# forward and 6 cm past the midline; over_crossed_abdomen lies 16 cm above it. The left hand at crossed_abdomen with
# fingers_forward_left_palm_up and the right hand over it with fingers_forward_left_palm_down (fingers forward and 45 degrees
# toward the other side) have their wrist joints one above the other at the midline, the hands crossed at a right angle;
# touch_hand left_wrist wrist then lays the right wrist on the left one. Nearer the body or higher, the forearms meet first
# (kinematic emulator, 2026-11-11).
FACE_LOCATIONS['two_hand_wrist_cross'] = {'crossed_abdomen': (.30, .06, -.22), 'over_crossed_abdomen': (.30, .06, -.06)}
FACE_ORIENTATIONS['two_hand_wrist_cross'] = {'fingers_forward_left_palm_down': ((.70710678, .70710678, 0.), (0., 0., -1.))}
# SECRETARY (two_hand_site_palm_stroke, two hands with contact): two orientations with the fingers pointing 45 degrees down,
# the palm down and toward the wrist side, so that the tips of the straight index and middle fingers are the lowest part of
# an H hand (under a level hand the closed ring and little fingers are): fingers forward and down, or across the body and down.
FACE_LOCATIONS['two_hand_site_palm_stroke'] = {}
FACE_ORIENTATIONS['two_hand_site_palm_stroke'] = {
    'fingers_forward_down_palm_down': ((.70710678, 0., -.70710678), (-.70710678, 0., -.70710678)),
    'fingers_across_down_palm_down': ((0., .70710678, -.70710678), (0., -.70710678, -.70710678))}
# THIN, the one-handed form of clip 351 (neutral_stroke_down): midline_chin_height is the palm centre 10 cm above the shoulder
# line, 20 cm forward and 2 cm to the dominant side of the midline, where the right arm holds an upright I hand with
# palm_contralateral and can lower it 24 cm (palm_toward_body is out of reach there; 4 cm further forward the third 8 cm step
# down is refused; kinematic emulator, 2026-11-12). midline_lower_chest_height lies 24 cm below it, beside_chin_height 20 cm
# further to the dominant side.
FACE_LOCATIONS['neutral_stroke_down'] = {'midline_chin_height': (.20, -.02, .10), 'midline_lower_chest_height': (.20, -.02, -.14),
                                         'beside_chin_height': (.24, -.22, .10)}
FACE_ORIENTATIONS['neutral_stroke_down'] = {}
# BOOK (WLASL variation 0; ASL-LEX A_01_027: two open B hands, symmetrical, a curved movement, repeated, with contact): the
# hands palm to palm open like a book about their little-finger edges until the palms face up. On the G1 + Sharpa hands the
# palms cannot close (palm to palm the thumb bases meet 34 to 39 mm deep), and in front of the chest the forearms of the
# open hands meet; held level at the waist, fingers forward, the book opens from 40 degrees (each hand 20 degrees from
# facing the other) to flat, the little-finger edges staying 0 to 7 mm apart (kinematic emulator, 2026-11-13). The right
# hand turns about its little-finger edge, BOOK_EDGE_BODY_M; the left hand is its mirror image. place_hand offers the closed
# book (book_waist_center, book_closed); the hinge skill goes through the poses book_<degrees> in BOOK_STEP_DEG steps.
BOOK_EDGE_BODY_M = (.31, -.02, -.25)
BOOK_EDGE_OFFSET_M = .04
BOOK_STEP_DEG = 10
BOOK_DEGREES = tuple(range(20, 91, BOOK_STEP_DEG))
BOOK_HINGE_STEPS = {'small': 1, 'large': 3, 'full': len(BOOK_DEGREES)}


def book_pose(degrees):
    """The right hand's palm centre (body frame) and (metacarpal, palm) directions with the hand turned `degrees` from facing
    the other hand toward palm up, about its little-finger edge: fingers forward, the edge below the palm at 0 degrees."""
    t = np.radians(degrees)
    m, below, y, z = np.array([1., 0., 0.]), np.array([0., 0., -1.]), np.array([0., 1., 0.]), np.array([0., 0., 1.])
    to_edge = np.cos(t) * below + np.sin(t) * y
    palm = np.cos(t) * y + np.sin(t) * z
    center = np.asarray(BOOK_EDGE_BODY_M) - BOOK_EDGE_OFFSET_M * to_edge
    return tuple(float(v) for v in center), (tuple(float(v) for v in m), tuple(float(v) for v in palm))


BOOK_POSES = {f'book_{d}': book_pose(d) for d in BOOK_DEGREES}
FACE_LOCATIONS['two_hand_book'] = {'book_waist_center': BOOK_POSES['book_20'][0]}
FACE_ORIENTATIONS['two_hand_book'] = {'book_closed': BOOK_POSES['book_20'][1]}
BOOK_FAMILIES = ('two_hand_book',)
FACE_FAMILIES = tuple(FACE_LOCATIONS)


def turn_away_controls(placement):
    """Scripted checker controls for a curved hand held at the mouth, palm toward the face, then turned away and carried off
    (HOT); never Astra trials. placement is the contract's control_placement, which the model request does not carry."""
    at = lambda where=None, palm=None: action('place_hand', where or placement['location'], palm or placement['orientation'], 2.)
    off = action('place_hand', placement['away_location'], placement['away_orientation'], 1.5)
    hold = [action('hold', duration=.5)]
    return {
        'positive': HANDSHAPE_C5 + [at()] + hold + [off] + FINISH,
        'no_action': [action('done')],
        'static_at_site': HANDSHAPE_C5 + [at(), action('hold', duration=2.)] + FINISH,
        'leave_without_turning': HANDSHAPE_C5 + [at()] + hold + [action('move', 'forward', 'large', .8)] * 2 + FINISH,
        'small_turn_in_place': HANDSHAPE_C5 + [at()] + hold + [action('wrist', 'twist', 'negative_large', .8)] + FINISH,
        'turned_away_from_the_start': HANDSHAPE_C5 + [at(palm=placement['wrong_orientation'])] + hold + [off] + FINISH,
        'wrong_location': HANDSHAPE_C5 + [at(placement['wrong_location'])] + hold + [off] + FINISH,
        'wrong_handshape_5': HANDSHAPE_5 + [at()] + hold + [off] + FINISH,
        'wrong_handshape_s': HANDSHAPE_S + [at()] + hold + [off] + FINISH,
        'reversed_order': HANDSHAPE_C5 + [off] + hold + [at(), action('hold', duration=1.)] + FINISH,
    }


def lateral_shake_controls(placement):
    """Scripted checker controls for one flat hand, palm up, moved from side to side at abdomen height (TID ACIKMAK, 'hungry');
    never Astra trials. placement is the contract's control_placement, which the model request does not carry."""
    place = lambda where=None, palm=None: action('place_hand', where or placement['location'], palm or placement['orientation'], 2.)
    shake = lambda out='toward_midline', back='away_from_midline', size='large': [action('move', out, size, .6), action('move', back, size, .6)]
    depth = [place(placement['depth_location'], placement['depth_orientation'])]
    return {
        'positive': HANDSHAPE_B + [place()] + shake() + FINISH,
        # The same movement with the fingers forward: the direction of the fingers is not scored.
        'positive_fingers_forward': HANDSHAPE_B + depth + shake() + FINISH,
        'no_action': [action('done')],
        'static_palm_up': HANDSHAPE_B + [place(), action('hold', duration=1.5)] + FINISH,
        'one_way': HANDSHAPE_B + [place(), action('move', 'toward_midline', 'large', .6)] + FINISH,
        'small_shake': HANDSHAPE_B + [place()] + shake(size='small') + FINISH,
        'palm_down': HANDSHAPE_B + [place(palm=placement['wrong_orientation'])] + shake() + FINISH,
        'wrong_handshape_s': HANDSHAPE_S + [place()] + shake() + FINISH,
        'wrong_location': HANDSHAPE_B + [place(placement['wrong_location'], placement['wrong_location_orientation'])] + shake() + FINISH,
        'forward_back_shake': HANDSHAPE_B + depth + shake('backward', 'forward') + FINISH,
    }


LATERAL_SHAKE_CONTROL_NAMES = tuple(lateral_shake_controls({
    'location': 'abdomen_height_right', 'orientation': 'fingers_across_palm_up', 'wrong_orientation': 'fingers_across_palm_down',
    'wrong_location': 'neutral_space_shoulder_height', 'wrong_location_orientation': 'palm_up',
    'depth_location': 'neutral_space_waist_height', 'depth_orientation': 'palm_up'}))


def palm_offer_controls(placement):
    """Scripted checker controls for an open hand laid with its palm on the chest, then carried forward palm up (TID AFIYET
    OLSUN, 'enjoy your meal'); never Astra trials. placement is the contract's control_placement, which the model request
    does not carry. The thumb is out: beside the index it stands in front of the palm and touch refuses the palm contact."""
    near = lambda where=None, palm=None: action('place_hand', where or placement['location'], palm or placement['orientation'], 2.)
    offer = lambda where=None, palm=None: action('place_hand', where or placement['offer_location'], palm or placement['offer_orientation'], 1.5)
    lay = lambda point=None, where=None, palm=None: [near(where, palm), action('touch', placement['site'], point or placement['point'], 1.),
                                                     action('hold', duration=.4)]
    hold = [action('hold', duration=.5)]
    return {
        'positive': OPEN_FLAT + lay() + [offer()] + FINISH,
        'no_action': [action('done')],
        'static_on_site': OPEN_FLAT + lay() + [action('hold', duration=1.5)] + FINISH,
        'offer_without_the_chest': OPEN_FLAT + [offer()] + hold + FINISH,
        'near_without_touching': OPEN_FLAT + [near()] + hold + [offer()] + FINISH,
        # The index tip on the site, palm down; released before the offer (turning the palm up at the chest would enter the body).
        'fingertip_on_site': (OPEN_FLAT + lay(placement['wrong_point'], placement['wrong_point_location'], placement['wrong_point_orientation'])
                              + [action('release', duration=.6), offer()] + FINISH),
        'forward_palm_not_up': OPEN_FLAT + lay() + [offer(palm=placement['wrong_offer_orientation'])] + FINISH,
        'returns_to_the_chest': OPEN_FLAT + lay() + [offer()] + hold + lay() + FINISH,
        'reversed_order': OPEN_FLAT + [offer()] + hold + lay() + [action('hold', duration=.6)] + FINISH,
        # A fist cannot be laid on the chest by its palm, so the hand closes on the way: carried out, closed, then turned palm up.
        'closes_before_offering': OPEN_FLAT + lay() + [offer(palm=placement['orientation'])] + HANDSHAPE_S + [offer()] + FINISH,
        'wrong_location': OPEN_FLAT + [near(placement['wrong_location'])] + hold + [offer()] + FINISH,
    }


# An open flat hand with the thumb out (the open hand of the AFIYET OLSUN examples): the four fingers straight and together.
OPEN_FLAT = [action('extend', f) for f in ('index', 'middle', 'ring', 'little')] + [action('spread', target='together'),
                                                                                   action('thumb', target='extended')]
PALM_OFFER_CONTROL_NAMES = tuple(palm_offer_controls({
    'site': 'chest', 'point': 'palm', 'wrong_point': 'index_tip', 'wrong_point_location': 'neutral_space_chest_height',
    'wrong_point_orientation': 'index_across_palm_down',
    'location': 'touch_chest', 'orientation': 'palm_toward_body',
    'offer_location': 'neutral_space_chest_height', 'offer_orientation': 'palm_up', 'wrong_offer_orientation': 'palm_contralateral',
    'wrong_location': 'touch_forehead'}))


def stroke_down_controls(placement):
    """Scripted checker controls for one I hand held in front of the body's midline and drawn straight down (THIN, the
    one-handed form of clip 351); never Astra trials. placement is the contract's control_placement (the start, its
    orientation, the number of 8 cm steps down, a low start and a start off the midline), which the model request does not
    carry."""
    place = lambda where=None: action('place_hand', where or placement['location'], placement['orientation'], 2.)
    steps = lambda direction='down', n=None, size='large': [action('move', direction, size, .6) for _ in range(n or placement['steps'])]
    return {
        'positive': HANDSHAPE_I + [place()] + steps() + FINISH,
        'no_action': [action('done')],
        'hold_without_stroke': HANDSHAPE_I + [place(), action('hold', duration=1.5)] + FINISH,
        'short_stroke': HANDSHAPE_I + [place()] + steps(n=1, size='small') + FINISH,
        'upward_stroke': HANDSHAPE_I + [place(placement['low_location'])] + steps('up') + FINISH,
        'down_and_back': HANDSHAPE_I + [place()] + steps() + steps('up') + FINISH,
        'sideways_stroke': HANDSHAPE_I + [place()] + steps('away_from_midline') + FINISH,
        'off_midline': HANDSHAPE_I + [place(placement['side_location'])] + steps() + FINISH,
        'wrong_handshape_1': HANDSHAPE_1 + [place()] + steps() + FINISH,
        'wrong_handshape_s': HANDSHAPE_S + [place()] + steps() + FINISH,
    }


STROKE_DOWN_CONTROL_NAMES = tuple(stroke_down_controls({'location': 'rest', 'orientation': 'palm_down', 'steps': 1, 'low_location': 'rest',
                                                        'side_location': 'rest'}))


def point_stroke_controls(placement):
    """Scripted checker controls for the index tip laid at the eye site and drawn down the cheek (TID AGLAMAK, 'cry'); never
    Astra trials. placement is the contract's control_placement, which the model request does not carry. The hand lies across
    the face as for BLACK and THIN, so only the index tip meets the head."""
    place = lambda: action('place_hand', placement['location'], placement['orientation'], 2.)
    touch = lambda where=None: action('touch', where or placement['start'], placement['point'], 1.)
    slide = lambda where=None: action('slide', where or placement['end'], placement['point'], 1.5)
    release = action('release', duration=.6)
    return {
        'positive': HANDSHAPE_1 + [place(), touch(), slide(), release] + FINISH,
        # The handshape of the dictionary entry: index and middle finger.
        'positive_two_fingers': HANDSHAPE_H + [place(), touch(), slide(), release] + FINISH,
        'no_action': [action('done')],
        'touch_only': HANDSHAPE_1 + [place(), touch(), action('hold', duration=1.5), release] + FINISH,
        'stroke_without_contact': HANDSHAPE_1 + [place(), action('place_hand', placement['low_location'], placement['orientation'], 1.5)] + FINISH,
        'upward_stroke': HANDSHAPE_1 + [place(), touch(placement['end']), slide(placement['start']), release] + FINISH,
        # Across the face to the nose, where the tip stays: 3 cm sideways and 2 cm lower. Released there, the tip backs off along
        # the normal of the nose site, which points a little down; in the physical control of 2026-11-11 that brought it to a
        # drop of 3.0 cm, 3.0 cm to the side, exactly the bounds, and the stroke counted.
        'sideways_stroke': HANDSHAPE_1 + [place(), touch(), slide(placement['side_site'])] + FINISH,
        'wrong_start': HANDSHAPE_1 + [place(), touch(placement['wrong_start']), slide(placement['wrong_end']), release] + FINISH,
        'wrong_handshape_5': HANDSHAPE_5 + [place(), touch(), slide(), release] + FINISH,
    }


POINT_STROKE_CONTROL_NAMES = tuple(point_stroke_controls({
    'point': 'index_tip', 'start': 'eye_right', 'end': 'cheek_right', 'side_site': 'nose', 'wrong_start': 'chin', 'wrong_end': 'chest',
    'location': 'neutral_space_chin_height', 'orientation': 'index_across_palm_down', 'low_location': 'neutral_space_chest_height'}))


def site_carry_controls(placement):
    """Scripted checker controls for the thumb of a fist laid on the chin, then carried away thumb up (TID ABI, 'older
    brother'); never Astra trials. placement is the contract's control_placement, which the model request does not carry."""
    near = lambda where=None, palm=None: action('place_hand', where or placement['location'], palm or placement['orientation'], 2.)
    away = lambda where=None, palm=None: action('place_hand', where or placement['away_location'], palm or placement['away_orientation'], 1.5)
    lay = lambda site=None: [near(), action('touch', site or placement['site'], placement['point'], 1.), action('hold', duration=.4)]
    hold = [action('hold', duration=.5)]
    return {
        'positive': HANDSHAPE_A + lay() + [away()] + FINISH,
        'no_action': [action('done')],
        'static_on_site': HANDSHAPE_A + lay() + [action('hold', duration=1.5)] + FINISH,
        'carry_without_the_site': HANDSHAPE_A + [near()] + hold + [away()] + FINISH,
        # release backs the point 5 cm off the site: away from it, but not carried.
        'small_carry': HANDSHAPE_A + lay() + [action('release', duration=.6)] + FINISH,
        'raised_instead': HANDSHAPE_A + lay() + [away(placement['raised_location'])] + FINISH,
        # Released first: turning the hand over at the chin would sweep it into the body.
        'thumb_not_up': HANDSHAPE_A + lay() + [action('release', duration=.6), away(palm=placement['wrong_away_orientation'])] + FINISH,
        'returns_to_the_site': HANDSHAPE_A + lay() + [away()] + hold + lay() + FINISH,
        'reversed_order': HANDSHAPE_A + [away()] + hold + lay() + [action('hold', duration=.6)] + FINISH,
        'wrong_handshape_5': HANDSHAPE_5 + lay() + [away()] + FINISH,
        'wrong_location': HANDSHAPE_A + lay(placement['wrong_site']) + [away()] + FINISH,
    }


SITE_CARRY_CONTROL_NAMES = tuple(site_carry_controls({
    'site': 'chin', 'point': 'thumb_tip', 'wrong_site': 'forehead', 'location': 'neutral_space_chin_height', 'orientation': 'palm_contralateral',
    'away_location': 'neutral_space_shoulder_height', 'away_orientation': 'palm_contralateral',
    'raised_location': 'neutral_space_forehead_height', 'wrong_away_orientation': 'index_across_palm_down'}))


def wrist_cross_controls(placement):
    """Scripted checker controls for the right wrist laid on the left one, the hands crossed, palms opposed (TID AILE,
    'family'); never Astra trials. placement is the contract's control_placement (the left base, the right start above it and
    the poses of the near misses), which the model request does not carry. The right hand goes to its start first: from rest,
    the left hand's way to the midline crosses the place of the resting right hand."""
    base, start, shape = placement['base'], placement['start'], placement['handshape']
    right = lambda hand=shape, palm=None: [action('hands', 'right'), action('handshape', hand, duration=.3),
                                           action('place_hand', start['location'], palm or start['orientation'], 2.)]
    left = lambda hand=shape, palm=None: [action('hands', 'left'), action('handshape', hand, duration=.3),
                                          action('place_hand', base['location'], palm or base['orientation'], 2.)]
    lay = lambda site=placement['site'], part=placement['part']: [action('hands', 'right'), action('touch_hand', site, part, 1.)]
    hold = [action('hold', duration=.6)]
    return {
        'positive': right() + left() + lay() + hold + FINISH,
        'no_action': [action('done')],
        'hover_without_contact': right() + left() + [action('hold', duration=1.6)] + FINISH,
        'brief_touch': right() + left() + lay() + [action('release_hand', duration=.6)] + FINISH,
        # The left palm down: the right wrist lies on the back of the left one, the inner sides are not together.
        'left_palm_down': right() + left(palm=placement['wrong_base_orientation']) + lay() + hold + FINISH,
        # The left hand pointing forward under the right one: the wrists together, the hands only 45 degrees apart. (With both
        # hands pointing forward the forearms meet before the wrists do.)
        'crossed_too_little': right() + left(palm=placement['shallow_base_orientation']) + lay() + hold + FINISH,
        # The right wrist on the left palm: the hands cross, but the wrists are a hand's length apart.
        'wrist_on_palm': right() + left() + lay(placement['palm_site']) + hold + FINISH,
        'wrong_handshape_s': right('S') + left('S') + lay() + hold + FINISH,
        'right_hand_only': right() + [action('move', 'down', 'small', .6), action('move', 'down', 'small', .6)] + hold + FINISH,
    }


def book_controls(placement):
    """Scripted checker controls for BOOK: both B hands as a closed book, opened, closed and opened again about their little-
    finger edges (hinge); never Astra trials. placement is the contract's control_placement (the closed book), which the
    model request does not carry."""
    book = lambda: [action('hands', 'both_mirrored'), action('handshape', 'B', duration=.3),
                    action('place_hand', placement['location'], placement['orientation'], 2.)]
    hinge = lambda way, size='full': action('hinge', way, size, 1.)
    pause, keep = action('hold', duration=.4), action('hold', duration=.6)
    twice = [pause, hinge('open'), pause, hinge('close'), pause, hinge('open'), keep]
    return {
        'positive': book() + twice + FINISH,
        'no_action': [action('done')],
        'closed_only': book() + [action('hold', duration=2.)] + FINISH,
        'single_opening': book() + [pause, hinge('open'), keep] + FINISH,
        # Opened 10 degrees for each hand, twice: from 20 to 30 degrees, still closed rather than open.
        'small_openings': book() + [pause, hinge('open', 'small'), pause, hinge('close'), pause, hinge('open', 'small'), keep] + FINISH,
        # No wrong-handshape control: with the fingers spread (5), curled (C) or closed (S, A) the two hands meet in the closed
        # book or as it opens, and the skill refuses (kinematic emulator, 2026-11-13); the handshape is still scored.
        # The right hand alone: placed as one cover of the book and turned at the wrist as far as its opening, twice.
        'right_hand_only': [action('hands', 'right'), action('handshape', 'B', duration=.3),
                            action('place_hand', placement['location'], placement['orientation'], 2.), pause,
                            action('wrist', 'twist', 'positive_large', 1.), pause, action('wrist', 'twist', 'neutral', 1.), pause,
                            action('wrist', 'twist', 'positive_large', 1.), keep] + FINISH,
    }


BOOK_CONTROL_NAMES = tuple(book_controls({'location': 'book_waist_center', 'orientation': 'book_closed'}))
WRIST_CROSS_CONTROL_NAMES = tuple(wrist_cross_controls({
    'base': {'location': 'crossed_abdomen', 'orientation': 'fingers_forward_left_palm_up'},
    'start': {'location': 'over_crossed_abdomen', 'orientation': 'fingers_forward_left_palm_down'}, 'handshape': '5',
    'site': 'left_wrist', 'part': 'wrist', 'wrong_base_orientation': 'fingers_forward_left_palm_down',
    'shallow_base_orientation': 'palm_up', 'palm_site': 'left_palm'}))


def squeeze_controls(placement):
    """Scripted checker controls for a fist held against the mouth, thumb side toward the face, closing twice (ORANGE); never
    Astra trials. placement is the contract's control_placement, which the model request does not carry."""
    at = lambda where=None, palm=None: action('place_hand', where or placement['location'], palm or placement['orientation'], 2.)
    four = ('index', 'middle', 'ring', 'little')
    loosen = [action('fold', f, 'half', .3) for f in four]
    close = [action('fold', f, duration=.3) for f in four]
    straighten = [action('extend', f, duration=.3) for f in four]
    loose = [action('fold', f, 'half') for f in four] + [action('thumb', target='across_fingers')]
    pause = [action('hold', duration=.3)]
    squeeze = pause + loosen + pause + close + pause
    return {
        'positive': HANDSHAPE_S + [at()] + squeeze + FINISH,
        'no_action': [action('done')],
        'static_fist': HANDSHAPE_S + [at(), action('hold', duration=2.)] + FINISH,
        'opens_without_closing_again': HANDSHAPE_S + [at()] + pause + loosen + pause + FINISH,
        'single_closure': loose + [at()] + pause + close + pause + FINISH,
        'never_closed': loose + [at()] + pause + straighten + pause + loosen + pause + FINISH,
        'squeeze_away_from_face': HANDSHAPE_S + [at(placement['away_location'])] + squeeze + FINISH,
        'wrong_location': HANDSHAPE_S + [at(placement['wrong_location'])] + squeeze + FINISH,
        'wrong_orientation': HANDSHAPE_S + [at(palm=placement['wrong_orientation'])] + squeeze + FINISH,
    }


SQUEEZE_CONTROL_NAMES = tuple(squeeze_controls({
    'location': 'close_in_front_of_mouth', 'orientation': 'palm_contralateral', 'away_location': 'neutral_space_chin_height',
    'wrong_location': 'neutral_space_chest_height', 'wrong_orientation': 'palm_up'}))
TURN_AWAY_CONTROL_NAMES = tuple(turn_away_controls({
    'location': 'in_front_of_mouth', 'orientation': 'fingers_up_palm_toward_face', 'away_location': 'neutral_space_shoulder_height',
    'away_orientation': 'palm_down', 'wrong_location': 'neutral_space_chest_height', 'wrong_orientation': 'palm_forward'}))


def face_stroke_controls(start, end):
    """Scripted checker controls for a face touch followed by a downward stroke (THIN variation 1: chin, then down the throat);
    never Astra trials. The 1 hand lies across the face as for BLACK and CANDY, so only the index tip meets the head."""
    place = lambda: action('place_hand', 'neutral_space_chin_height', 'index_across_palm_down', 2.)
    high = action('place_hand', 'neutral_space_forehead_height', 'index_across_palm_down', 2.)
    touch = lambda where=start: action('touch', where, 'index_tip', 1.)
    slide = lambda where=end: action('slide', where, 'index_tip', 1.5)
    release = action('release', duration=.6)
    return {
        'positive': HANDSHAPE_1 + [place(), touch(), slide(), release] + FINISH,
        'no_action': [action('done')],
        'touch_only': HANDSHAPE_1 + [place(), touch(), action('hold', duration=1.5), release] + FINISH,
        'stroke_without_contact': HANDSHAPE_1 + [place(), action('place_hand', 'neutral_space_chest_height', 'index_across_palm_down', 1.5)] + FINISH,
        'upward_stroke': HANDSHAPE_1 + [place(), touch(end), slide(start), release] + FINISH,
        'short_stroke': HANDSHAPE_1 + [place(), touch(), release, action('move', 'down', 'small', 1.)] + FINISH,
        'sideways_stroke': HANDSHAPE_1 + [place(), touch(), slide('cheek_right'), release] + FINISH,
        'wrong_start': HANDSHAPE_1 + [high, touch('forehead'), slide(start), release] + FINISH,
    }


FACE_STROKE_CONTROL_NAMES = tuple(face_stroke_controls('chin', 'chest'))
FACE_STROKE_HANDSHAPES = {'G': HANDSHAPE_G}


def handshape_face_stroke_controls(start, end, handshape):
    """Scripted checker controls for a face touch in a scored handshape followed by a downward stroke (THANKSGIVING: the index
    of a G hand at the chin, then down to the chest); never Astra trials. The motions are those of face_stroke_controls with
    the scored handshape in place of the 1 hand; two more controls make the positive motion with another handshape."""
    base = face_stroke_controls(start, end)
    shaped = lambda actions, shape: shape + actions[len(HANDSHAPE_1):] if actions[:len(HANDSHAPE_1)] == HANDSHAPE_1 else actions
    controls = {name: shaped(actions, FACE_STROKE_HANDSHAPES[handshape]) for name, actions in base.items()}
    controls['wrong_handshape_1'] = base['positive']                        # the thumb across the closed fingers
    controls['wrong_handshape_h'] = shaped(base['positive'], HANDSHAPE_H)   # the middle finger extended with the index
    return controls


HANDSHAPE_FACE_STROKE_CONTROL_NAMES = tuple(handshape_face_stroke_controls('chin', 'chest', 'G'))


def two_hand_circle_controls(placement):
    """Scripted checker controls for both hands circling in front of the shoulders (COMPUTER variation 1, mirrored mode); never
    Astra trials. placement is the contract's control_placement; right_hand_only switches the mirroring off."""
    place = lambda where=None: [action('place_hand', where or placement['location'], placement['orientation'], 2.), action('hold', duration=.5)]
    loop = lambda *directions: [action('move', d, 'small', 1.) for d in directions]
    # Outward first: mirror-image 5 hands placed in front of the shoulders come within 4 cm of each other (thumbs) a step closer in.
    frontal = ('away_from_midline', 'up', 'toward_midline', 'down')
    five = [action('handshape', '5', duration=1.)]
    return {
        'positive': five + place() + loop(*frontal) * 2 + FINISH,
        'no_action': [action('done')],
        'static_in_place': five + place() + [action('hold', duration=2.)] + FINISH,
        'half_loop': five + place() + loop(*frontal[:2]) + FINISH,
        'line_only': five + place() + loop('up', 'down', 'up', 'down') + FINISH,
        'wrong_plane': five + place() + loop('away_from_midline', 'forward', 'toward_midline', 'backward') * 2 + FINISH,
        'wrong_handshape_s': [action('handshape', 'S', duration=1.)] + place() + loop(*frontal) * 2 + FINISH,
        'wrong_location': five + place(placement['wrong_location']) + loop(*frontal) * 2 + FINISH,
        'right_hand_only': [action('mirror', 'off')] + five + place() + loop(*frontal) * 2 + FINISH,
    }


def orbit_land_controls(placement):
    """Scripted checker controls for the right fist passing under the left fist and landing on its top (YEAR); never Astra
    trials. placement is the contract's control_placement (the left base, the right start and the loop), which the model
    request does not carry. The left base is placed first: the right hand's path to its start then stays clear of it."""
    base, start = placement['base'], placement['start']
    left = lambda shape='S': [action('hands', 'left'), action('handshape', shape, duration=.3),
                              action('place_hand', base['location'], base['orientation'], 2.)]
    right = lambda shape='S', palm=None: [action('hands', 'right'), action('handshape', shape, duration=.3),
                                          action('place_hand', start['location'], palm or start['orientation'], 2.)]
    loop = [action('move', d, size, 1.) for d, size in placement['loop']]
    land = lambda region='little_side': [action('touch_hand', 'left_fist_top', region, 1.), action('hold', duration=.6)]
    return {
        'positive': left() + right() + loop + land() + FINISH,
        'no_action': [action('done')],
        'land_without_loop': left() + right() + land() + FINISH,
        'loop_without_landing': left() + right() + loop + [action('hold', duration=1.)] + FINISH,
        'brief_landing': left() + right() + loop + [action('touch_hand', 'left_fist_top', 'little_side', 1.), action('release_hand', duration=.6)] + FINISH,
        'wrong_handshape_right_b': left() + right('B') + loop + land() + FINISH,
        'wrong_handshape_left_b': left('B') + right() + loop + land() + FINISH,
        # Knuckles first: the fist turned palm down lands its curled fingers, not its little-finger side, on the left fist.
        'wrong_contact_region': left() + right(palm='palm_down') + loop + land('fingers') + FINISH,
        'right_hand_only': right() + loop + [action('move', 'down', 'small', 1.), action('hold', duration=.6)] + FINISH,
    }


ORBIT_CONTROL_NAMES = tuple(orbit_land_controls({'base': {'location': 'base_chest_center', 'orientation': 'fingers_across_palm_toward_body'},
                                                 'start': {'location': 'neutral_space_shoulder_height', 'orientation': 'fingers_forward_palm_contralateral'},
                                                 'loop': [['down', 'large'], ['down', 'large'], ['down', 'small'], ['down', 'small'],
                                                          ['toward_midline', 'small'], ['away_from_midline', 'small'], ['up', 'large'],
                                                          ['up', 'large'], ['up', 'large']]}))


def depart_controls(placement):
    """Scripted checker controls for the right fingers touching the left fingers and the right hand then moving away (BEFORE,
    variation 1; THIN, variation 0); never Astra trials. placement is the contract's control_placement (left base, right start,
    departure), which the model request does not carry. The right hand goes to its start first; the left base then comes in front
    of it. Optional placement keys (absent for BEFORE, whose controls stay as they were): handshape (default B), touch (left site
    and right part, default the left fingers with the right fingers), wrong_handshapes (side to the shapes that replace the
    contract's, default a 5 hand on either side), wrong_thumb (the right hand formed with the thumb extended instead of across:
    the wrong_thumb_right control), wrong_depart (a departure in another direction: the wrong_direction control) and
    left_first (the left base is placed before the right start: THIN's base in front of the face would pass through a right
    hand already waiting below it)."""
    base, start = placement['base'], placement['start']
    shape = placement.get('handshape', 'B')
    site, part = placement.get('touch', ('left_fingers', 'fingers'))
    left = lambda s=shape: [action('hands', 'left'), action('handshape', s, duration=.3),
                            action('place_hand', base['location'], base['orientation'], 2.)]
    right = lambda s=shape: [action('hands', 'right'), action('handshape', s, duration=.3),
                             action('place_hand', start['location'], start['orientation'], 2.)]
    touch = [action('hands', 'right'), action('touch_hand', site, part, 1.), action('hold', duration=.4)]
    depart = [action('move', d, size, 1.) for d, size in placement['depart']]
    hands = lambda rs=shape, ls=shape: left(ls) + right(rs) if placement.get('left_first') else right(rs) + left(ls)
    controls = {
        'positive': hands() + touch + depart + FINISH,
        'no_action': [action('done')],
        'contact_only': hands() + touch + [action('hold', duration=1.)] + FINISH,
        'depart_without_contact': hands() + [action('hands', 'right')] + depart + FINISH,
        'short_departure': hands() + touch + [action('move', placement['depart'][0][0], 'small', 1.)] + FINISH,
        'base_moves_too': hands() + touch + [action('hands', 'both_mirrored')] + depart + FINISH,
    }
    # Spread hands (5): an S fist on either side collides with the other hand on the way to the contact.
    for side, shapes in placement.get('wrong_handshapes', {'right': ['5'], 'left': ['5']}).items():
        for s in shapes:
            controls[f'wrong_handshape_{side}_{s}'] = (hands(rs=s) if side == 'right' else hands(ls=s)) + touch + depart + FINISH
    if placement.get('wrong_thumb'):
        thumb_out = [action('hands', 'right'), action('handshape', shape, duration=.3), action('thumb', target='extended'),
                     action('place_hand', start['location'], start['orientation'], 2.)]
        controls['wrong_thumb_right'] = (left() + thumb_out if placement.get('left_first') else thumb_out + left()) + touch + depart + FINISH
    if 'wrong_depart' in placement:
        controls['wrong_direction'] = hands() + touch + [action('move', d, size, 1.) for d, size in placement['wrong_depart']] + FINISH
    return controls


def palm_stroke_controls(placement):
    """Scripted checker controls for the right index brushing down across the left palm (WHAT, variation 0); never Astra trials.
    placement is the contract's control_placement (left base, right start, touch, stroke, wrong stroke and, optionally, a wrong
    base whose palm faces elsewhere), which the model request does not carry. The left base is placed first, then the right hand
    beside it."""
    base, start = placement['base'], placement['start']
    site, part = placement['touch']
    left = lambda s='B', where=base: [action('hands', 'left'), action('handshape', s, duration=.3),
                                      action('place_hand', where['location'], where['orientation'], 2.)]
    right = lambda s='1': [action('hands', 'right'), action('handshape', s, duration=.3),
                           action('place_hand', start['location'], start['orientation'], 2.)]
    touch = [action('hands', 'right'), action('touch_hand', site, part, 1.), action('hold', duration=.2)]
    slide = lambda steps: [action('slide_hand', d, size, 1.) for d, size in steps]
    end = [action('release_hand', duration=1.)] + FINISH
    controls = {
        'positive': left() + right() + touch + slide(placement['stroke']) + end,
        'no_action': [action('done')],
        'touch_only': left() + right() + touch + [action('hold', duration=1.)] + end,
        'stroke_without_contact': left() + right() + [action('move', d, size, 1.) for d, size in placement['stroke']] + FINISH,
        'stroke_up': left() + right() + touch + slide(placement['wrong_stroke']) + end,
        # The left palm slides up past a still right index: the same relative stroke, made by the base hand.
        'base_slides_instead': left() + right() + touch + [action('hands', 'left'), action('move', 'up', 'small', 1.)] + FINISH,
        # An S fist (index closed) reaches the palm and slides; a 5 hand's slide is refused (its fingers press 8.4 mm into the palm).
        'wrong_handshape_right_S': left() + right('S') + touch + slide(placement['stroke']) + end,
        'wrong_handshape_left_S': left('S') + right() + touch + slide(placement['stroke']) + end,
        'right_hand_only': right() + [action('move', d, size, 1.) for d, size in placement['stroke']] + FINISH,
    }
    if 'wrong_base' in placement:
        controls['wrong_palm_side'] = left(where=placement['wrong_base']) + right() + touch + slide(placement['stroke']) + end
    return controls


def site_palm_stroke_controls(placement):
    """Scripted checker controls for a fingertip of the right hand on a face site, then its index and middle fingers drawn along
    the left palm toward the left fingertips (SECRETARY); never Astra trials. placement is the contract's control_placement (the
    left base and its handshape, the right hand's place before the face site, the site and the hand point, its place over the
    base, the touch, the stroke, a shorter stroke, a stroke across the palm, a wrong site and a pause longer than
    transfer_max_s), which the model request does not carry. The left base is placed first; the right hand then goes to the face and comes down onto the
    palm."""
    base, face, over = placement['base'], placement['face_start'], placement['start']
    site, point = placement['site'], placement['point']
    palm_site, part = placement['touch']
    left = lambda s=placement['base_handshape'], where=base: [action('hands', 'left'), action('handshape', s, duration=.3),
                                                               action('place_hand', where['location'], where['orientation'], 2.)]
    shape = lambda s='H': [action('hands', 'right'), action('handshape', s, duration=.3)]
    at_face = lambda where=site: [action('place_hand', face['location'], face['orientation'], 2.), action('touch', where, point, 1.),
                                  action('hold', duration=.3), action('release', duration=.6)]
    over_palm = [action('place_hand', over['location'], over['orientation'], 2.)]
    touch = [action('touch_hand', palm_site, part, 1.), action('hold', duration=.2)]
    slide = lambda steps: [action('slide_hand', d, size, 1.) for d, size in steps]
    air = [action('move', d, size, 1.) for d, size in placement['stroke']]
    end = [action('release_hand', duration=1.)] + FINISH
    stroke = touch + slide(placement['stroke'])
    return {
        'positive': left() + shape() + at_face() + over_palm + stroke + end,
        'no_action': [action('done')],
        'site_only': left() + shape() + at_face() + FINISH,
        'palm_only': left() + shape() + over_palm + stroke + end,
        # The stroke first, the face site afterwards: a shorter stroke, then back over the base (after the full stroke the way
        # back passes through the left thumb, and straight from the palm to the face the right forearm through the left one).
        'reversed_order': (left() + shape() + over_palm + touch + slide(placement['short_stroke']) + [action('release_hand', duration=1.)]
                           + over_palm + at_face() + FINISH),
        # The two parts more than transfer_max_s apart.
        'stroke_after_long_pause': left() + shape() + at_face() + [action('hold', duration=placement['long_pause_s'])] + over_palm + stroke + end,
        'touch_palm_without_stroke': left() + shape() + at_face() + over_palm + touch + [action('hold', duration=1.)] + end,
        'stroke_without_contact': left() + shape() + at_face() + over_palm + air + FINISH,
        'stroke_across': left() + shape() + at_face() + over_palm + touch + slide(placement['wrong_stroke']) + end,
        'wrong_site': left() + shape() + at_face(placement['wrong_site']) + over_palm + stroke + end,
        # A 1 hand (the middle finger closed) does both parts.
        'wrong_handshape_1': left() + shape('1') + at_face() + over_palm + stroke + end,
        'right_hand_only': shape() + at_face() + over_palm + air + FINISH,
    }


def arc_meet_controls(placement):
    """Scripted checker controls for two F hands that start together, palms forward and index sides touching, part, and meet with
    the little-finger sides touching and the palms toward the body (FAMILY, variation 0); never Astra trials. placement is the
    contract's control_placement (start, the moves out, turn and end placements, wider starts and ends for the negatives, a
    wrong handshape), which the model request does not carry. Both hands move as mirror images."""
    shape = placement.get('handshape', 'F')
    place = lambda where: action('place_hand', where['location'], where['orientation'], 2.)
    begin = lambda s=shape: [action('hands', 'both_mirrored'), action('handshape', s, duration=.3)]
    out = [action('move', d, size, 1.) for d, size in placement['out']]
    arc = lambda start=placement['start'], end=placement['end']: ([place(start), action('hold', duration=.3)] + out
                                                                 + [place(placement['turn']), place(end), action('hold', duration=.5)])
    return {
        'positive': begin() + arc() + FINISH,
        'no_action': [action('done')],
        'no_start_contact': begin() + arc(start=placement['start_apart']) + FINISH,
        'no_end_contact': begin() + arc(end=placement['end_apart']) + FINISH,
        # back to the start: the hands part and meet again, but palms forward and index sides together
        'no_palm_turn': begin() + [place(placement['start']), action('hold', duration=.3)] + out + [place(placement['start']), action('hold', duration=.5)] + FINISH,
        'start_only': begin() + [place(placement['start']), action('hold', duration=1.)] + FINISH,
        # F at the start, then the wrong handshape while the hands are apart: the end geometry holds (a B hand's little-finger
        # side is where the F hand's is), only its handshape fails. A wrong handshape from the start either collides at the start
        # (thumbs out: B, C, 5) or misses both contacts by 2-3 cm (S, 1).
        f"wrong_handshape_end_{placement['wrong_handshape']}": (begin() + [place(placement['start']), action('hold', duration=.3)] + out
                                                               + [place(placement['turn']), action('handshape', placement['wrong_handshape'], duration=.3),
                                                                  place(placement['end']), action('hold', duration=.5)] + FINISH),
        'right_hand_only': [action('hands', 'right'), action('handshape', shape, duration=.3)] + arc() + FINISH,
    }


def forearm_pass_controls(placement):
    """Scripted checker controls for the right C hand moving along the top of the left forearm, held across the body, from the
    wrist toward the elbow (COMPUTER, variation 0); never Astra trials. placement is the contract's control_placement (the left
    base, the right start above its wrist end, the descent onto it, the pass and the paths of the near misses), which the model
    request does not carry. The right hand waits above its start first: from rest, its path there crosses the place of the left
    forearm."""
    start = placement['start']
    moves = lambda steps: [action('move', d, size, 1.) for d, size in steps]
    right = lambda shape='C', palm=None: [action('hands', 'right'), action('handshape', shape, duration=.3),
                                          action('place_hand', start['location'], palm or start['orientation'], 2.)]
    left = lambda base=placement['base']: [action('hands', 'left'), action('handshape', 'S', duration=.3),
                                           action('place_hand', base['location'], base['orientation'], 2.)]
    as_right = lambda steps: [action('hands', 'right')] + moves(steps)
    as_left = lambda steps: [action('hands', 'left')] + moves(steps)
    down, passing = as_right(placement['descent']), moves(placement['pass'])
    slide, other = placement['base_slide'], placement['not_across']
    return {
        'positive': right() + left() + down + passing + FINISH,
        'no_action': [action('done')],
        'hand_still': right() + left() + down + [action('hold', duration=2.)] + FINISH,
        # Over the forearm through the air to the end of the pass, down onto it there, then along it back toward the wrist.
        'reverse_pass': right() + left() + as_right(placement['reverse']) + FINISH,
        # The pass at the waiting height, the palm about 13 cm above the forearm axis.
        'pass_above': right() + left() + [action('hands', 'right')] + passing + FINISH,
        'short_pass': right() + left() + down + [action('move', placement['pass'][0][0], 'small', 1.)] + FINISH,
        # The right hand waits above the end of the pass while the left forearm draws back under it; the right hand comes down onto
        # it near the wrist and stays, and the forearm slides back along itself: the hand ends as far along it as in the positive.
        'base_moves_instead': (right() + as_right(slide['right_wait']) + left() + as_left(slide['retract']) + down
                               + as_left(slide['slide']) + FINISH),
        'wrong_handshape_right_b': right('B') + left() + down + passing + FINISH,
        # The left forearm pointing forward, less than forearm_across_min across; the right hand, turned across it, comes down on
        # it near the wrist and moves along it toward the elbow.
        'forearm_not_across': (right(palm=other['start_orientation']) + as_right(other['right_wait']) + left(other['base'])
                               + as_left(other['base_moves']) + as_right(other['pass']) + FINISH),
        'right_hand_only': right() + down + passing + FINISH,
    }


def forearm_rest_controls(placement):
    """Scripted checker controls for the right B hand coming down onto the top of the left forearm, held across the body, and
    resting there (TABLE, variation 0); never Astra trials. placement is the contract's control_placement (the left base, the
    right start above the wrist end of the forearm and the poses of the near misses), which the model request does not carry.
    The right hand waits at its start first: from rest, its path there crosses the place of the left forearm (COMPUTER)."""
    base, start = placement['base'], placement['start']
    right = lambda shape=placement['handshape'], palm=None: [action('hands', 'right'), action('handshape', shape, duration=.3),
                                                             action('place_hand', start['location'], palm or start['orientation'], 2.)]
    left = lambda where=base: [action('hands', 'left'), action('handshape', placement['base_handshape'], duration=.3),
                               action('place_hand', where['location'], where['orientation'], 2.)]
    land = lambda region=placement['region']: [action('touch_hand', 'left_forearm', region, 1.), action('hold', duration=.6)]
    return {
        'positive': right() + left() + land() + FINISH,
        'no_action': [action('done')],
        'hover_without_contact': right() + left() + [action('hold', duration=1.6)] + FINISH,
        'brief_touch': right() + left() + [action('touch_hand', 'left_forearm', placement['region'], 1.), action('release_hand', duration=.6)] + FINISH,
        # A fist resting on its fingers, and a flat hand with the fingers spread: each fails one part of the B hand.
        'wrong_handshape_right_s': right('S') + left() + land(placement['fist_region']) + FINISH,
        'wrong_handshape_right_5': right('5') + left() + land() + FINISH,
        # The right hand palm up, the back of the hand on the forearm: the palm is not down. (Turned on its edge, the right
        # forearm would press into the left one.)
        'wrong_palm_orientation': right(palm=placement['wrong_orientation']) + left() + land() + FINISH,
        # The left forearm pointing forward, less than forearm_across_min across; the right hand lands on it the same way.
        'forearm_not_across': right() + left(placement['not_across']) + land() + FINISH,
        # Straight down from the start onto the wrist end of the forearm: in contact, but not a quarter of its length from the
        # wrist. (Over the left hand itself the palm-down right hand is out of reach, and sliding toward the wrist presses the
        # right forearm into the left one.)
        'rests_on_the_wrist': (right() + left() + [action('hands', 'right')] + [action('move', d, size, 1.) for d, size in placement['wrist_drop']]
                               + [action('hold', duration=.6)] + FINISH),
        'right_hand_only': right() + [action('move', 'down', 'large', 1.), action('hold', duration=.6)] + FINISH,
    }


def alternate_controls(placement):
    """Scripted checker controls for the two hands changing in turn between flat and turned in (WALK); never Astra trials.
    placement is the contract's control_placement (where both hands start, mirrored, and the wrist steps), which the model
    request does not carry. A wrist nod with hands both_opposite flexes one hand toward the body while it extends the other."""
    start = placement['start']
    place = lambda shape='B', where=start['location']: [action('hands', 'both_mirrored'), action('handshape', shape, duration=.3),
                                                        action('place_hand', where, start['orientation'], 2.)]
    flaps = lambda hands, steps: [action('hands', hands)] + [action('wrist', 'nod', t, .6) for t in steps]
    steps = placement['steps']
    return {
        'positive': place() + flaps('both_opposite', steps) + FINISH,
        'no_action': [action('done')],
        'in_phase': place() + flaps('both_mirrored', steps) + FINISH,
        'one_hand_only': place() + flaps('right', steps) + FINISH,
        'single_swap': place() + flaps('both_opposite', steps[:2]) + FINISH,
        'wrong_handshape_s': place('S') + flaps('both_opposite', steps) + FINISH,
        'wrong_location': place(where=placement['wrong_location']) + flaps('both_opposite', steps) + FINISH,
    }


DEPART_CONTROL_NAMES = tuple(dict.fromkeys([*depart_controls({'base': {'location': 'base_chest_forward', 'orientation': 'fingers_across_palm_toward_body'},
                                                               'start': {'location': 'neutral_space_lower_chest_side', 'orientation': 'fingers_across_palm_toward_body'},
                                                               'depart': [['away_from_midline', 'large'], ['up', 'large']]}),
                                              *depart_controls({'base': {'location': 'rest', 'orientation': 'palm_down'},
                                                               'start': {'location': 'rest', 'orientation': 'palm_down'}, 'depart': [['down', 'large']],
                                                               'wrong_handshapes': {'right': ['5', '1', 'S'], 'left': ['5']}, 'wrong_thumb': True,
                                                               'wrong_depart': [['away_from_midline', 'large']]})]))
FOREARM_REST_CONTROL_NAMES = tuple(forearm_rest_controls({
    'base': {'location': 'across_body_lower_chest', 'orientation': 'fingers_across_palm_down'},
    'start': {'location': 'over_forearm_base_wrist', 'orientation': 'palm_down'}, 'handshape': 'B', 'base_handshape': 'B',
    'region': 'palm', 'fist_region': 'fingers', 'wrong_orientation': 'palm_up',
    'not_across': {'location': 'base_chest_forward', 'orientation': 'palm_down'}, 'wrist_drop': [['down', 'large']]}))
FOREARM_CONTROL_NAMES = tuple(forearm_pass_controls({
    'base': {'location': 'across_body_lower_chest', 'orientation': 'fingers_across_palm_down'},
    'start': {'location': 'over_forearm_base_wrist', 'orientation': 'palm_down'}, 'descent': [['down', 'large']],
    'pass': [['toward_midline', 'large'], ['backward', 'small']], 'reverse': [],
    'base_slide': {'right_wait': [], 'retract': [], 'slide': []},
    'not_across': {'start_orientation': 'fingers_across_palm_down', 'right_wait': [],
                   'base': {'location': 'base_chest_forward', 'orientation': 'palm_down'}, 'base_moves': [], 'pass': []}}))
ALTERNATE_CONTROL_NAMES = tuple(alternate_controls({'start': {'location': 'neutral_space_lower_chest_side', 'orientation': 'palm_down_tilted'},
                                                     'steps': [], 'wrong_location': 'neutral_space_waist_height'}))
TWO_CIRCLE_CONTROL_NAMES = tuple(two_hand_circle_controls({'location': 'neutral_space_shoulder_height_wide', 'orientation': 'palm_forward',
                                                           'wrong_location': 'beside_head_eye'}))


def rest_controls(placement):
    """Scripted checker controls for the right hand landing on the left palm (HELP); never Astra trials. placement is the
    contract's control_placement: the left base and the right start, which the model request does not carry."""
    base, start = placement['base'], placement['start']
    left = lambda shape=placement['base_handshape'], palm=None: [action('hands', 'left'), action('handshape', shape, duration=.3),
                                                                 action('place_hand', base['location'], palm or base['orientation'], 2.)]
    # The right hand goes to its start first: from rest, its path to the start crosses the place of the left base. It goes by
    # the lower chest: the direct path to a start above the base passes 8.8 mm into the resting left hand (emulator, 2026-10-26).
    via = 'neutral_space_lower_chest_height'
    right = lambda shape=placement['handshape'], palm=None: [action('hands', 'right'), action('handshape', shape, duration=.3)] + [
        action('place_hand', where, palm or start['orientation'], 2.) for where in dict.fromkeys((via, start['location']))]
    land = lambda region=placement['region']: [action('touch_hand', 'left_palm', region, 1.), action('hold', duration=.6)]
    return {
        'positive': right() + left() + land() + FINISH,
        'no_action': [action('done')],
        'hover_without_contact': right() + left() + [action('hold', duration=1.6)] + FINISH,
        'brief_touch': right() + left() + [action('touch_hand', 'left_palm', placement['region'], 1.), action('release_hand', duration=.6)] + FINISH,
        'wrong_handshape_right_s': right('S') + left() + land() + FINISH,
        'wrong_handshape_left_5': right() + left('5') + land() + FINISH,
        # Version 2 lands the fist knuckles first (palm down): from straight above, touching with the fingers of the upright fist
        # brings down the same little-finger vertices as the little-finger side.
        'wrong_contact_region': (right(palm=placement['wrong_region_orientation']) if placement.get('wrong_region_orientation') else right())
                                + left() + land('fingers') + FINISH,
        'right_hand_only': right() + [action('move', 'down', 'large', 1.), action('hold', duration=.6)] + FINISH,
    }


REST_CONTROL_NAMES = tuple(rest_controls({'base': {'location': 'base_waist_center', 'orientation': 'fingers_forward_left_palm_up'},
                                          'start': {'location': 'neutral_space_lower_chest_height', 'orientation': 'fingers_across_palm_toward_body'},
                                          'base_handshape': 'B', 'handshape': 'A', 'region': 'little_side'}))


def high_rest_controls(placement):
    """Scripted checker controls for the right G hand raised to shoulder height or above, then coming down onto the left palm and
    resting there upright (GRADUATE, family two_hand_high_rest); never Astra trials. placement is the contract's
    control_placement (the high pose at chin height, the left base, the upright start over it), which the model request does not
    carry. The G1 holds the hand upright (palm toward the body, fingers across) only from lower-chest height down, so the hand
    turns on the way down, as in the examples. From rest the G hand goes up first: via the lower chest its index, and straight to
    the start its middle finger, meets the resting left thumb."""
    base, high, start = placement['base'], placement['high'], placement['start']
    up = lambda shape=placement['handshape'], pose=high: [action('hands', 'right'), action('handshape', shape, duration=.3),
                                                          action('place_hand', pose['location'], pose['orientation'], 2.)]
    left = lambda shape=placement['base_handshape']: [action('hands', 'left'), action('handshape', shape, duration=.3),
                                                      action('place_hand', base['location'], base['orientation'], 2.), action('hold', duration=.5)]
    down = lambda palm=None: [action('hands', 'right'), action('place_hand', start['location'], palm or start['orientation'], 2.)]
    land = lambda region=placement['region']: [action('touch_hand', 'left_palm', region, 1.), action('hold', duration=.6)]
    return {
        'positive': up() + left() + down() + land() + FINISH,
        'no_action': [action('done')],
        'hover_without_contact': up() + left() + down() + [action('hold', duration=1.6)] + FINISH,
        'brief_touch': up() + left() + down() + [action('touch_hand', 'left_palm', placement['region'], 1.), action('release_hand', duration=.6)] + FINISH,
        # As the positive, but raised only to chest height: never at the shoulder line or above before the landing.
        'no_high_approach': up(pose=placement['low']) + left() + down() + land() + FINISH,
        'wrong_handshape_right_1': up('1') + left() + down() + land() + FINISH,
        'wrong_handshape_right_s': up('S') + left() + down() + land() + FINISH,
        'wrong_handshape_left_5': up() + left('5') + down() + land() + FINISH,
        'wrong_contact_region': up() + left() + down(placement['wrong_region_orientation']) + land('fingers') + FINISH,
        'right_hand_only': up() + down() + [action('move', 'down', 'large', 1.), action('hold', duration=.6)] + FINISH,
    }


ARC_MEET_CONTROL_NAMES = tuple(dict.fromkeys(name for s in ('B', 'C', '5') for name in arc_meet_controls(
    {**{k: {'location': 'rest', 'orientation': 'palm_down'} for k in ('start', 'turn', 'end', 'start_apart', 'end_apart')},
     'out': [['up', 'large']], 'wrong_handshape': s})))
PALM_STROKE_CONTROL_NAMES = tuple(palm_stroke_controls({'base': {'location': 'rest', 'orientation': 'palm_down'},
                                                        'start': {'location': 'rest', 'orientation': 'palm_down'},
                                                        'touch': ['left_palm', 'fingers'], 'stroke': [['down', 'small']],
                                                        'wrong_stroke': [['up', 'small']],
                                                        'wrong_base': {'location': 'rest', 'orientation': 'palm_down'}}))
SITE_PALM_STROKE_CONTROL_NAMES = tuple(site_palm_stroke_controls({
    'base': {'location': 'rest', 'orientation': 'palm_up'}, 'base_handshape': 'B', 'face_start': {'location': 'rest', 'orientation': 'palm_down'},
    'site': 'cheek_right', 'point': 'index_tip', 'start': {'location': 'rest', 'orientation': 'palm_down'}, 'touch': ['left_palm', 'index_middle'],
    'stroke': [['forward', 'small']], 'short_stroke': [['forward', 'small']], 'wrong_stroke': [['away_from_midline', 'small']], 'wrong_site': 'chin',
    'long_pause_s': 1.}))
HIGH_REST_CONTROL_NAMES = tuple(high_rest_controls({
    'base': {'location': 'base_waist_center', 'orientation': 'fingers_forward_left_palm_up'},
    'high': {'location': 'neutral_space_chin_height', 'orientation': 'palm_contralateral'},
    'low': {'location': 'neutral_space_chest_height', 'orientation': 'palm_contralateral'},
    'start': {'location': 'over_base_waist_center', 'orientation': 'fingers_across_palm_toward_body'},
    'base_handshape': 'B', 'handshape': 'G', 'region': 'little_side', 'wrong_region_orientation': 'palm_down'}))
FACE_STROKE_GUARD_SITES = ('cheek_right', 'forehead')  # the sideways stroke's end and the wrong start


LOCATION_HOLD_CONTROL_NAMES = tuple(location_hold_controls({'location': 'front_of_shoulder_right', 'orientation': 'fingers_up_palm_back_left',
                                                            'wrong_location': 'neutral_space_chest_height',
                                                            'wrong_orientation': 'palm_forward'}))
# Placement each control uses before touching a site; the reachability table checks touches from it.
# Further placements the reachability table also tries for a site: a palm reaches the side of the head only from beside it.
SITE_ALTERNATE_APPROACH = {'ear_right': ('beside_head_right',)}
SITE_APPROACH = {'chest': 'neutral_space_chest_height', 'forehead': 'neutral_space_forehead_height',
                 'forehead_left': 'neutral_space_forehead_height', 'temple_right': 'neutral_space_forehead_height'}
CONTACT_FAMILIES = ('thumb_contact', 'thumb_contact_sequence', 'index_stroke', 'contact_motion', 'site_contact', 'neutral_swing', 'neutral_twist',
                    'two_hand_opening', 'two_hand_shake', 'location_circle', 'location_hold', 'face_stroke', 'two_hand_rest',
                    'two_hand_circle', 'two_hand_orbit_land', 'two_hand_depart', 'two_hand_forearm_pass', 'two_hand_alternate',
                    'two_hand_forearm_rest', 'two_hand_high_rest', 'two_hand_palm_stroke', 'two_hand_arc_meet', 'site_turn_away',
                    'handshape_face_stroke', 'site_squeeze', 'neutral_shake', 'site_offer', 'two_hand_lower', 'site_carry',
                    'point_stroke_down', 'two_hand_wrist_cross', 'two_hand_site_palm_stroke', 'neutral_stroke_down', 'two_hand_book')


def rotate(axes, axis, angle):
    return Rotation.from_rotvec(np.asarray(axis) * angle).as_matrix() @ axes


class SignHumanoidEnvironment:
    """Bounded sign-component skills over physical joint drives.

    ``advance(command, label)`` steps physics one tick with joint targets;
    ``sample()`` records and returns a measured frame; ``read_joints()`` returns
    measured joint positions. The kinematic model only chooses targets.
    """

    def __init__(self, names, read_joints, advance, sample, spec, model, contract, out, hz):
        self.names, self.read_joints, self.advance, self.sample = list(names), read_joints, advance, sample
        self.spec, self.model, self.contract, self.out, self.hz = spec, model, contract, out, hz
        self.index = {n: i for i, n in enumerate(self.names)}
        self.command = np.asarray(read_joints(), float).copy()
        self.rest = self.command.copy()
        self.placement = None
        self.events = []
        family = contract.get('family')
        self.contact_family = family in CONTACT_FAMILIES
        self.locations = CONTACT_LOCATIONS if self.contact_family else LOCATIONS
        self.orientations = CONTACT_ORIENTATIONS if self.contact_family else ORIENTATIONS
        if family in FACE_FAMILIES:  # the poses in front of the face only for the family scored there
            self.locations, self.orientations = {**self.locations, **FACE_LOCATIONS[family]}, {**self.orientations, **FACE_ORIENTATIONS[family]}
        if family == 'thumb_contact_sequence':
            self.controls = sequence_controls(contract['criteria']['sequence'], contract['wrong_location_site'], contract['criteria']['contact_point'])
            sites = [s['site'] for s in contract['criteria']['sequence']] + [contract['wrong_location_site']]
        elif family == 'thumb_contact':
            self.controls = contact_controls(contract['criteria']['contact_site'], contract['wrong_location_site'])
            sites = [contract['criteria']['contact_site'], contract['wrong_location_site']]
        elif family == 'index_stroke':
            ends = contract['stroke_sites']
            self.controls = stroke_controls(ends['start'], ends['end'])
            sites = [ends['start'], ends['end'], *STROKE_GUARD_SITES]
        elif family == 'contact_motion':
            self.controls = motion_controls(contract['criteria'], contract['wrong_location_site'])
            sites = [contract['criteria']['contact_site'], contract['wrong_location_site']]
        elif family == 'site_contact':
            self.controls = site_contact_controls(contract['criteria'], contract['wrong_location_site'], contract['control_placement'])
            sites = [contract['criteria']['contact_site'], contract['wrong_location_site']]
        elif family == 'neutral_swing':
            self.controls, sites = swing_controls(contract['control_placement']), []
        elif family == 'neutral_twist':
            self.controls, sites = twist_controls(contract['control_placement']), []
        elif family == 'location_circle':
            self.controls, sites = circle_controls(contract['control_placement']), []
        elif family == 'location_hold':
            self.controls, sites = location_hold_controls(contract['control_placement']), []
        elif family == 'site_turn_away':
            self.controls, sites = turn_away_controls(contract['control_placement']), [contract['criteria']['near_site']]
        elif family == 'site_squeeze':
            self.controls, sites = squeeze_controls(contract['control_placement']), [contract['criteria']['near_site']]
        elif family == 'neutral_shake':
            self.controls, sites = lateral_shake_controls(contract['control_placement']), []
        elif family == 'neutral_stroke_down':
            self.controls, sites = stroke_down_controls(contract['control_placement']), []
        elif family == 'site_offer':
            self.controls, sites = palm_offer_controls(contract['control_placement']), [contract['criteria']['contact_site']]
        elif family == 'two_hand_lower':
            self.controls, sites = lower_controls(contract['control_placement']), []
        elif family == 'site_carry':
            self.controls = site_carry_controls(contract['control_placement'])
            sites = [contract['criteria']['contact_site'], contract['control_placement']['wrong_site']]
        elif family == 'point_stroke_down':
            placement = contract['control_placement']
            self.controls = point_stroke_controls(placement)
            sites = [placement[k] for k in ('start', 'end', 'side_site', 'wrong_start', 'wrong_end')]
        elif family == 'handshape_face_stroke':
            ends = contract['stroke_sites']
            self.controls = handshape_face_stroke_controls(ends['start'], ends['end'], contract['criteria']['handshape'])
            sites = [ends['start'], ends['end'], *FACE_STROKE_GUARD_SITES]
        elif family == 'two_hand_depart':
            self.controls, sites = depart_controls(contract['control_placement']), []
        elif family == 'two_hand_forearm_pass':
            self.controls, sites = forearm_pass_controls(contract['control_placement']), []
        elif family == 'two_hand_forearm_rest':
            self.controls, sites = forearm_rest_controls(contract['control_placement']), []
        elif family == 'two_hand_wrist_cross':
            self.controls, sites = wrist_cross_controls(contract['control_placement']), []
        elif family == 'two_hand_alternate':
            self.controls, sites = alternate_controls(contract['control_placement']), []
        elif family == 'two_hand_orbit_land':
            self.controls, sites = orbit_land_controls(contract['control_placement']), []
        elif family == 'two_hand_circle':
            self.controls, sites = two_hand_circle_controls(contract['control_placement']), []
        elif family == 'two_hand_rest':
            self.controls, sites = rest_controls(contract['control_placement']), []
        elif family == 'two_hand_high_rest':
            self.controls, sites = high_rest_controls(contract['control_placement']), []
        elif family == 'two_hand_palm_stroke':
            self.controls, sites = palm_stroke_controls(contract['control_placement']), []
        elif family == 'two_hand_site_palm_stroke':
            self.controls = site_palm_stroke_controls(contract['control_placement'])
            sites = [contract['criteria']['contact_site'], contract['control_placement']['wrong_site']]
        elif family == 'two_hand_arc_meet':
            self.controls, sites = arc_meet_controls(contract['control_placement']), []
        elif family == 'face_stroke':
            ends = contract['stroke_sites']
            self.controls = face_stroke_controls(ends['start'], ends['end'])
            sites = [ends['start'], ends['end'], *FACE_STROKE_GUARD_SITES]
        elif family == 'two_hand_opening':
            self.controls, sites = opening_controls(contract['control_placement']), []
        elif family == 'two_hand_shake':
            self.controls, sites = shake_controls(contract['control_placement']), []
        elif family == 'two_hand_book':
            self.controls, sites = book_controls(contract['control_placement']), []
        else:
            self.controls, sites = CONTROLS, []
        self.controls = {**self.controls, **history_amplitude_controls(contract)}
        self.sites = sites
        crit = contract.get('criteria', {})
        # The reachability table covers the hand points this contract scores.
        self.contract_points = [p for p in (crit.get('contact_point'), crit.get('stroke_point')) if p in CONTACT_POINTS] or list(CONTACT_POINTS)
        for name in sites:
            gap = spec['contact_sites'][name].get('visual_gap_m')
            if gap is None or gap > MAX_VISUAL_GAP_M:
                raise ValueError(f'Contact site {name} is not on the visible body (visual gap {gap} m); fix CONTACT_SITES first')
        self.contact = None
        self.mirror = self.mirroring = contract.get('hands') == 'mirrored'
        self.two = contract.get('hands') == 'two'
        # The G and I hands only for contracts that score them (GRADUATE; THIN variation 0); the other two-hand contracts keep
        # their handshapes.
        scored_shape = contract.get('criteria', {}).get('handshape')
        self.handshapes = ({'G': G_HANDSHAPE_TARGETS, 'I': I_HANDSHAPE_TARGETS, 'F': F_HANDSHAPE_TARGETS,
                            'index_middle_selected': H_HANDSHAPE_TARGETS}.get(scored_shape, TWO_HANDSHAPE_TARGETS)
                           if self.two else HANDSHAPE_TARGETS)
        # Two-hand mode state: the selected hands, the left hand's placement named as its mirror image, the side whose action
        # is being planned, and the planned moves of that action (None outside planning).
        self.selected, self.left_placement, self._side, self._plan = 'right', None, 'right', None
        self.hand_contact_allowed, self.hand_touch = self.two and bool(contract.get('hand_contact')), None
        self.slide_hand_allowed = self.hand_contact_allowed and contract.get('family') in PALM_STROKE_FAMILIES + SITE_PALM_STROKE_FAMILIES
        # Sites touch_hand accepts: the left hand's, and the left forearm's only for the families scored on it (TABLE).
        self.left_sites = (tuple(LEFT_SITES) + (tuple(FOREARM_SITES) if contract.get('family') in FOREARM_SITE_FAMILIES else ())
                           + (tuple(I_LEFT_SITES) if scored_shape == 'I' else ())
                           + (tuple(WRIST_SITES) if contract.get('family') in WRIST_SITE_FAMILIES else ()))
        # Parts of the right hand touch_hand accepts: the wrist only for the family scored on it (AILE), the index and middle
        # fingers alone only for the family scored on them (SECRETARY).
        self.right_touch_regions = (RIGHT_TOUCH_REGIONS + (WRIST_TOUCH_REGIONS if contract.get('family') in WRIST_SITE_FAMILIES else ())
                                    + (WRITING_TOUCH_REGIONS if contract.get('family') in SITE_PALM_STROKE_FAMILIES else ()))
        if self.mirror or self.two:
            if not spec.get('two_hands'):
                raise ValueError('A two-handed contract needs the two-hand scene')
            twin = lambda n: n.replace('right_', 'left_', 1)
            self.locations = {**MIRROR_LOCATIONS, **{'I': I_LOCATIONS, 'F': F_LOCATIONS}.get(scored_shape, {}), **FACE_LOCATIONS.get(family, {})}
            self.twins = {n: twin(n) for n in spec['arm_joints'] + spec['hand_joints']}
            self.mirror_pairs = ([(self.index[n], self.index[twin(n)], spec['mirror_signs'][n.replace('right_', '', 1)]) for n in spec['arm_joints']]
                                 + [(self.index[n], self.index[twin(n)], 1.) for n in spec['hand_joints']])
        self.book_family = family in BOOK_FAMILIES
        self.book_seeds = {}  # (side, BOOK pose) -> the arm solution the first time the hand reached it
        # The hinge's steps: placements of both hands that only the hinge skill makes; never offered by name to a planner
        # (offered() leaves them out of the action schema and the reachability table, and place_hand refuses them).
        self.hinge_steps, self.hinging = (frozenset(BOOK_POSES) if self.book_family else frozenset()), False
        if self.book_family:
            self.locations = {**self.locations, **{k: v[0] for k, v in BOOK_POSES.items()}}
            self.orientations = {**self.orientations, **{k: v[1] for k, v in BOOK_POSES.items()}}

    def offered(self, names):
        """The location or orientation names a planner may choose: all but the hinge's steps."""
        return [n for n in names if n not in self.hinge_steps]

    def joints(self):
        return dict(zip(self.names, self.command.tolist()))

    def _mirrored(self, target):
        """Copy every right-side target onto its left twin: the left side mirrors the right (two-handed signs)."""
        target = np.asarray(target, float).copy()
        for right, left, sign in self.mirror_pairs:
            target[left] = sign * target[right]
        return target

    def _swap(self, target):
        """The joint vector of the mirror-image robot: every right arm and finger joint takes its left twin's value and the
        reverse, arm joints times the scene MIRROR_SIGNS. Applying it twice gives the vector back."""
        target = np.asarray(target, float)
        swapped = target.copy()
        for right, left, sign in self.mirror_pairs:
            swapped[right], swapped[left] = sign * target[left], sign * target[right]
        return swapped

    @contextlib.contextmanager
    def _seen_from(self, side):
        """Run a skill for the left hand as the right-hand skill on the mirror-image robot (two-hand mode).

        Inside, the commanded and measured joint vectors are swapped and the left hand's placement stands in for the right
        hand's, so the IK, the placements and the finger targets of the right-hand code apply to the left hand; the body
        checks measure the real left hand (_penetration) and only planned moves are recorded, never driven.
        """
        if side == 'right':
            yield
            return
        read = self.read_joints
        self.command, self._side = self._swap(self.command), 'left'
        self.placement, self.left_placement = self.left_placement, self.placement
        self.read_joints = lambda: self._swap(read())
        try:
            yield
        finally:
            self.command, self._side, self.read_joints = self._swap(self.command), 'right', read
            self.placement, self.left_placement = self.left_placement, self.placement

    def _hinge(self, a):
        """BOOK: turn both hands about their little-finger edges through the BOOK_POSES steps, each a placement of both hands
        with the checks of place_hand (BOOK_SKILLS['hinge']). A refused step stops the turn where it is."""
        way, size = a['object'], a['target']
        if way not in ('open', 'close') or size not in BOOK_HINGE_STEPS:
            return {'status': 'failed', 'reason': 'Choose object open or close and target small, large or full.'}
        if self.selected != 'both_mirrored':
            return {'status': 'failed', 'reason': 'Select both hands with hands both_mirrored first: the hinge turns both.'}
        names = list(BOOK_POSES)
        pose = lambda p: ((p or {}).get('location'), (p or {}).get('palm'))
        where = pose(self.placement)
        current = (0 if where == ('book_waist_center', 'book_closed') else
                   names.index(where[1]) if where[1] in names and where[0] == where[1] else None)
        if current is None or pose(self.left_placement) != where:
            return {'status': 'failed', 'reason': 'Place both hands as a closed book first: place_hand book_waist_center book_closed.'}
        step = 1 if way == 'open' else -1
        goal = int(np.clip(current + step * BOOK_HINGE_STEPS[size], 0, len(names) - 1))
        if goal == current:
            return {'status': 'failed', 'reason': f"The book is already {'open' if way == 'open' else 'closed'} as far as the hands turn."}
        result, reached = None, current
        self.hinging = True
        try:
            for k in range(current + step, goal + step, step):
                result = self.execute({**a, 'skill': 'place_hand', 'object': names[k], 'target': names[k],
                                       'duration_s': a['duration_s'] / abs(goal - current)})
                if result['status'] != 'success':
                    return {**result, 'status': 'failed', 'opening_deg_each_hand': BOOK_DEGREES[reached],
                            'reason': f"The turn stopped at {BOOK_DEGREES[reached]} degrees for each hand: {result.get('reason')}"}
                reached = k
        finally:
            self.hinging = False
        return {**result, 'status': 'success', 'opening_deg_each_hand': BOOK_DEGREES[reached]}

    def _hands_apart(self, start, goal, steps=32):
        """Refuse a move whose joint path would bring the two hands within HANDS_GAP_MIN_M (self-contact is not simulated)."""
        for k in range(1, steps + 1):
            poses = forward(self.model.model, dict(zip(self.names, (start + (goal - start) * k / steps).tolist())))
            right = np.array([m[:3, 3] for p, m in poses.items() if p.startswith('/World/Hand/')])
            left = np.array([m[:3, 3] for p, m in poses.items() if p.startswith('/World/LeftHand/')])
            gap = float(np.min(np.linalg.norm(right[:, None] - left[None], axis=2)))
            if gap < HANDS_GAP_MIN_M:
                raise HandsTooClose(f"The two hands would come within {gap * 1000:.0f} mm of each other "
                                    f"{'on the way' if k < steps else 'at the target'} (limit {HANDS_GAP_MIN_M * 1000:.0f} mm); nothing moved.")

    def _bodies(self, q):
        """Measured-frame stand-in for the hand and forearm bodies at joint values q (forward kinematics)."""
        poses = forward(self.model.model, dict(zip(self.names, np.asarray(q, float).tolist())))
        return {'bodies': {path: {'position': poses[path][:3, 3].tolist(),
                                  'quaternion_wxyz': Rotation.from_matrix(poses[path][:3, :3]).as_quat()[[3, 0, 1, 2]].tolist()}
                           for path in (self.spec['links'][b] for b in self.spec['hand_hulls'])}}

    def _hands_margin(self):
        """Planning margin kept for the physical motion: HANDS_GUARD_MARGIN_M, or the contract's hands_guard_margin_m."""
        return float(self.contract['criteria'].get('hands_guard_margin_m', HANDS_GUARD_MARGIN_M))

    def _hands_limit(self):
        """Deepest hand-hand overlap a planned motion may reach: the contract's bound less the planning margin."""
        return self.contract['criteria']['hands_penetration_max_m'] - self._hands_margin()

    def _touch_backoff_max(self):
        """How far short of its site a touch may stop: TOUCH_BACKOFF_MAX_M, plus a contract's extra planning margin."""
        return TOUCH_BACKOFF_MAX_M + max(0., self._hands_margin() - HANDS_GUARD_MARGIN_M)

    def _hands_path_depth(self, start, goal, step_rad=.05):
        """Deepest hand-hand overlap along a joint path, sampled every step_rad of the largest joint change (at least eight
        samples, the goal included; eight missed a 10 mm overlap in the middle of a 2 rad placement, HELP controls): (depth,
        fraction of the path, measured-frame bodies there). The depth is exact whenever it exceeds _hands_limit, the only case
        the callers act on; only hull pairs that might go that deep are computed exactly."""
        steps = max(8, int(np.ceil(float(np.max(np.abs(goal - start))) / step_rad)))
        best = (-np.inf, 1., None)
        for k in range(1, steps + 1):
            bodies = self._bodies(start + (goal - start) * k / steps)
            depth = -hands_separation(bodies, self.spec, exact_within=-self._hands_limit())
            if depth > best[0]:
                best = (depth, k / steps, bodies)
        return best

    def _hands_clear(self, start, goal, step_rad=.05):
        """Refuse a move whose joint path would push one hand or forearm into the other deeper than _hands_limit (two-handed
        signs with hand contact; self-contact is not simulated). The refusal names the deepest pair of parts, which a refusal
        without them left the model to guess (HELP 343, 2026-10-26)."""
        limit = self._hands_limit()
        depth, where, bodies = self._hands_path_depth(start, goal, step_rad)
        if depth > limit:
            _, right, left = deepest_hand_pair(bodies, self.spec, exact_within=-limit)
            raise HandsTooClose(f"The motion would push the right {part_words(right)} {depth * 1000:.1f} mm into the left "
                                f"{part_words(left)} {'on the way' if where < 1 else 'at the target'} (limit {limit * 1000:.0f} mm: "
                                f"the contract's {self.contract['criteria']['hands_penetration_max_m'] * 1000:.0f} mm less "
                                f"{self._hands_margin() * 1000:.0f} mm kept for the physical motion); nothing moved.")

    def _left_site(self, q, site):
        """World point and outward normal of a left-hand site at joint values q: the middle of the site region's outer face along
        its direction. The left hand is a mirror image, so its palm normal is the negated cross product of hand_frame."""
        if site in FOREARM_SITES or site in WRIST_SITES:
            return self._forearm_site(q, {**FOREARM_SITES, **WRIST_SITES}[site])
        region, direction = {**LEFT_SITES, **I_LEFT_SITES}[site]
        poses = forward(self.model.model, q)
        if direction in ('up', 'down'):
            normal = poses[self.spec['links']['torso_link']][:3, 2] * (1. if direction == 'up' else -1.)
        else:
            keys = ('hand_C_MC', 'index_MCP_VL', 'middle_MCP_VL', 'ring_MCP_VL')
            normal = -hand_frame({f'right_{k}': poses[self.spec['links'][f'left_{k}']][:3, 3] for k in keys})['palmar']
        vertices = np.concatenate([np.asarray(h['vertices']) @ poses[self.spec['links'][f'left_{b}']][:3, :3].T
                                   + poses[self.spec['links'][f'left_{b}']][:3, 3]
                                   for b in HAND_REGIONS[region] if f'left_{b}' in self.spec['hand_hulls']
                                   for h in self.spec['hand_hulls'][f'left_{b}']])
        # The middle of the outer face: the vertices within 6 mm of the furthest one along the direction, lifted onto its plane
        # (the centroid of the whole region lies over lower parts of a fist's top, where a hand set on it would hover).
        reach = vertices @ normal
        face = vertices[reach >= reach.max() - .006].mean(axis=0)
        return face + (float(reach.max()) - float(face @ normal)) * normal, normal

    def _forearm_site(self, q, fraction):
        """World point and outward normal (body up) of a left-forearm site at joint values q: the top of the left forearm above
        the point fraction of the way from the wrist (wrist_yaw_link origin) to the elbow (elbow_link origin). The top is where
        the vertical line through that point leaves the forearm's collider hulls, from their facet planes: a hull's vertices
        lie mostly at its ends, so a vertex-based face would put the site over the wrist."""
        poses = forward(self.model.model, q)
        up = poses[self.spec['links']['torso_link']][:3, 2]
        wrist, elbow = (poses[self.spec['links'][f'left_{n}']][:3, 3] for n in ('wrist_yaw_link', 'elbow_link'))
        point = wrist + fraction * (elbow - wrist)
        tops = []
        for body in HAND_REGIONS['forearm']:
            pose = poses[self.spec['links'][f'left_{body}']]
            for hull in self.spec['hand_hulls'].get(f'left_{body}', []):
                planes = np.asarray(hull['equations'], float)  # inside where normal . x + offset <= 0
                normals = planes[:, :3] @ pose[:3, :3].T
                offsets = planes[:, 3] - normals @ pose[:3, 3]
                rate, value = normals @ up, normals @ point + offsets  # along point + t * up: value + t * rate <= 0
                flat = np.abs(rate) < 1e-9
                if np.any(flat & (value > 0)):
                    continue  # the line runs outside a facet parallel to it
                upper, lower = rate > 1e-9, rate < -1e-9
                top = float(np.min(-value[upper] / rate[upper]))
                bottom = float(np.max(-value[lower] / rate[lower])) if lower.any() else -np.inf
                if bottom <= top:
                    tops.append(top)
        if not tops:
            raise ValueError('The vertical line through the left forearm site misses the forearm collider hulls')
        return point + max(tops) * up, up

    def _right_point(self, q, region, toward):
        """The right region's hull vertex farthest along toward, as (link, local position) for the IK."""
        poses = forward(self.model.model, q)
        best = None
        for b in (WRIST_BODIES if region in WRIST_TOUCH_REGIONS else WRITING_FINGER_BODIES if region in WRITING_TOUCH_REGIONS
                  else HAND_REGIONS[region]):
            for h in self.spec['hand_hulls'].get(f'right_{b}', []):
                local = np.asarray(h['vertices'])
                pose = poses[self.spec['links'][f'right_{b}']]
                reach = (local @ pose[:3, :3].T + pose[:3, 3]) @ toward
                k = int(np.argmax(reach))
                if best is None or reach[k] > best[0]:
                    best = (float(reach[k]), (f'right_{b}', local[k]))
        return best[1]

    def _penetration(self, q):
        """Refuse a pose whose hand would sink deeper into the body hulls than the contract allows.

        Hand-body contact is not resolved physically here, so a contact skill must not command
        a pose that places other hand parts inside the body (a fist with its thumb tip on the chin).
        """
        root = '/World/Hand/'
        if self._side == 'left':  # q is the mirror-image robot's: measure the real left hand against the real body
            q, root = dict(zip(self.names, self._swap([q[n] for n in self.names]).tolist())), '/World/LeftHand/'
        poses = forward(self.model.model, q)
        inverse = np.linalg.inv(poses[self.spec['links']['torso_link']])
        points = [(inverse @ poses[path])[:3, 3] for path in self.spec['links'].values() if path.startswith(root)]
        depth = float(hull_distance(np.array(points), hull_arrays(self.spec)).min())
        limit = self.contract['criteria'].get('penetration_max_m', .01)
        if depth < -limit:
            return {'status': 'failed', 'predicted_hand_hull_distance_m': depth,
                    'reason': f'Requested contact pose would push the hand {-depth * 1000:.0f} mm into the body (limit {limit * 1000:.0f} mm); '
                              'stopped before it. Change the handshape or palm orientation.'}
        return None

    def _path_penetration(self, start, goal, steps=8):
        """Refuse a move whose joint path would sink the hand deeper into the body than the contract allows on the way.

        The drives follow joint targets interpolated on a straight line from start to goal, so poses on that line are
        the poses the hand passes through. BED 387 _01 swept 11 mm into the head while approaching the side of the face.
        """
        for k in range(1, steps):
            w = k / steps
            refused = self._penetration({n: (1 - w) * start.get(n, 0.) + w * v for n, v in goal.items()})
            if refused:
                depth = -refused['predicted_hand_hull_distance_m']
                return {**refused, 'reason': (f'The motion would sweep the hand {depth * 1000:.0f} mm into the body on the way (limit '
                                              f"{self.contract['criteria'].get('penetration_max_m', .01) * 1000:.0f} mm); nothing moved. "
                                              'Approach from another placement or palm orientation.')}
        return None

    def _finger_penetration(self, goal):
        """Refuse a finger motion that would push part of the hand into the body, at its end or on the way.

        WOMAN 384 gloss-only _01: a refused chin touch had left the hand at its approach pose, 5 cm out, and extending the
        thumb there pushed its tip 13 mm into the chin; the finger skills carried no body check.
        """
        q = dict(zip(self.names, goal.tolist()))
        refused = self._penetration(q) or self._path_penetration(self.joints(), q)
        if refused:
            depth = -refused['predicted_hand_hull_distance_m']
            return {**refused, 'reason': (f'The finger motion would push part of the hand {depth * 1000:.0f} mm into the body (limit '
                                          f"{self.contract['criteria'].get('penetration_max_m', .01) * 1000:.0f} mm); nothing moved. "
                                          'Move the hand away from the body first, or choose another handshape.')}
        return None

    def body(self):
        """Body frame (shoulder midpoint, torso axes) from the measured joint state."""
        poses = forward(self.model.model, dict(zip(self.names, np.asarray(self.read_joints(), float).tolist())))
        links = self.spec['links']
        torso = poses[links['torso_link']]
        origin = np.mean([poses[links[f'{s}_shoulder_pitch_link']][:3, 3] for s in ('left', 'right')], axis=0)
        return origin, torso[:3, :3]

    def observe(self):
        f = self.sample()
        m = measurements(f, self.spec)
        contact = ({'contact': {'site_offsets_m': m['site_offsets'], 'hand_hull_distance_min_m': m['hand_hull_distance_min_m'],
                                'finger_spread_rad': m['finger_spread_rad'],
                                'finger_fan_rad': float(sum(m['finger_spread_rad'].values())),
                                'thumb_extension_m': m['thumb_extension_m'], 'hand_points_body_m': m['hand_points_body_m'],
                                'hand_point_hull_distance_m': m['hand_point_hull_distance_m'],
                                'current_contact': list(self.contact) if self.contact else None}}
                   if self.contact_family else {})
        fields = (YES_FINGER_FIELDS[:1] + CONTACT_FINGER_FIELDS if self.mirror or self.two else CONTACT_FINGER_FIELDS if self.contact_family
                  else YES_FINGER_FIELDS)
        if self.mirror or self.two:
            left = m['left']
            contact['left_hand_mirrored'] = {
                **{k: left[k] for k in ('palm_center_body_m', 'palm_normal_body', 'metacarpal_body', 'body_clearance_m', 'hand_hull_distance_min_m')},
                'finger_fan_rad': float(sum(left['finger_spread_rad'].values())), 'finger_spread_rad': left['finger_spread_rad'],
                'thumb_extension_m': left['thumb_extension_m'],
                'note': 'The left hand measured as its mirror image: compare it with hand; its y, like the right hand\'s, is negative on its own side.'}
            contact['left_fingers'] = {name: {k: left['fingers'][KEYS[name]][k] for k in fields} for name in FINGERS[1:]}
            contact['left_thumb'] = left['thumb']
            contact['hands_gap_m'] = m['hands_gap_m']
        if self.two:
            contact['active_hands'] = self.selected
            contact['left_placement'] = copy.deepcopy(self.left_placement)
        if self.hand_contact_allowed:
            contact['hands_separation_m'] = m['hands_separation_m']
            contact['hand_regions_m'] = m['hand_regions_m']
            contact['hand_touch'] = list(self.hand_touch[:2]) if self.hand_touch else None
        if self.contract.get('family') in ('two_hand_forearm_pass', *FOREARM_SITE_FAMILIES):
            contact['left_forearm_body_m'] = m['left_forearm_body_m']
        if self.contract.get('family') in WRIST_SITE_FAMILIES:
            contact['wrists_gap_m'], contact['wrists_body_m'] = m['wrists_gap_m'], m['wrists_body_m']
        if self.contract.get('family') in SITE_PALM_STROKE_FAMILIES:
            contact['index_middle_gap_m'] = m['index_middle_gap_m']
        return {**contact, 'time_s': f['t'],
                'hand': {k: m[k] for k in ('palm_center_body_m', 'palm_normal_body', 'metacarpal_body', 'body_clearance_m')
                         + (('thumb_side_body',) if self.hand_contact_allowed or self.contract.get('family') == 'site_squeeze' else ())},
                'fingers': {name: {k: m['fingers'][KEYS[name]][k] for k in fields} for name in FINGERS[1:]},
                'thumb': m['thumb'], 'wrist': {'flexion_rad': m['wrist_flexion_rad'], 'deviation_rad': m['wrist_deviation_rad']},
                'placement': copy.deepcopy(self.placement),
                'robot': {'joint_names': self.names, 'joint_positions_rad': f['joint_positions_rad']},
                'source_condition': self.contract['source_condition'], 'persona': self.contract['persona'],
                'measurement_provenance': 'Measured robot rigid-body poses; body frame from the measured torso and shoulders; no human annotations or commanded targets.'}

    def _move(self, target, duration, label, joints):
        if self._plan is not None:  # two-hand mode plans each hand's move first, then drives them together
            self._plan.append((np.asarray(target, float).copy(), duration, list(joints)))
            return {'status': 'success', 'max_joint_target_error_rad': 0.}
        if self.mirror or self.two:
            if self.mirror and self.mirroring:
                target = self._mirrored(target)
                joints = [*joints, *(self.twins[n] for n in joints if n in self.twins)]
            if np.any(target != self.command):
                (self._hands_clear if self.hand_contact_allowed else self._hands_apart)(self.command, np.asarray(target, float))
        start = self.command.copy()
        steps = max(1, round(duration * self.hz))
        for i in range(steps):
            w = (i + 1) / steps
            w = w * w * (3 - 2 * w)
            self.advance(start * (1 - w) + target * w, 'policy:' + label)
        self.command = target
        measured = np.asarray(self.read_joints(), float)
        moved = [self.index[n] for n in joints] or list(range(len(self.names)))
        error = float(np.max(np.abs(measured[moved] - target[moved])))
        return {'status': 'success' if error < TRACKING_TOLERANCE_RAD else 'failed', 'max_joint_target_error_rad': error}

    def _target(self, solution, joints):
        target = self.command.copy()
        for n in joints:
            target[self.index[n]] = solution[n]
        return target

    def _hand_axes(self, placement):
        origin, axes = self.body()
        metacarpal, palm = (axes @ np.asarray(v) for v in self.orientations[placement['palm']])
        base = np.column_stack([metacarpal, np.cross(metacarpal, palm), palm])
        offsets = placement['wrist_offsets_rad']
        base = rotate(base, base[:, 0], offsets['twist'])
        base = rotate(base, -base[:, 2], offsets['wave'])
        return origin, axes, rotate(base, base[:, 1], offsets['nod'])

    def reachability(self, locations=None, sites=None):
        """Placements, and touches of this contract's sites, that the skills' own IK reaches from rest.

        Computed once with the rest fingers; with another handshape a touch can still be refused
        for penetration. Lets a planner skip poses the arm cannot reach instead of spending decisions.
        """
        arm = self.model.arm
        rest = {**self.joints(), **{n: float(self.rest[self.index[n]]) for n in arm}}
        within = lambda e, tol: e['position_m'] <= tol['position_m'] and e['rotation_rad'] <= tol['rotation_rad']
        placed = {}

        def place(location, palm):
            if (location, palm) not in placed:
                placement = {'location': location, 'palm': palm, 'center_body_m': list(self.locations[location]),
                             'wrist_offsets_rad': {k: 0. for k in WRIST_AXES}}
                origin, axes, hand_axes = self._hand_axes(placement)
                q, error = self.model.solve(rest, center=origin + axes @ np.asarray(self.locations[location]), axes=hand_axes, joints=arm)
                placed[location, palm] = (q, origin, axes, hand_axes) if within(error, IK_TOLERANCE) else None
                if placed[location, palm] and self.mirror and not apart(location, palm):
                    placed[location, palm] = None
            return placed[location, palm]

        def apart(location, palm):
            try:  # the mirrored left hand must stay clear of the right one on the way from rest
                self._hands_apart(self._mirrored(self.rest), self._mirrored(self._target(placed[location, palm][0], arm)))
            except HandsTooClose:
                return False
            return True

        placements = {loc: [o for o in self.offered(self.orientations) if place(loc, o)]
                      for loc in (locations or self.offered(self.locations)) if loc != 'rest'}
        if self.two:  # one hand alone reaches the table above; both hands at once also need the mirror image clear of it
            both = {loc: [o for o in palms if apart(loc, o)] for loc, palms in placements.items()}
        def reachable(approach, s, point):
            palms = []
            for palm in self.offered(self.orientations):
                if place(approach, palm) is None:
                    continue
                q, origin, axes, hand_axes = place(approach, palm)
                surface, normal = origin + axes @ np.asarray(s['point_body_m']), axes @ np.asarray(s['normal_body'])
                for offset in (APPROACH_M, SURFACE_OFFSET_M):
                    q, error = self.model.solve(q, axes=hand_axes, joints=arm, rotation_weight=.5,
                                                point=(CONTACT_POINTS[point], surface + offset * normal))
                    if not within(error, CONTACT_TOLERANCE):
                        break
                else:
                    palms.append(palm)
            return palms

        touches = {}
        for site in dict.fromkeys(self.sites if sites is None else sites):
            approach, s = SITE_APPROACH.get(site, 'neutral_space_chin_height'), self.spec['contact_sites'][site]
            touches[site] = {'from_location': approach, **{point: reachable(approach, s, point) for point in self.contract_points}}
            alternates = {loc: {point: reachable(loc, s, point) for point in self.contract_points} for loc in SITE_ALTERNATE_APPROACH.get(site, ())}
            if alternates:
                touches[site]['also_from'] = alternates
        table = {'placements_reachable_from_rest': placements, 'touches_reachable': touches,
                 'note': ('Computed once from the rest posture with the IK the skills use, for the hand points this contract scores. '
                          'A listed placement or touch can still be refused when it would push the hand into the body at the target or on the '
                          'way there, which depends on the handshape and the placement it starts from; also_from lists further '
                          'placements to start from.')}
        if self.two:
            table['placements_reachable_with_both_hands'] = both
            table['note'] += (' placements_reachable_from_rest holds for one hand moving alone (the left hand at the mirror image of the '
                              'named location); placements_reachable_with_both_hands also keeps the two hands apart when both move '
                              'there together from rest.')
        return table

    def execute(self, a):
        """Run one action. A two-handed motion that would bring the hands together is refused without moving."""
        saved = copy.deepcopy(self.placement), copy.deepcopy(self.left_placement), self.contact
        try:
            return self._execute(a)
        except HandsTooClose as refused:
            self.placement, self.left_placement, self.contact = saved
            return {'status': 'failed', 'reason': str(refused)}

    def _execute(self, a):
        """Two-hand mode: plan the action for each selected hand, then drive the planned moves together."""
        if not self.two or a['skill'] not in SIDED_SKILLS:
            return self._execute_one(a)
        sides = ('right',) if self.selected == 'right' else ('left',) if self.selected == 'left' else ('right', 'left')
        saved = copy.deepcopy(self.placement), copy.deepcopy(self.left_placement)
        planned, results = {}, {}
        for side in sides:
            act = dict(a)
            if side == 'left' and self.selected == 'both_opposite':
                if a['skill'] == 'move':
                    act['object'] = OPPOSITE_MOVES.get(a['object'], a['object'])
                elif a['skill'] == 'wrist':
                    act['target'] = OPPOSITE_WRIST.get(a['target'], a['target'])
            with self._seen_from(side):
                self._plan = []
                try:
                    result = self._execute_one(act)
                finally:
                    plan, self._plan = self._plan, None
            if result['status'] != 'success':
                self.placement, self.left_placement = saved
                return {**{k: v for k, v in result.items() if k not in ('hand', 'thumb', 'wrist', 'finished')}, 'finished': False,
                        'refused_hand': side, 'reason': f"{side} hand: {result.get('reason', 'failed')} Nothing moved."}
            if len(plan) != 1:
                raise RuntimeError(f'{a["skill"]} planned {len(plan)} moves for one hand')
            planned[side], results[side] = plan[0], {k: v for k, v in result.items() if k in ('ik_error',)}
        goal, duration, joints = self.command.copy(), 0., []
        for side, (target, seconds, names) in planned.items():
            if side == 'left':  # back from the mirror-image robot to the real left joints
                target, names = self._swap(target), [self.twins[n] for n in names]
            for n in names:
                goal[self.index[n]] = target[self.index[n]]
            duration, joints = max(duration, seconds), joints + names
        result = self._move(goal, duration, a['skill'], joints)
        if a['skill'] == 'handshape' and result['status'] != 'success':
            result = {**self._move(self.command.copy(), HANDSHAPE_SETTLE_S, a['skill'], joints), 'settled_s': HANDSHAPE_SETTLE_S}
        obs = self.observe()
        result.update(finished=False, moved_hands=list(sides), hands=results, hand=obs['hand'], thumb=obs['thumb'], wrist=obs['wrist'],
                      left_hand_mirrored=obs['left_hand_mirrored'], hands_gap_m=obs['hands_gap_m'])
        return result

    def _execute_one(self, a):
        skill, obj, target = a['skill'], a['object'], a['target']
        speed = a['speed_scale']
        if skill == 'place_hand':
            if (obj not in self.locations or (obj != 'rest' and target not in self.orientations)
                    or (not self.hinging and {obj, target} & self.hinge_steps)):
                return {'status': 'failed', 'reason': 'Choose a named location and, except for rest, a palm orientation.'}
            arm = self.model.arm
            if obj == 'rest':
                goal = self.command.copy()
                for n in arm:
                    goal[self.index[n]] = self.rest[self.index[n]]
                error = {'position_m': 0., 'rotation_rad': 0.}
            else:
                placement = {'location': obj, 'palm': target, 'center_body_m': list(self.locations[obj]),
                             'wrist_offsets_rad': {k: 0. for k in WRIST_AXES}}
                origin, axes, hand_axes = self._hand_axes(placement)
                center = origin + axes @ np.asarray(self.locations[obj])
                # BOOK: a pose reached before is solved again from the arm posture it had then, so that closing the book retraces
                # the opening (solved from the open posture, the closing arm swings the forearms into each other).
                book_key = (self._side, 'book_20' if obj == 'book_waist_center' else obj)
                seed = {**self.joints(), **self.book_seeds.get(book_key, {})} if self.book_family else self.joints()
                solution, error = self.model.solve(seed, center=center, axes=hand_axes, joints=arm)
                if error['position_m'] > IK_TOLERANCE['position_m'] or error['rotation_rad'] > IK_TOLERANCE['rotation_rad']:
                    # A local solve can stall far from the rest posture (for example after a contact at
                    # the chin); retry from rest and keep the closer solution.
                    seed = {**self.joints(), **{n: float(self.rest[self.index[n]]) for n in arm}}
                    retry, retry_error = self.model.solve(seed, center=center, axes=hand_axes, joints=arm)
                    if retry_error['position_m'] + retry_error['rotation_rad'] < error['position_m'] + error['rotation_rad']:
                        solution, error = retry, retry_error
                if error['position_m'] > IK_TOLERANCE['position_m'] or error['rotation_rad'] > IK_TOLERANCE['rotation_rad']:
                    return {'status': 'failed', 'reason': 'Requested location and palm orientation are outside the reachable arm range; nothing moved.',
                            'ik_error': error}
                goal = self._target(solution, arm)
            refused = self._penetration(dict(zip(self.names, goal.tolist()))) or self._path_penetration(self.joints(), dict(zip(self.names, goal.tolist())))
            if refused:  # BED's spread-hand placement beside the head swept 11 mm into the head on the way (caught by the checker only)
                return refused
            if self.book_family and (obj in BOOK_POSES or obj == 'book_waist_center'):
                self.book_seeds.setdefault(book_key, {n: solution[n] for n in arm})
            self.contact, self.placement = None, (placement if obj != 'rest' else None)  # only a placement that moves forgets a contact
            self.hand_touch = None
            span = float(np.max(np.abs(goal - self.command)))
            result = self._move(goal, max(a['duration_s'] / speed, span / ARM_SPEED_RAD_S), skill, arm)
            result['ik_error'] = error
        elif skill in ('fold', 'extend'):
            if obj not in FINGERS:
                return {'status': 'failed', 'reason': 'Choose a named finger.'}
            key = KEYS[obj]
            values = {}
            if obj == 'thumb':
                values = dict(zip(THUMB_JOINTS, THUMB_FOLD if skill == 'fold' else THUMB['extended']))
            else:
                values = {j: (v * (.5 if target == 'half' else 1.) if skill == 'fold' else 0.) for j, v in CLOSED.items()}
            names = [f'right_{key}_{j}' for j in values]
            goal = self.command.copy()
            for n, j in zip(names, values):
                goal[self.index[n]] = values[j]
            refused = self._finger_penetration(goal)
            if refused:
                return refused
            result = self._move(goal, 1. / speed, skill, names)
        elif skill == 'spread' and self.contact_family:
            if target not in SPREAD:
                return {'status': 'failed', 'reason': 'Choose spread or together.'}
            names = [f'right_{k}_MCP_AA' for k in SPREAD[target]]
            goal = self.command.copy()
            for n, v in zip(names, SPREAD[target].values()):
                goal[self.index[n]] = v
            refused = self._finger_penetration(goal)
            if refused:
                return refused
            result = self._move(goal, 1. / speed, skill, names)
        elif skill in ('touch', 'release') and self.contact_family:
            if self.placement is None:
                return {'status': 'failed', 'reason': 'Place the hand at a named location first.'}
            if skill == 'touch' and (obj not in self.spec['contact_sites'] or target not in CONTACT_POINTS):
                return {'status': 'failed', 'reason': 'Choose a contact site and a hand point (thumb_tip or index_tip).'}
            if skill == 'release' and self.contact is None:
                return {'status': 'failed', 'reason': 'No current contact to release.'}
            site_name, point = (obj, target) if skill == 'touch' else self.contact
            site = self.spec['contact_sites'][site_name]
            origin, axes, hand_axes = self._hand_axes(self.placement)
            surface, normal = origin + axes @ np.asarray(site['point_body_m']), axes @ np.asarray(site['normal_body'])
            arm = self.model.arm
            stages = [APPROACH_M, SURFACE_OFFSET_M] if skill == 'touch' else [APPROACH_M]
            result = {'status': 'success'}
            for offset in stages:
                solution, error = self.model.solve(self.joints(), axes=hand_axes, joints=arm, rotation_weight=.5,
                                                   point=(CONTACT_POINTS[point], surface + offset * normal))
                if error['position_m'] > CONTACT_TOLERANCE['position_m'] or error['rotation_rad'] > CONTACT_TOLERANCE['rotation_rad']:
                    return {'status': 'failed', 'reason': 'Requested contact pose exceeds the arm range; stopped before it.', 'ik_error': error}
                refused = self._penetration(solution) or self._path_penetration(self.joints(), solution)
                if refused:
                    return refused
                goal = self._target(solution, arm)
                span = float(np.max(np.abs(goal - self.command)))
                duration = max(a['duration_s'] / speed / len(stages), span / ARM_SPEED_RAD_S)
                result = self._move(goal, duration, skill, arm)
                result['ik_error'] = error
                if result['status'] != 'success':
                    break
            self.contact = (site_name, point) if skill == 'touch' else None
        elif skill == 'slide' and self.contact_family:
            if self.contact is None or obj not in self.spec['contact_sites']:
                return {'status': 'failed', 'reason': 'Slide needs a current contact and a named destination contact site.'}
            point = self.contact[1]
            (y0, h0), (y1, h1) = (self.spec['contact_sites'][n]['lateral_height_m'] for n in (self.contact[0], obj))
            origin, axes, hand_axes = self._hand_axes(self.placement)
            middle = np.asarray(self.spec['body_frame_origin_torso_m'])
            arm, q, path = self.model.arm, self.joints(), []
            steps = max(2, int(np.ceil(max(abs(y1 - y0), abs(h1 - h0)) / .005)))  # a waypoint every 5 mm keeps the point near the surface
            for k in range(1, steps + 1):
                hit = surface_point(self.spec['body_hulls'], middle, y0 + k / steps * (y1 - y0), h0 + k / steps * (h1 - h0))
                if hit is None:
                    return {'status': 'failed', 'reason': 'The slide path leaves the body surface; nothing moved.'}
                q, error = self.model.solve(q, axes=hand_axes, joints=arm, rotation_weight=.5,
                                            point=(CONTACT_POINTS[point], origin + axes @ (hit[0] + SURFACE_OFFSET_M * hit[1])))
                if error['position_m'] > CONTACT_TOLERANCE['position_m'] or error['rotation_rad'] > CONTACT_TOLERANCE['rotation_rad']:
                    return {'status': 'failed', 'reason': 'The slide path exceeds the arm range; nothing moved.', 'ik_error': error}
                refused = self._penetration(q) or self._path_penetration(path[-1] if path else self.joints(), q)
                if refused:
                    return {**refused, 'reason': refused['reason'].replace('stopped before it', 'nothing moved')}
                path.append(q)
            result = {'status': 'success'}
            for q in path:
                goal = self._target(q, arm)
                span = float(np.max(np.abs(goal - self.command)))
                result = self._move(goal, max(a['duration_s'] / speed / len(path), span / ARM_SPEED_RAD_S), skill, arm)
                if result['status'] != 'success':
                    break
            if result['status'] == 'success':
                self.contact = (obj, point)
        elif skill == 'thumb':
            if target not in THUMB:
                return {'status': 'failed', 'reason': 'Choose across_fingers, beside_index or extended.'}
            names = [f'right_thumb_{j}' for j in THUMB_JOINTS]
            goal = self.command.copy()
            for n, v in zip(names, THUMB[target]):
                goal[self.index[n]] = v
            refused = self._finger_penetration(goal)
            if refused:
                return refused
            result = self._move(goal, 1. / speed, skill, names)
        elif skill in ('wrist', 'move'):
            if self.placement is None:
                return {'status': 'failed', 'reason': 'Place the hand at a named location first.'}
            if (skill == 'wrist' and (obj not in WRIST_AXES or target not in WRIST)) or (skill == 'move' and (obj not in MOVES or target not in STEPS)):
                return {'status': 'failed', 'reason': 'Unsupported object/target combination for this skill.'}
            placement = copy.deepcopy(self.placement)
            if skill == 'wrist':
                change = WRIST[target] - placement['wrist_offsets_rad'][obj]
                placement['wrist_offsets_rad'][obj] = WRIST[target]
                joints = [n for n in self.model.arm if '_wrist_' in n]
            else:
                placement['center_body_m'] = (np.asarray(placement['center_body_m']) + STEPS[target] * np.asarray(MOVES[obj])).tolist()
                joints = self.model.arm
                self.hand_touch = None
            origin, axes, hand_axes = self._hand_axes(placement)
            center = None if skill == 'wrist' else origin + axes @ np.asarray(placement['center_body_m'])
            turning_in_contact = skill == 'wrist' and self.contact is not None
            if turning_in_contact:
                # A touching hand turns about its contact point (a fingertip twisted on the cheek): the whole arm keeps
                # the point where it is. The turn is taken from the current axes, which a touch may tilt by up to 20 degrees.
                q, link = self.joints(), CONTACT_POINTS[self.contact[1]]
                now = self.model.frame(q)[1]
                axis = {'twist': now[:, 0], 'wave': -now[:, 2], 'nod': now[:, 1]}[obj]
                joints = self.model.arm
                solution, error = self.model.solve(q, axes=rotate(now, axis, change), joints=joints, rotation_weight=.5,
                                                   point=(link, self.model.link_position(q, link)))
                if error['position_m'] > CONTACT_TOLERANCE['position_m'] or error['rotation_rad'] > IK_TOLERANCE['rotation_rad']:
                    return {'status': 'failed', 'reason': 'The arm cannot turn the hand this far about the touching point; nothing moved.',
                            'ik_error': error}
                refused = self._penetration(solution) or self._path_penetration(q, solution)
                if refused:
                    return refused
            else:
                solution, error = self.model.solve(self.joints(), center=center, axes=hand_axes, joints=joints)
                if (center is not None and error['position_m'] > IK_TOLERANCE['position_m']) or error['rotation_rad'] > IK_TOLERANCE['rotation_rad']:
                    return {'status': 'failed', 'reason': 'Requested hand pose exceeds the arm or wrist range; nothing moved.', 'ik_error': error}
            goal = self._target(solution, joints)
            if not turning_in_contact:
                refused = self._penetration(dict(zip(self.names, goal.tolist()))) or self._path_penetration(self.joints(), dict(zip(self.names, goal.tolist())))
                if refused:
                    return refused
            span = float(np.max(np.abs(goal - self.command)))
            limit = WRIST_SPEED_RAD_S if skill == 'wrist' and not turning_in_contact else ARM_SPEED_RAD_S
            result = self._move(goal, max(a['duration_s'] / speed, span / limit), skill, joints)
            result['ik_error'] = error
            self.placement = placement
        elif skill == 'handshape' and (self.mirror or self.two):
            if obj not in self.handshapes:
                return {'status': 'failed', 'reason': f"Choose a named handshape: {', '.join(self.handshapes)}."}
            goal = self.command.copy()
            for n, v in self.handshapes[obj].items():
                goal[self.index[n]] = v
            refused = self._finger_penetration(goal)
            if refused:
                return refused
            result = self._move(goal, max(a['duration_s'] / speed, HANDSHAPE_MIN_S), skill, list(self.handshapes[obj]))
            if result['status'] != 'success':
                result = {**self._move(self.command.copy(), HANDSHAPE_SETTLE_S, skill, list(self.handshapes[obj])),
                          'settled_s': HANDSHAPE_SETTLE_S}
        elif skill == 'hands' and self.two:
            if obj not in HAND_SELECTIONS:
                return {'status': 'failed', 'reason': f"Choose the hands to move: {', '.join(HAND_SELECTIONS)}."}
            self.selected = obj
            result = {'status': 'success', 'active_hands': obj}
        elif skill in ('touch_hand', 'release_hand') and self.hand_contact_allowed:
            if self.placement is None:
                return {'status': 'failed', 'reason': 'Place the right hand at a named location first.'}
            if skill == 'touch_hand' and (obj not in self.left_sites or target not in self.right_touch_regions):
                return {'status': 'failed', 'reason': (f"Choose a left-hand site ({', '.join(self.left_sites)}) and a right-hand part "
                                                       f"({', '.join(self.right_touch_regions)}).")}
            if skill == 'release_hand' and self.hand_touch is None:
                return {'status': 'failed', 'reason': 'No current hand contact to release.'}
            site = obj if skill == 'touch_hand' else self.hand_touch[0]
            surface, normal = self._left_site(self.joints(), site)  # the left hand stays put during this action
            point = self._right_point(self.joints(), target, -normal) if skill == 'touch_hand' else self.hand_touch[2]
            hand_axes = self._hand_axes(self.placement)[2]
            arm = self.model.arm
            stages = [APPROACH_M, SURFACE_OFFSET_M] if skill == 'touch_hand' else [APPROACH_M]
            result = {'status': 'success'}
            for offset in stages:
                # The contact stage stops short where another part of the right hand would press into the left one deeper than
                # _hands_limit on the way in or at the site (an A fist over a palm-up B hand meets its thumb base first); _move
                # refuses it only beyond the back-off.
                backoff = (np.arange(0., self._touch_backoff_max() + 1e-9, TOUCH_BACKOFF_STEP_M) if skill == 'touch_hand' and offset == SURFACE_OFFSET_M
                           else (0.,))
                pressed = None  # the parts that would meet too deep at the site, for the result
                for short in backoff:
                    solution, error = self.model.solve(self.joints(), axes=hand_axes, joints=arm, rotation_weight=.5,
                                                       point=(point, surface + (offset + short) * normal))
                    if error['position_m'] > CONTACT_TOLERANCE['position_m'] or error['rotation_rad'] > CONTACT_TOLERANCE['rotation_rad']:
                        return {'status': 'failed', 'reason': 'Requested hand contact pose exceeds the arm range; stopped before it.', 'ik_error': error}
                    refused = self._penetration(solution) or self._path_penetration(self.joints(), solution)
                    if refused:
                        return refused
                    goal = self._target(solution, arm)
                    if len(backoff) == 1:
                        break
                    depth, _, bodies = self._hands_path_depth(self.command, goal)  # the path in from the approach point, as _move checks it
                    if depth <= self._hands_limit():
                        break
                    if pressed is None:
                        pressed = (*deepest_hand_pair(bodies, self.spec, exact_within=-self._hands_limit())[1:], depth)
                span = float(np.max(np.abs(goal - self.command)))
                try:
                    result = self._move(goal, max(a['duration_s'] / speed / len(stages), span / ARM_SPEED_RAD_S), skill, arm)
                except HandsTooClose as refused:
                    if offset == stages[0]:
                        raise  # nothing has moved yet
                    return {'status': 'failed', 'reason': str(refused).replace(
                        'nothing moved.', 'the right hand stopped at the approach point, 5 cm out from the site.')}
                result['ik_error'] = error
                if len(backoff) > 1:
                    result['stopped_short_m'] = float(short)
                    if pressed:
                        right, left, depth = pressed
                        result['stopped_short_because'] = (f"further in, the right {part_words(right)} would press {depth * 1000:.1f} mm into "
                                                           f"the left {part_words(left)} (limit {self._hands_limit() * 1000:.0f} mm)")
                if result['status'] != 'success':
                    break
            self.hand_touch = (site, target, point) if skill == 'touch_hand' else None
        elif skill == 'slide_hand' and self.slide_hand_allowed:
            if self.hand_touch is None:
                return {'status': 'failed', 'reason': 'Touch the left hand first (touch_hand); nothing moved.'}
            if obj not in MOVES or target not in STEPS:
                return {'status': 'failed', 'reason': 'Choose a body direction and small or large.'}
            site, _, point = self.hand_touch
            q0 = self.joints()
            surface, normal = self._left_site(q0, site)  # the left hand stays put during this action
            origin, axes, hand_axes = self._hand_axes(self.placement)
            along = axes @ np.asarray(MOVES[obj], float)
            along = along - (along @ normal) * normal  # within the touched surface's plane
            if np.linalg.norm(along) < .2:
                return {'status': 'failed', 'reason': 'That direction points into or out of the touched surface; slide along it. Nothing moved.'}
            along /= np.linalg.norm(along)
            pose = forward(self.model.model, q0)[self.spec['links'][point[0]]]
            start = pose[:3, :3] @ np.asarray(point[1], float) + pose[:3, 3]
            arm, q, path = self.model.arm, q0, []
            steps = max(2, int(np.ceil(STEPS[target] / .005)))  # a waypoint every 5 mm keeps the point at its distance from the surface
            for k in range(1, steps + 1):
                q, error = self.model.solve(q, axes=hand_axes, joints=arm, rotation_weight=.5,
                                            point=(point, start + k / steps * STEPS[target] * along))
                if error['position_m'] > CONTACT_TOLERANCE['position_m'] or error['rotation_rad'] > CONTACT_TOLERANCE['rotation_rad']:
                    return {'status': 'failed', 'reason': 'The slide path exceeds the arm range; nothing moved.', 'ik_error': error}
                refused = self._penetration(q) or self._path_penetration(path[-1] if path else q0, q)
                if refused:
                    return {**refused, 'reason': refused['reason'].replace('stopped before it', 'nothing moved')}
                path.append(q)
            # The whole path against the other hand before anything moves, as touch_hand's contact stage checks its way in.
            previous = self.command
            for q in path:
                goal = self._target(q, arm)
                depth, where, bodies = self._hands_path_depth(previous, goal)
                if depth > self._hands_limit():
                    _, right, left = deepest_hand_pair(bodies, self.spec, exact_within=-self._hands_limit())
                    return {'status': 'failed', 'reason': (f"The slide would push the right {part_words(right)} {depth * 1000:.1f} mm into the "
                                                           f"left {part_words(left)} (limit {self._hands_limit() * 1000:.0f} mm: the contract's "
                                                           f"{self.contract['criteria']['hands_penetration_max_m'] * 1000:.0f} mm less "
                                                           f"{self._hands_margin() * 1000:.0f} mm kept for the physical motion); nothing moved.")}
                previous = goal
            result = {'status': 'success'}
            for q in path:
                goal = self._target(q, arm)
                span = float(np.max(np.abs(goal - self.command)))
                try:
                    result = self._move(goal, max(a['duration_s'] / speed / len(path), span / ARM_SPEED_RAD_S), skill, arm)
                except HandsTooClose as refused:
                    return {'status': 'failed', 'reason': str(refused).replace('nothing moved.', 'the slide stopped part way.')}
                if result['status'] != 'success':
                    break
        elif skill == 'mirror' and self.mirror:
            # Control-only switch, absent from the model's skill list: right_hand_only controls leave the left side at rest.
            self.mirroring = obj != 'off'
            result = {'status': 'success'}
        elif skill == 'hinge' and self.book_family:
            return self._hinge(a)
        elif skill in ('hold', 'observe', 'done'):
            duration = a['duration_s'] if skill == 'hold' else 1. if skill == 'done' else .025
            result = self._move(self.command.copy(), duration, skill, [])
        else:
            return {'status': 'failed', 'reason': 'Unknown skill.'}
        obs = self.observe()
        result.update(finished=skill == 'done', hand=obs['hand'], thumb=obs['thumb'], wrist=obs['wrist'])
        return result

    def record(self, events):
        self.events = copy.deepcopy(events)
        (self.out / 'autonomous_events.json').write_text(json.dumps(events, indent=2))


def run_scripted(env, mode, clock):
    for act in env.controls[mode]:
        before = clock()
        result = env.execute(act)
        env.record(env.events + [{'index': len(env.events), 'start_s': before, 'end_s': clock(), 'action': act,
                                  'result': result, 'request_id': 'scripted_control_not_Astra'}])


def task_request(args, contract, skills, spec=None, profile=None):
    """profile: a public persona_bridge V2D handoff (v2d_profile_handoff.load_public_handoff), or None for the earlier protocol."""
    gloss = contract['source_condition']['semantic_action']
    language = SIGN_LANGUAGES[contract['source_condition']['dataset']]
    instruction = (f"Sign '{gloss}' in {language} with both hands: every action moves the right hand, and the left hand "
                   'copies it as its mirror image across the body midline.' if contract.get('hands') == 'mirrored' else
                   f"Sign '{gloss}' in {language} with both hands: the hands skill chooses which hand the following "
                   'actions move (right, left, both_mirrored or both_opposite); an episode starts with the right hand, and the left '
                   'hand rests until it is moved.' if contract.get('hands') == 'two' else
                   f"Sign '{gloss}' in {language} with the right hand.")
    definition = contract['semantic_definition']
    if args.instruction_mode == 'described':
        instruction += ' ' + definition['text']
    contact = contract.get('family') in CONTACT_FAMILIES
    extra = ({'contact_sites_body_frame': {k: {'point_m': v['point_body_m'], 'outward_normal': v['normal_body']}
                                          for k, v in spec['contact_sites'].items()},
              'contact_points': list(CONTACT_POINTS),
              'criteria_observation_fields': {'thumb_contact_sequence': SEQUENCE_CRITERIA_FIELDS, 'index_stroke': STROKE_CRITERIA_FIELDS,
                                              'contact_motion': MOTION_CRITERIA_FIELDS, 'site_contact': SITE_CRITERIA_FIELDS,
                                              'neutral_swing': SWING_CRITERIA_FIELDS, 'neutral_twist': TWIST_CRITERIA_FIELDS,
                                              'two_hand_opening': OPENING_CRITERIA_FIELDS, 'two_hand_shake': SHAKE_CRITERIA_FIELDS,
                                              'location_circle': CIRCLE_CRITERIA_FIELDS, 'location_hold': HOLD_CRITERIA_FIELDS,
                                              'site_turn_away': TURN_AWAY_CRITERIA_FIELDS,
                                              'handshape_face_stroke': HANDSHAPE_FACE_STROKE_CRITERIA_FIELDS,
                                              'site_squeeze': SQUEEZE_CRITERIA_FIELDS,
                                              'neutral_shake': LATERAL_SHAKE_CRITERIA_FIELDS, 'site_offer': PALM_OFFER_CRITERIA_FIELDS,
                                              'neutral_stroke_down': STROKE_DOWN_CRITERIA_FIELDS,
                                              'two_hand_lower': LOWER_CRITERIA_FIELDS, 'site_carry': SITE_CARRY_CRITERIA_FIELDS,
                                              'point_stroke_down': POINT_STROKE_CRITERIA_FIELDS,
                                              'face_stroke': FACE_STROKE_CRITERIA_FIELDS, 'two_hand_rest': REST_CRITERIA_FIELDS,
                                              'two_hand_circle': TWO_CIRCLE_CRITERIA_FIELDS, 'two_hand_orbit_land': ORBIT_CRITERIA_FIELDS,
                                              'two_hand_depart': (I_DEPART_CRITERIA_FIELDS if contract.get('criteria', {}).get('handshape') == 'I'
                                                                  else DEPART_CRITERIA_FIELDS),
                                              'two_hand_forearm_pass': FOREARM_CRITERIA_FIELDS,
                                              'two_hand_palm_stroke': PALM_STROKE_CRITERIA_FIELDS,
                                              'two_hand_site_palm_stroke': SITE_PALM_STROKE_CRITERIA_FIELDS,
                                              'two_hand_arc_meet': ARC_MEET_CRITERIA_FIELDS,
                                              'two_hand_alternate': ALTERNATE_CRITERIA_FIELDS,
                                              'two_hand_forearm_rest': FOREARM_REST_CRITERIA_FIELDS,
                                              'two_hand_wrist_cross': WRIST_CROSS_CRITERIA_FIELDS,
                                              'two_hand_high_rest': HIGH_REST_CRITERIA_FIELDS,
                                              'two_hand_book': BOOK_CRITERIA_FIELDS}
              .get(contract.get('family'), CONTACT_CRITERIA_FIELDS)} if contact else {})
    request = {**extra, 'key': f'v2d_clip{args.number}_sign_{gloss}_humanoid', 'clip_id': args.number, 'instruction': instruction,
            'instruction_mode': args.instruction_mode,
            'instruction_protocol': 'description-assisted' if args.instruction_mode == 'described' else 'gloss-only instruction field',
            'description_sources': definition['sources'] if args.instruction_mode == 'described' else None,
            'source_condition': contract['source_condition'], 'persona': contract['persona'], 'source_persona_evaluation': 'N/A',
            'user_history': contract['user_history'], 'history_usage': contract['history_usage'],
            'allowed_skills': list(skills), 'skill_interface': skills,
            'locations_body_frame_m': dict({**MIRROR_LOCATIONS, **{'I': I_LOCATIONS, 'F': F_LOCATIONS}.get(contract.get('criteria', {}).get('handshape'), {}),
                                            **FACE_LOCATIONS.get(contract.get('family'), {})}
                                           if contract.get('hands') in ('mirrored', 'two')
                                           else {**CONTACT_LOCATIONS, **FACE_LOCATIONS[contract['family']]} if contract.get('family') in FACE_FAMILIES
                                           else CONTACT_LOCATIONS if contact else LOCATIONS),
            'palm_orientations_body_frame': dict({**CONTACT_ORIENTATIONS, **FACE_ORIENTATIONS[contract['family']]}
                                                 if contract.get('family') in FACE_FAMILIES
                                                 else CONTACT_ORIENTATIONS if contact else ORIENTATIONS),
            'body_frame': 'Origin midway between the shoulder joints; x forward, y to the robot left, z up; metres.',
            'criteria': contract['criteria'], 'criteria_scope': contract['scope'],
            'execution_contract': contract['execution_contract'],
            'budget': {'max_actions': 30, 'max_decisions': 6, 'max_sim_seconds': 50}}
    if profile is not None:
        # As the contact route's attach_public_handoff: the bridge's admissible support replaces the contract's
        # support inventory; the public source context is added unchanged; private criteria never reach the request.
        for key in ('user_history', 'history_usage'):
            request.pop(key)
        request.update(profile_memory_context=profile, source_conditioning_instruction=profile['personalized_instruction'],
                       source_persona_evaluation='NOT_EVALUATED')
    if contract.get('source_persona_candidate') is not None:
        from sign_history_amplitude import observed_style
        request['observed_source_style'] = observed_style(contract)
        request['original_source_persona_evaluation'] = contract['source_persona_evaluation']
    return request


# Every scripted control of every family, and astra: the --mode choices of this driver. The job runner
# (components_sign_humanoid_run.MODES) offers the same set (tests/test_sign_humanoid.py): BOOK's first physical controls
# failed in argparse because its new control names were added to the runner only.
MODES = tuple(sorted({*CONTROLS, *CONTACT_CONTROL_NAMES, *SEQUENCE_CONTROL_NAMES, *STROKE_CONTROL_NAMES, *MOTION_CONTROL_NAMES,
                      *SITE_CONTROL_NAMES, *SWING_CONTROL_NAMES, *TWIST_CONTROL_NAMES, *OPENING_CONTROL_NAMES,
                      *SHAKE_CONTROL_NAMES, *CIRCLE_CONTROL_NAMES, *LOCATION_HOLD_CONTROL_NAMES,
                      *FACE_STROKE_CONTROL_NAMES, *REST_CONTROL_NAMES, *TWO_CIRCLE_CONTROL_NAMES, *ORBIT_CONTROL_NAMES,
                      *DEPART_CONTROL_NAMES, *FOREARM_CONTROL_NAMES, *ALTERNATE_CONTROL_NAMES,
                      *FOREARM_REST_CONTROL_NAMES, *HIGH_REST_CONTROL_NAMES, *PALM_STROKE_CONTROL_NAMES,
                      *ARC_MEET_CONTROL_NAMES, *TURN_AWAY_CONTROL_NAMES, *HANDSHAPE_FACE_STROKE_CONTROL_NAMES,
                      *SQUEEZE_CONTROL_NAMES, *LATERAL_SHAKE_CONTROL_NAMES, *PALM_OFFER_CONTROL_NAMES, *LOWER_CONTROL_NAMES,
                      *SITE_CARRY_CONTROL_NAMES, *POINT_STROKE_CONTROL_NAMES, *WRIST_CROSS_CONTROL_NAMES,
                      *SITE_PALM_STROKE_CONTROL_NAMES, *STROKE_DOWN_CONTROL_NAMES, *BOOK_CONTROL_NAMES, 'astra'}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--number', type=int, required=True, help='WLASL or AUTSL clip whose identity the contract must match')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--instruction-mode', choices=['gloss', 'described'], default='described')
    p.add_argument('--mode', choices=sorted({*CONTROLS, *CONTACT_CONTROL_NAMES, *SEQUENCE_CONTROL_NAMES, *STROKE_CONTROL_NAMES, *MOTION_CONTROL_NAMES, *SITE_CONTROL_NAMES, *SWING_CONTROL_NAMES, *TWIST_CONTROL_NAMES, *OPENING_CONTROL_NAMES,
                                    *SHAKE_CONTROL_NAMES, *CIRCLE_CONTROL_NAMES, *LOCATION_HOLD_CONTROL_NAMES,
                                    *FACE_STROKE_CONTROL_NAMES, *REST_CONTROL_NAMES, *TWO_CIRCLE_CONTROL_NAMES, *ORBIT_CONTROL_NAMES,
                                    *DEPART_CONTROL_NAMES, *FOREARM_CONTROL_NAMES, *ALTERNATE_CONTROL_NAMES,
                                    *FOREARM_REST_CONTROL_NAMES, *HIGH_REST_CONTROL_NAMES, *PALM_STROKE_CONTROL_NAMES,
                                    *ARC_MEET_CONTROL_NAMES, *TURN_AWAY_CONTROL_NAMES, *HANDSHAPE_FACE_STROKE_CONTROL_NAMES,
                                    *SQUEEZE_CONTROL_NAMES, *LATERAL_SHAKE_CONTROL_NAMES, *PALM_OFFER_CONTROL_NAMES, *LOWER_CONTROL_NAMES,
                                    *SITE_CARRY_CONTROL_NAMES, *POINT_STROKE_CONTROL_NAMES, *WRIST_CROSS_CONTROL_NAMES,
                                    *HISTORY_AMPLITUDE_CONTROL_NAMES, 'astra'}), required=True,
                   help='A control of the contract family, or astra')
    p.add_argument('--planner-spool', type=Path)
    p.add_argument('--profile-handoff', type=Path, help='Frozen public persona_bridge V2D handoff for this clip, added to every model request')
    p.add_argument('--hand-asset', type=Path)
    p.add_argument('--g1-asset', type=Path)
    a = p.parse_args()
    c = json.loads(a.contract.read_text())
    a.out.mkdir(parents=True, exist_ok=False)
    source = next(x for x in json.loads((ROOT / 'motion_player/index.json').read_text())['samples'] if x['number'] == a.number)
    if source['dataset'] not in SIGN_LANGUAGES:
        raise ValueError(f"Clip {a.number} is a {source['dataset']} sample; this driver runs {sorted(SIGN_LANGUAGES)} signs")
    manifest_path = ROOT / f"manifests/{source['dataset']}.json"
    released = next(x for x in json.loads(manifest_path.read_text())['samples'] if str(x['sample_id']) == str(source['sample_id']))
    record = released['provenance'].get('source_record')
    identity = {'dataset': source['dataset'], 'sample_id': str(source['sample_id']), 'user_id': str(source['user_id']),
                'semantic_action': source['action'], 'variation_id': record.get('variation_id') if isinstance(record, dict) else None}
    if c['source_condition'] != identity or released['user_id'] != identity['user_id'] or released['action'] != identity['semantic_action']:
        raise ValueError('Source identity mismatch against index/released manifest')
    if c['persona'] != {'id': None, 'explicit_persona': {}, 'status': 'NOT_VALIDATED'}:
        raise ValueError('No source-persona checker is validated for this contract')
    report = {'clip_id': a.number, 'source_sample': source, 'source_condition': c['source_condition'],
              'source_persona_evaluation': 'N/A', 'persona': {'outcome': 'N/A', 'reason': c['source_persona_status']},
              'parameters': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
              'contract_sha256': hashlib.sha256(a.contract.read_bytes()).hexdigest(),
              'source_manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              'scope': c['scope'], 'task_outcome': 'NOT_EVALUABLE', 'control': 'Joint-position drive targets only',
              'instruction_protocol': 'description-assisted' if a.instruction_mode == 'described' else 'gloss-only instruction field',
              'full_asl_semantic_validation': 'N/A'}
    profile = None
    if a.profile_handoff:
        from v2d_profile_handoff import load_public_handoff
        profile, raw = load_public_handoff(a.profile_handoff, a.number, ROOT)
        report.update(source_persona_evaluation='NOT_EVALUATED',
                      persona={'outcome': 'NOT_EVALUATED', 'reason': c['source_persona_status']})
        report['profile_handoff'] = {'schema_version': profile['schema_version'], 'sha256': hashlib.sha256(raw).hexdigest(),
                                     'binding': profile['binding'], 'support_count': len(profile['support']),
                                     'scope': 'Public source context in every model request; private criteria are not loaded'}
    from isaacsim import SimulationApp
    gpu = int(os.getenv('ISAAC_GPU_INDEX', '0'))
    app = SimulationApp({'headless': True, 'multi_gpu': False, 'active_gpu': gpu, 'physics_gpu': gpu, 'limit_cpu_threads': 8,
                         'create_new_stage': False, 'extra_args': ['--/renderer/multiGpu/enabled=false']})
    trace, measured, planner = [], [], None
    try:
        import omni.physx
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import Usd
        spec = build_scene(a.out / 'initial.usda', a.hand_asset, a.g1_asset, two_hands=c.get('hands') in ('mirrored', 'two'),
                           face_visor=c.get('scene', {}).get('face_visor'), extra_sites=c.get('scene', {}).get('extra_sites'))
        (a.out / 'scene.json').write_text(json.dumps(spec, indent=2))
        model = HandModel(joint_graph(Usd.Stage.Open(str(a.out / 'initial.usda')), spec['links']['pelvis']), spec['links'])
        SimulationManager.enable_usd_notice_handler(True)
        omni.usd.get_context().open_stage(str(a.out / 'initial.usda'))
        for _ in range(8):
            app.update()
        hz = spec['physics_hz']
        world = World(physics_dt=1 / hz, rendering_dt=1 / hz, physics_prim_path='/World/Physics', device='cpu')
        robot = world.scene.add(Articulation('/World/Robot', name='robot'))
        paths = sorted(spec['links'].values())
        bodies = world.scene.add(RigidPrim(paths, name='measured_sign_links', reset_xform_properties=False))
        world.reset()
        names = list(robot.dof_names)
        driven = spec['arm_joints'] + spec['hand_joints'] + spec.get('left_arm_joints', []) + spec.get('left_hand_joints', [])
        if len(names) != (73 if spec.get('two_hands') else 51) or not set(driven) <= set(names):
            raise ValueError(f'Unexpected DOFs {names}')
        q = np.zeros((1, len(names)), np.float32)
        robot.set_joint_positions(q)
        robot.set_joint_velocities(q)
        robot.set_joint_position_targets(q)
        limits = [model.model['limits'][n] for n in names]
        report.update(joint_names=names, joint_limits_rad=limits)
        state = {'clock': 0., 'tick': 0, 'phase': 'initial_settle'}
        sim = omni.physx.get_physx_simulation_interface()
        by_path = {path: name for name, path in spec['links'].items()}

        def sample():
            pos, quat = bodies.get_world_poses()
            poses = {path: {'position': p.tolist(), 'quaternion_wxyz': r.tolist()} for path, p, r in zip(paths, pos, quat)}
            frame = {'t': state['clock'], 'phase': state['phase'], 'joint_positions_rad': robot.get_joint_positions()[0].tolist(), 'bodies': poses}
            if not trace or state['clock'] > trace[-1]['t'] + 1e-9:
                trace.append(frame)
                if state['phase'] != 'initial_settle':
                    measured.append(measurements(frame, spec))
            return frame

        def advance(command, label):
            state['phase'] = label
            robot.set_joint_position_targets(np.array([command], np.float32))
            sim.simulate(1 / hz, state['clock'])
            sim.fetch_results()
            state['clock'] += 1 / hz
            state['tick'] += 1
            if state['tick'] % 8 == 0:
                sample()

        for _ in range(hz):
            advance(q[0], 'initial_settle')
        sample()
        env = SignHumanoidEnvironment(names, lambda: robot.get_joint_positions()[0], advance, sample, spec, model, c, a.out, hz)
        report['link_paths_measured'] = len(by_path)
        contact = env.contact_family
        skills = (MIRROR_SKILLS if env.mirror else
                  (FOREARM_REST_SKILLS if set(FOREARM_SITES) & set(env.left_sites) else
                   WRIST_CROSS_SKILLS if set(WRIST_SITES) & set(env.left_sites) else
                   BOOK_SKILLS if c.get('family') in BOOK_FAMILIES else
                   SITE_PALM_STROKE_SKILLS if c.get('family') in SITE_PALM_STROKE_FAMILIES else PALM_STROKE_SKILLS if env.slide_hand_allowed else
                   G_HANDSHAPE_SKILLS if 'G' in env.handshapes else I_HANDSHAPE_SKILLS if 'I' in env.handshapes
                   else F_HANDSHAPE_SKILLS if 'F' in env.handshapes
                   else TWO_HAND_CONTACT_SKILLS) if env.hand_contact_allowed
                  else TWO_HAND_SKILLS if env.two else CONTACT_SKILLS if contact else SKILLS)
        if a.mode == 'astra':
            if not a.planner_spool:
                raise ValueError('Astra requires spool')
            from v2d_autonomous_policy import AutonomousPlanner, run_loop, schema
            objects = (list(FINGERS) + env.offered(env.locations) + list(WRIST_AXES) + list(MOVES) + (list(spec['contact_sites']) if contact else [])
                       + (list(env.handshapes) if env.mirror or env.two else []) + (list(HAND_SELECTIONS) if env.two else [])
                       + (list(env.left_sites) if env.hand_contact_allowed else []) + (['open', 'close'] if env.book_family else []))
            targets = list(dict.fromkeys(env.offered(env.orientations) + list(THUMB) + list(WRIST) + list(STEPS)
                                         + (list(CONTACT_POINTS) + list(SPREAD) + ['half'] if contact else [])
                                         + (list(env.right_touch_regions) if env.hand_contact_allowed else [])
                                         + (['full'] if env.book_family else [])))  # palm is in both lists
            request = task_request(a, c, skills, spec, profile)
            if contact:
                request['reachability'] = env.reachability()
            planner = AutonomousPlanner(a.planner_spool, request, schema(list(skills), objects, targets), max_decisions=6)
            result = run_loop(env, planner, max_actions=30, max_sim_seconds=50)
            report['autonomous_status'] = result['status']
            report['astra_decisions'] = planner.decisions
        else:
            if a.mode not in env.controls:
                raise ValueError(f'{a.mode} is not a control of this contract family')
            run_scripted(env, a.mode, lambda: state['clock'])
            report['autonomous_status'] = 'SCRIPTED_CONTROL_NOT_ASTRA'
        scorer = {'thumb_contact': score_contact, 'thumb_contact_sequence': score_contact_sequence,
                  'index_stroke': score_index_stroke, 'contact_motion': score_contact_motion,
                  'site_contact': score_contact, 'neutral_swing': score_swing,
                  'neutral_twist': score_neutral_twist, 'two_hand_opening': score_two_hand_opening,
                  'two_hand_shake': score_two_hand_shake, 'location_circle': score_circle,
                  'location_hold': score_location_hold, 'face_stroke': score_face_stroke,
                  'site_turn_away': score_site_turn_away, 'handshape_face_stroke': score_handshape_face_stroke,
                  'site_squeeze': score_site_squeeze, 'neutral_shake': score_lateral_shake, 'site_offer': score_palm_offer,
                  'neutral_stroke_down': score_neutral_stroke_down,
                  'two_hand_lower': score_two_hand_lower, 'site_carry': score_site_carry, 'point_stroke_down': score_point_stroke_down,
                  'two_hand_rest': score_two_hand_rest, 'two_hand_circle': score_two_hand_circle,
                  'two_hand_orbit_land': score_two_hand_orbit_land, 'two_hand_depart': score_two_hand_depart,
                  'two_hand_forearm_pass': score_two_hand_forearm_pass,
                  'two_hand_alternate': score_two_hand_alternate,
                  'two_hand_forearm_rest': score_two_hand_forearm_rest, 'two_hand_wrist_cross': score_two_hand_wrist_cross,
                  'two_hand_high_rest': score_two_hand_high_rest,
                  'two_hand_palm_stroke': score_two_hand_palm_stroke,
                  'two_hand_site_palm_stroke': score_two_hand_site_palm_stroke,
                  'two_hand_arc_meet': score_two_hand_arc_meet, 'two_hand_book': score_two_hand_book}.get(c.get('family'), score)
        checked = scorer(measured, c['criteria'], limits)
        report.update(task_outcome=checked['outcome'], scoring=checked,
                      physics_validation='PASS_SCOPED' if checked.get('physical_checks_pass') else 'FAIL')
    except Exception as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc(), physics_validation='FAIL')
        if planner:
            report['astra_decisions'] = planner.decisions
        if 'decision budget exhausted' in str(exc):
            # A policy that never finishes within its budget failed the task; it is not an invalid trial.
            report.update(task_outcome='FAIL', termination='MODEL_PROTOCOL_FAILURE: decision budget exhausted before done')
        print(report['traceback'], flush=True)
    finally:
        (a.out / 'trace.json').write_text(json.dumps(trace))
        (a.out / 'measurements.json').write_text(json.dumps(measured))
        (a.out / 'verification.json').write_text(json.dumps(report, indent=2))
        if planner:
            planner.close(report.get('autonomous_status', 'failed'))
        print('SIGN_RESULT', json.dumps({k: report.get(k) for k in ['task_outcome', 'physics_validation', 'autonomous_status', 'error']}), flush=True)
        app.close()
    return 0 if report.get('physics_validation') == 'PASS_SCOPED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
