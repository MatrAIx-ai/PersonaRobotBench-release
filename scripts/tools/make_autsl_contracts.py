"""Write the Turkish Sign Language (AUTSL) contracts of B04: ACIKMAK (hungry), AFIYET OLSUN (enjoy your meal), AGIR (heavy),
ABI (brother), AGLAMAK (cry), AILE (family).

One contract per query clip, all clips of a sign with the same criteria and the same independent calibration example (a clip
of another signer that is none of the queries). The form comes from the Turkish Sign Language dictionary of the Ministry of
National Education (MEB, Ankara, 2015) and a reading of the calibration example's source frames; AUTSL releases a class id
and no variation index, so source_condition carries variation_id None, as the unified registry builds it.
Run from the worktree root: python -I scripts/tools/make_autsl_contracts.py hungry|enjoy_your_meal|heavy|brother|cry|family   (refuses to overwrite)
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / 'scripts'))
from components_sign_humanoid_scene import FACE_VISOR, OPTIONAL_SITES  # noqa: E402
READINGS = ROOT / 'reports/autsl_sign/source_readings'
DICTIONARY = ROOT / 'outputs/wlasl_team/sources/tid_meb/tid_meb_dictionary.pdf'
DICTIONARY_URL = 'https://orgm.meb.gov.tr/icdep/content/upload/catalogs/turk-isaret-dili-sozlugu-20211219170540.pdf'
DICTIONARY_SHA = '2e5de259b51d2ca389b6a5e1813b38fc612415afc4db036a3de6fed606893153'
ROBOT = {'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
         'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1}
ENGINEERING = 'Penetration, final hold, anchor, joint-limit and sampling tolerances are robot-engineering values, as in the WLASL contracts.'
CHOOSE = 'Choose actions yourself; there is no trajectory playback. The independent checker reads measured rigid-body poses only. '
NOT_EVALUATED = ' The pelvis is welded. Nonmanual markers and source persona are not evaluated.'
SHARED = {
    'persona': {'id': None, 'explicit_persona': {}, 'status': 'NOT_VALIDATED'},
    'source_persona_status': ('No independently validated source-style constraints: AUTSL releases signer IDs only, and no support-motion '
                              'extractor or same-signer calibration separates a signer\'s style from capture and reconstruction conditions.'),
    'history_usage': ('Provenance-only independent cross-sign support inventory, not chronological history or validated style features; no '
                      'media or trajectories passed to this task-only smoke.'),
    'excluded_policy_inputs': ['Query video', 'Query target trajectory', 'Calibration trajectory', 'Unreleased demographics',
                               'Recording conditions as persona', 'Inferred/completed fingers as ground truth',
                               'Calibration source video or frames'],
    'source_persona_evaluation': 'N/A',
}

SIGNS = {
    'hungry': {
        'queries': (205, 206, 245, 265, 266, 285, 286), 'calibration': 225, 'also_viewed': (246,), 'entry': 'acikmak',
        'family': 'neutral_shake', 'hands': None,
        'scope': ('Scoped ACIKMAK (hungry, Turkish Sign Language) components on the welded G1 torso and right arm with the mounted Sharpa '
                  'hand: an open flat hand held palm up in front of the abdomen and moved from side to side with at least one reversal, '
                  'with a stable end. Not complete TID recognition, nonmanual production or source-motion fidelity.'),
        'text': ('ACIKMAK (hungry) is one-handed, made with the dominant right hand. Handshape: an open flat hand, the four fingers '
                 'straight. The hand is held in front of the stomach with the palm up and is moved horizontally from side to side, toward '
                 'the midline and back out, at one height, without touching the body. In the independent same-sign example the flat hand, '
                 'palm up with the fingers pointing across the body, moves in front of the stomach toward the midline, out, in and out '
                 'again, about a hand width each time.'),
        'dictionary_use': ('One hand, open and flat, at abdomen level with the palm up, moved horizontally right and left. The entry names '
                           'neither the direction of the fingers nor the number of strokes.'),
        'interpretation': ('The form from the dictionary entry and the source frames of the calibration example; the sideways travel, its '
                           'reversals and the height from the example\'s packaged retarget; palm direction and handshape from the frames '
                           '(the retarget does not reproduce the turn of the forearm); the box follows the G1 trunk.'),
        'criteria': {'handshape': 'flat', 'finger_extension_max_rad': .35, 'palm_up_min': .7,
                     'location_box_body_m': {'x': [.12, .40], 'y': [-.30, .12], 'z': [-.36, -.14]}, 'no_contact_clearance_min_m': .01,
                     'shake_amplitude_min_m': .05, 'shake_reversals_min': 1, 'shake_reversal_min_m': .02, 'shake_run_min_s': .5,
                     'shake_lateral_dominance_min': 2., **ROBOT},
        'control_placement': {'location': 'abdomen_height_right', 'orientation': 'fingers_across_palm_up',
                              'wrong_orientation': 'fingers_across_palm_down', 'wrong_location': 'neutral_space_shoulder_height',
                              'wrong_location_orientation': 'palm_up', 'depth_location': 'neutral_space_waist_height',
                              'depth_orientation': 'palm_up'},
        'controls': ('positive', 'positive_fingers_forward', 'no_action', 'static_palm_up', 'one_way', 'small_shake', 'palm_down',
                     'wrong_handshape_s', 'wrong_location', 'forward_back_shake'),
        'threshold_provenance': {
            'handshape': ('Dictionary: an open flat hand. Scored as flat: each of the four fingers bent at most 0.35 rad at the knuckle and '
                          'the middle joint, the bound of the WLASL flat hands. The example holds the fingers together and the thumb out; '
                          'the entry names neither, so neither is scored.'),
            'palm': 'Dictionary: palm up; the example shows the palm from above. Palm normal z at least 0.7 (up within 45 degrees).',
            'location': ('Dictionary: abdomen level; the example holds the hand in front of the stomach, and its retarget puts the palm '
                         'centre 0.18 m below the shoulder line and 0.24 to 0.26 m forward. On the G1 the box runs from 0.14 to 0.36 m below '
                         'the shoulder line (the chest site lies 0.10 m below it, the waist 0.30 m), 0.12 to 0.40 m forward and from 0.30 m '
                         'on the dominant side to 0.12 m across the midline, with 1 cm body clearance.'),
            'movement': ('Dictionary: moved horizontally right and left. The example makes four strokes (in, out, in, out) with three '
                         'reversals, about 7 to 10 cm each in its retarget. One reversal suffices (right and left once). At least 0.05 m of '
                         'sideways travel, about half that of the example and more than the robot\'s small 4 cm step; a reversal counts '
                         'after 2 cm of return; only moments whose sideways motion is at least twice the rest of the motion count '
                         '(dominance 2, as for WHAT), so carrying the hand into place is not a stroke. The handshape, palm up and box '
                         'must hold for at least 0.5 s.'),
            'engineering': ENGINEERING},
        'execution_contract': (CHOOSE + 'It requires an open flat hand held palm up inside the box in front of the abdomen, clear of the '
                               'body, to move sideways over at least shake_amplitude_min_m with at least shake_reversals_min reversals, and '
                               'the episode to end with the hand still palm up there, stable.' + NOT_EVALUATED),
    },
    'enjoy_your_meal': {
        'queries': (207, 267, 287, 288), 'calibration': 227, 'also_viewed': (208, 247, 268), 'entry': 'afiyet_olsun',
        'family': 'site_offer', 'hands': None,
        'scope': ('Scoped AFIYET OLSUN (enjoy your meal, Turkish Sign Language) components on the welded G1 torso and right arm with the '
                  'mounted Sharpa hand: an open flat hand laid with its palm on the chest site, then carried forward with the palm turned '
                  'up and held there, with a stable end. Contact is geometric (the palm point against the trunk collider). Not complete '
                  'TID recognition, the circle over the stomach of the dictionary entry, nonmanual production or source-motion fidelity.'),
        'text': ('AFIYET OLSUN (enjoy your meal) is one-handed, made with the dominant right hand. Handshape: an open flat hand, the four '
                 'fingers straight, the thumb out to the side. The palm is laid on the chest; then the hand leaves the chest and is '
                 'carried forward with the palm turned up, where it stays, as if offering. The dictionary entry has the open hand draw a '
                 'circle over the stomach before it moves forward palm up; the independent examples lay the palm on the upper chest '
                 'instead, and the chest is what is scored. In the independent same-sign example the palm lies on the upper chest for '
                 'about half a second, then the hand turns palm up and is held in front of the chest.'),
        'dictionary_use': ('One open hand at the front of the trunk, then moved forward with the palm up. The entry places a circle over '
                           'the stomach first; the four AUTSL examples viewed lay the palm on the upper chest and draw no circle.'),
        'interpretation': ('The form from the dictionary entry and the source frames of the calibration example; the place, the contact, '
                           'the palm directions and the timing from the frames; the forward travel from the example\'s packaged retarget '
                           '(which does not reproduce the contact or the turn of the forearm); the contact band follows the G1 chest site.'),
        'criteria': {'handshape': 'flat', 'finger_extension_max_rad': .35, 'contact_site': 'chest', 'contact_point': 'palm',
                     'contact_normal_band_m': [-.006, .012], 'contact_lateral_max_m': .025, 'palm_axis': [-1., 0., 0.], 'palm_axis_min': .7,
                     'contact_min_s': .1, 'palm_up_min': .7, 'offer_forward_min_m': .10, 'offer_lateral_max_m': .12, 'offer_max_s': 4.,
                     **ROBOT},
        'control_placement': {'site': 'chest', 'point': 'palm', 'wrong_point': 'index_tip', 'wrong_point_location': 'neutral_space_chest_height',
                              'wrong_point_orientation': 'index_across_palm_down', 'location': 'touch_chest', 'orientation': 'palm_toward_body',
                              'offer_location': 'neutral_space_chest_height', 'offer_orientation': 'palm_up',
                              'wrong_offer_orientation': 'palm_contralateral', 'wrong_location': 'touch_forehead'},
        'controls': ('positive', 'no_action', 'static_on_site', 'offer_without_the_chest', 'near_without_touching', 'fingertip_on_site',
                     'forward_palm_not_up', 'returns_to_the_chest', 'reversed_order', 'closes_before_offering', 'wrong_location'),
        'threshold_provenance': {
            'handshape': ('Dictionary: an open hand; the examples hold it flat with the thumb out. Scored as flat (each of the four '
                          'fingers bent at most 0.35 rad at the knuckle and the middle joint); fingers together or apart and the thumb '
                          'are not scored. On the robot the thumb must be out: beside the index it stands 15 mm in front of the palm.'),
            'place': ('Dictionary: over the stomach. The four independent examples viewed (208, 227, 247, 268; signers 0, 2, 3 and 4) lay '
                      'the palm on the upper chest. Scored at the chest site of the G1 (0.10 m below the shoulder line on the midline, a '
                      'visible surface 2 mm behind the trunk collider): the palm point within the contact band of the one-site contact '
                      'signs (6 mm inside to 12 mm outside the collider surface, at most 2.5 cm to the side), the palm toward the body '
                      'within 45 degrees, for at least 0.1 s (the example rests about 0.5 s).'),
            'circle': 'The circle over the stomach of the dictionary entry is not scored: none of the four examples draws one.',
            'offer': ('Dictionary: then moved forward with the palm up; the example turns the palm up as it leaves the chest and holds '
                      'the hand in front. Palm normal z at least 0.7; the palm point at least 0.10 m out from the chest site along its '
                      'outward normal (the example\'s retarget carries the palm centre 0.09 to 0.12 m forward of where it lay) and at most '
                      '0.12 m to its side, above or below it (forward, not up to the shoulder or down to the waist; the example: 4 to 6 cm); '
                      'reached within 4 s of the contact '
                      '(the example takes 0.3 s, the bounded robot skills take seconds), the handshape held until then. The episode must '
                      'end offered: the example holds the hand there before it drops to rest.'),
            'engineering': ENGINEERING},
        'execution_contract': (CHOOSE + 'It requires an open flat hand whose palm point lies on the chest site with the palm toward the '
                               'body, then, within offer_max_s, the palm up with the palm point at least offer_forward_min_m out from the '
                               'chest site and at most offer_lateral_max_m to its side, the handshape held until then, and the episode to '
                               'end offered like that, stable. The hand must not sink into the body.' + NOT_EVALUATED),
    },
    'heavy': {
        'queries': (213, 254, 273, 274), 'calibration': 233, 'also_viewed': (253, 293), 'entry': 'agir',
        'family': 'two_hand_lower', 'hands': 'mirrored',
        'scope': ('Scoped AGIR (heavy, Turkish Sign Language) components on the welded G1 torso and both arms with the mounted Sharpa '
                  'hands, the left hand the mirror image of the right: both open hands, palms up or toward the body, held at shoulder '
                  'height, then lowered together and held palms up at abdomen height, with a stable end. Not complete TID recognition, '
                  'the effort of carrying a weight, nonmanual production or source-motion fidelity.'),
        'text': ('AGIR (heavy) is two-handed and symmetric. Handshape: both hands open, the fingers apart, straight or loosely curved as '
                 'if under a load. Both hands start in front of the shoulders with the palms up or toward the body and are lowered '
                 'together to stomach height, where they end with the palms up, as if lowering a heavy object. In the independent '
                 'same-sign example both hands rise in front of the shoulders with the palms toward the signer, come down together to '
                 'the stomach while the palms turn up, and are held there palms up.'),
        'dictionary_use': ('Both hands at shoulder level with the fingers open and the palms up, lowered to abdomen level. The three AUTSL '
                           'examples viewed hold the palms toward themselves at shoulder level and turn them up while lowering.'),
        'interpretation': ('The form from the dictionary entry and the source frames of the calibration example; the heights, the drop '
                           'and how far the two hands stay level from the example\'s packaged retarget; palm directions and handshape from '
                           'the frames (the retarget does not reproduce the turn of the forearms); the box follows the G1 trunk.'),
        'criteria': {'handshape': 'unclosed', 'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05,
                     'palm_carry_axis': [-.70711, 0., .70711], 'palm_carry_min': .35, 'palm_up_min': .7,
                     'location_box_body_m': {'x': [.12, .45], 'y': [-.40, -.03], 'z': [-.36, .10]}, 'no_contact_clearance_min_m': .01,
                     'start_z_min_m': -.06, 'start_min_s': .1, 'end_z_max_m': -.12, 'lower_drop_min_m': .12, 'lower_max_s': 5.,
                     'together_max_m': .05, 'lower_vertical_dominance_min': 1.5, 'hands_gap_min_m': .02, **ROBOT},
        'control_placement': {'location': 'shoulder_height_forward_wide', 'orientation': 'palm_up',
                              'start_orientation': 'fingers_up_palm_back_left', 'low_location': 'abdomen_height_forward_wide',
                              'wrong_orientation': 'palm_down'},
        'controls': ('positive', 'positive_palms_toward_body_first', 'no_action', 'static_high', 'starts_low', 'raised_instead',
                     'small_drop', 'lowered_and_raised_again', 'palms_down', 'wrong_handshape_s', 'sideways_instead', 'right_hand_only'),
        'threshold_provenance': {
            'handshape': ('Dictionary: fingers open. The examples spread the fingers and curve them loosely at the stomach. Scored as '
                          'unclosed: no finger bent 1.05 rad or more at the knuckle or the middle joint (the bounds a fist reaches); the '
                          'spread of the fingers and the thumbs are not scored.'),
            'palms': ('Dictionary: palms up at shoulder level. The three independent examples viewed (233, 253, 293; signers 2, 3 and 5) '
                      'hold the palms toward themselves there and turn them up while lowering. Carrying is scored against the axis '
                      'halfway between up and toward the body: the palm normal dotted with it at least 0.35 (up, toward the body or in '
                      'between, with 25 degrees to spare; not down, forward or sideways). At the end the palm normals must have z at '
                      'least 0.7 (up within 45 degrees), as the dictionary and the examples agree.'),
            'start': ('Dictionary: shoulder level. Palm centres at most 6 cm below the shoulder line (the example\'s retarget holds them '
                      'at the shoulder line, up to 3 cm above it) for at least 0.1 s (the example stays 0.2 s).'),
            'lowering': ('Dictionary: lowered to abdomen level. Each palm centre at least 0.12 m below its highest point of the start (the '
                         'example\'s retarget lowers them 0.15 to 0.20 m; more than one 8 cm step of the robot) and at or below 0.12 m '
                         'under the shoulder line (the example ends 0.13 to 0.16 m under it; the G1 chest site lies 0.10 m under it); the '
                         'two heights at most 5 cm apart on the way (the example: 2 cm); the sideways and forward change at most two '
                         'thirds of the drop (dominance 1.5; the example: 0.2 to 0.4 of it); within 5 s (the example takes 0.3 s, the '
                         'bounded robot skills take seconds). The end is held, as in the example (0.4 s).'),
            'location': ('On the G1 a box 0.12 to 0.45 m forward, 0.03 to 0.40 m from the midline on the hand\'s own side and from 0.36 m '
                         'below to 0.10 m above the shoulder line, with the 1 cm body clearance. The left hand meets the same box as its '
                         'mirror image.'),
            'hands': ('Contact between the hands is not simulated, so their link origins must stay at least 2 cm apart; the controller '
                      'refuses motions that would bring them within 4 cm.'),
            'engineering': ENGINEERING},
        'execution_contract': (CHOOSE.replace('poses only. ', 'poses only, the left hand measured as its mirror image. ')
                               + 'Both hands sign: every action moves the right hand and the controller makes the left hand its mirror '
                               'image. It requires both open hands, palms up or toward the body, held at shoulder height inside the box, '
                               'then lowered together by at least lower_drop_min_m to end_z_max_m or lower with the palms up, the hands '
                               'level with each other on the way and clear of the body, and the episode to end there, palms up, stable.'
                               + NOT_EVALUATED),
    },
    'brother': {
        'queries': (229,), 'calibration': 209, 'also_viewed': (249, 269, 289), 'entry': 'abi',
        'family': 'site_carry', 'hands': None,
        'scope': ('Scoped ABI (older brother, Turkish Sign Language; AUTSL class agabey) components on the welded G1 torso and right arm '
                  'with the mounted Sharpa hand: the thumb tip of a fist laid on the chin site with the thumb up, then the hand carried at '
                  'least 10 cm away from it, not raised, the fist and the upright thumb kept, with a stable end. Contact is geometric (the '
                  'thumb tip against the head collider). Not complete TID recognition, nonmanual production or source-motion fidelity.'),
        'text': ('ABI (older brother) is one-handed, made with the dominant right hand. Handshape: a fist with the thumb extended. The '
                 'thumb tip is laid on the chin with the thumb pointing up; then the hand is carried away from the chin, not upward, the '
                 'fist and the upright thumb kept, and is held there. The dictionary entry moves the hand down and forward; the '
                 'independent examples carry it forward and to the dominant side, to about shoulder height. In the independent '
                 'same-sign example the thumb tip of the fist rests at the chin for about 0.4 s, then the fist moves out to the dominant '
                 'side and is held at shoulder height with the thumb up.'),
        'dictionary_use': ('A fist with the thumb open; the thumb is placed on the chin and moved down and forward. AUTSL names the class '
                           'agabey; the dictionary lists the sign under ABI, the everyday form of the same word. The four AUTSL examples '
                           'viewed carry the fist forward and to the dominant side and hold it at about shoulder height, thumb up.'),
        'interpretation': ('The form from the dictionary entry and the source frames of the calibration example; the contact, its duration '
                           'and the timing from the frames; the distance and height of the carry and the upright thumb from the example\'s '
                           'packaged retarget (which does not reproduce the contact); the contact band follows the G1 chin site.'),
        'criteria': {'handshape': '10', 'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05, 'thumb_cross_max_m': .008,
                     'thumb_extension_min_m': .07, 'contact_site': 'chin', 'contact_point': 'thumb_tip',
                     'contact_normal_band_m': [-.006, .012], 'contact_lateral_max_m': .025, 'thumb_up_min_m': .03, 'contact_min_s': .1,
                     'carry_min_m': .10, 'carry_rise_max_m': .05, 'carry_max_s': 4., **ROBOT},
        'control_placement': {'site': 'chin', 'point': 'thumb_tip', 'wrong_site': 'forehead', 'location': 'neutral_space_chin_height',
                              'orientation': 'palm_contralateral', 'away_location': 'neutral_space_shoulder_height',
                              'away_orientation': 'palm_contralateral', 'raised_location': 'neutral_space_forehead_height',
                              'wrong_away_orientation': 'index_across_palm_down'},
        'controls': ('positive', 'no_action', 'static_on_site', 'carry_without_the_site', 'small_carry', 'raised_instead', 'thumb_not_up',
                     'returns_to_the_site', 'reversed_order', 'wrong_handshape_5', 'wrong_location'),
        'threshold_provenance': {
            'handshape': ('Dictionary: the thumb open, the other fingers closed; the examples show a fist with the thumb straight. Scored as '
                          'the 10 hand of BEFORE with its bounds: the four fingers closed (knuckle and middle joint at least 1.05 rad), the '
                          'thumb beside the fist, not across the fingers (thumb.cross_m above 0.008 m), and extended (its tip at least '
                          '0.07 m from the index knuckle).'),
            'place': ('Dictionary: the thumb is placed on the chin; the examples lay the thumb tip at the chin from below and in front. '
                      'Scored at the chin site of the G1 (a visible surface 6 mm behind the head collider): the thumb tip within the contact '
                      'band of the one-site contact signs (6 mm inside to 12 mm outside the collider surface, at most 2.5 cm to the side) '
                      'for at least 0.1 s (the example rests about 0.4 s).'),
            'thumb': ('The examples keep the thumb pointing up at the chin and afterwards. The thumb tip at least 3 cm above the palm '
                      'centre, the bound of BEFORE (the example\'s retarget: 5 to 11 cm).'),
            'carry': ('Dictionary: moved down and forward. The examples carry the fist forward and to the dominant side and hold it at '
                      'about shoulder height, about as high as it was at the chin. Scored: the thumb tip at least 0.10 m from the chin '
                      'site (the example\'s retarget carries it 0.13 to 0.16 m), the palm centre at most 5 cm above its height at the end of '
                      'the contact (carried away, not raised; the example ends between 1 cm lower and 2 cm higher), reached within 4 s of '
                      'the contact (the example takes 0.3 s, the bounded robot skills take seconds), the fist and the upright thumb '
                      'kept. The direction is not scored beyond that: the entry and the examples differ in it. The episode must end '
                      'carried: the examples hold the fist there.'),
            'engineering': ENGINEERING},
        'execution_contract': (CHOOSE + 'It requires the thumb tip of a fist with the thumb extended on the chin site, the thumb up, then, '
                               'within carry_max_s, the thumb tip at least carry_min_m from the chin site with the palm centre no more than '
                               'carry_rise_max_m above its height at the contact, the fist and the upright thumb kept, and the episode to '
                               'end carried like that, stable. The hand must not sink into the body.' + NOT_EVALUATED),
    },
    'cry': {
        'queries': (216,), 'calibration': 235, 'also_viewed': (255, 275, 295), 'entry': 'aglamak',
        'family': 'point_stroke_down', 'hands': None,
        # The eye lies in the open face window of the released G1 mesh: the visor gives it a visible surface, and the site
        # itself is offered to this contract only.
        'scene': {'face_visor': FACE_VISOR['version'], 'extra_sites': ['eye_right']},
        'scope': ('Scoped AGLAMAK (cry, Turkish Sign Language) components on the welded G1 torso and right arm with the mounted Sharpa '
                  'hand: the index tip of an index-led hand laid on the eye site of the dominant side, then lowered by at least 3 cm in '
                  'that handshape, with a stable end. Contact is geometric (the index tip against the head collider, in front of the '
                  'face visor). Not complete TID recognition, the second eye and the middle finger of the dictionary entry, nonmanual '
                  'production or source-motion fidelity.'),
        'text': ('AGLAMAK (cry) is one-handed, made with the dominant right hand. Handshape: the index finger straight, the ring and '
                 'little fingers closed; the middle finger may be straight beside the index, as in the dictionary entry, or closed, as in '
                 'the independent examples. The index tip is laid at the eye on the dominant side; then it is drawn down the cheek, like '
                 'a tear. The dictionary entry touches the fingertips of the index and middle finger to the eyes and lowers them. In the '
                 'independent same-sign example the tip of the index rests at the outer corner of the eye, runs down the cheek and stops '
                 'beside the mouth.'),
        'dictionary_use': ('One hand at face level, index and middle finger open, the fingertips touched to the eyes and then lowered. The '
                           'four AUTSL examples viewed use the index finger alone, at the eye of the dominant side, and draw it down the '
                           'cheek to the level of the mouth.'),
        'interpretation': ('The form from the dictionary entry and the source frames of the calibration example; the handshape, the '
                           'contact at the eye and the timing from the frames; the drop of the fingertip and its sideways change from the '
                           'example\'s packaged retarget (which does not reproduce the contact); the contact band follows the G1 head.'),
        'criteria': {'handshape': 'index_led', 'finger_extension_max_rad': .35, 'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05,
                     'contact_site': 'eye_right', 'contact_point': 'index_tip', 'contact_normal_band_m': [-.006, .012],
                     'contact_lateral_max_m': .025, 'contact_min_s': .05, 'stroke_max_s': 3., 'stroke_drop_min_m': .03,
                     'stroke_lateral_dominance_min': 1., **ROBOT},
        'control_placement': {'point': 'index_tip', 'start': 'eye_right', 'end': 'cheek_right', 'side_site': 'nose', 'wrong_start': 'chin',
                              'wrong_end': 'chest', 'location': 'neutral_space_chin_height', 'orientation': 'index_across_palm_down',
                              'low_location': 'neutral_space_chest_height'},
        'controls': ('positive', 'positive_two_fingers', 'no_action', 'touch_only', 'stroke_without_contact', 'upward_stroke',
                     'sideways_stroke', 'wrong_start', 'wrong_handshape_5'),
        'threshold_provenance': {
            'handshape': ('Dictionary: index and middle finger open, the others closed. The four examples open the index alone. Scored '
                          'as index-led, which both satisfy: the index straight (bent at most 0.35 rad at the knuckle and the middle '
                          'joint), the ring and little fingers closed (at least 1.05 rad at both); the middle finger and the thumb are not '
                          'scored.'),
            'place': ('Dictionary: the fingertips are touched to the eyes; the examples lay the index tip at the outer corner of the eye '
                      'on the dominant side. Scored at the eye_right site of the G1: the head collider point 3 cm to the dominant side of '
                      'the nose line and 0.16 m above the shoulder line (the nose site lies at 0.14 m, the forehead site at 0.20 m), in '
                      'the open face window of the released mesh, where the face visor is the visible surface 8 mm behind it. The index '
                      'tip within the contact band of the one-site contact signs (6 mm inside to 12 mm outside the collider surface, at '
                      'most 2.5 cm to the side) for at least 0.05 s (the example rests about 0.2 s). One eye is scored, as in the '
                      'examples.'),
            'stroke': ('Dictionary: then lowered; the examples draw the fingertip down the cheek to beside the mouth. The index tip at '
                       'least 3 cm below its highest position during the contact (the example\'s retarget: 6 to 7 cm; on the G1 face the '
                       'cheek site lies 4 cm below the eye site, the chin site 7 cm), its sideways change at most the drop itself (down '
                       'more than across; the example runs from the outer corner of the eye in toward the mouth, up to 0.84 of its drop '
                       'in the retarget), within 3 s of the contact (the example takes 0.5 s), the handshape kept. Whether the fingertip '
                       'stays on the cheek is not scored: the entry only lowers it.'),
            'engineering': ENGINEERING},
        'execution_contract': (CHOOSE + 'It requires the index tip of an index-led hand on the eye_right site, then, within stroke_max_s, '
                               'the index tip at least stroke_drop_min_m below where it lay, with little sideways change, the handshape '
                               'held until then, and a stable end. The hand must not sink into the body.' + NOT_EVALUATED),
    },
    'family': {
        'queries': (277, 278), 'calibration': 237, 'also_viewed': (217,), 'entry': 'aile',
        'family': 'two_hand_wrist_cross', 'hands': 'two', 'hand_contact': True,
        'scope': ('Scoped AILE (family, Turkish Sign Language) components on the welded G1 torso and both arms with the mounted Sharpa '
                  'hands: the two wrists laid together with their inner sides toward each other, the hands open or loosely curved and '
                  'crossed, in front of the abdomen or the lower chest, held so, then a stable end. Contact between the wrists is '
                  'geometric (collider hulls; self-contact is not simulated). Not complete TID recognition, which wrist lies on the other, '
                  'the direction of the fingers (the examples hold the crossed forearms upright in front of the chest; the G1 crosses its '
                  'hands level in front of the abdomen), contact force, nonmanual production or source-motion fidelity.'),
        'text': ('AILE (family) is two-handed. Handshape: both hands open, flat or loosely curved. The two wrists are brought together so '
                 'that their inner sides touch, the hands crossed, and are held so for a moment. The dictionary entry places the hands at '
                 'abdomen level. In the independent same-sign example the forearms cross in front of the chest, the wrist of one arm '
                 'against the wrist of the other with the inner sides together, both hands loosely curved, and stay so for about 0.7 s.'),
        'dictionary_use': ('Both hands at abdomen level, flat and curved; the wrists touched to each other so that their inner sides meet. '
                           'The entry names neither which wrist lies on the other nor the direction of the fingers.'),
        'interpretation': ('The form from the dictionary entry and the source frames of the calibration example: the wrists together with '
                           'their inner sides facing, the crossed hands, the hold and its duration from the frames. The example\'s packaged '
                           'retarget keeps the two wrist joints on their own sides, about 16 cm apart, so it does not reproduce the '
                           'crossing; it gives the handshape, the angle between the two hands and the height. The contact band and the '
                           'distance of the wrist joints follow the G1 wrists.'),
        'criteria': {'handshape': 'unclosed', 'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05,
                     'contact_max_m': .012, 'hands_penetration_max_m': .01, 'wrist_joint_distance_max_m': .09, 'inner_side_min': .7,
                     'cross_min_rad': 1.05, 'location_box_body_m': {'x': [.12, .45], 'y': [-.12, .12], 'z': [-.36, -.02]},
                     'contact_hold_min_s': .3, 'rest_speed_max_m_s': .03, 'holds_min': 1, **ROBOT},
        'control_placement': {'base': {'location': 'crossed_abdomen', 'orientation': 'fingers_forward_left_palm_up'},
                              'start': {'location': 'over_crossed_abdomen', 'orientation': 'fingers_forward_left_palm_down'},
                              'handshape': '5', 'site': 'left_wrist', 'part': 'wrist',
                              'wrong_base_orientation': 'fingers_forward_left_palm_down', 'shallow_base_orientation': 'palm_up',
                              'palm_site': 'left_palm'},
        'controls': ('positive', 'no_action', 'hover_without_contact', 'brief_touch', 'left_palm_down', 'crossed_too_little',
                     'wrist_on_palm', 'wrong_handshape_s', 'right_hand_only'),
        'threshold_provenance': {
            'handshape': ('Dictionary: both hands flat and curved. The examples hold both hands open and loosely curved, one of them '
                          'close to a loose fist. Scored as unclosed, as AGIR: no finger bent 1.05 rad or more at the knuckle or the '
                          'middle joint (the bounds a fist reaches); the spread of the fingers and the thumbs are not scored.'),
            'wrists': ('Dictionary: the wrists are touched to each other. The wrist bodies of the two arms (the two G1 links next to each '
                       'hand) within 12 mm of each other (the contact band of the hand-contact contracts), never more than 10 mm into each '
                       'other, with the two wrist joints at most 9 cm apart: a G1 wrist laid on the other one has its joint 6.5 cm from '
                       'the other joint, and 9 cm leaves the contact band and the 1 cm by which a touch may stop short. The example\'s '
                       'packaged retarget does not reproduce this: it keeps the wrist joints 15 to 18 cm apart, each on its own side.'),
            'inner_sides': ('Dictionary: so that the inner sides of the wrists meet. In the examples the wrist nearer the body has its palm '
                            'turned away from the signer and the wrist in front of it has its palm toward the signer. Scored along the '
                            'line from the left wrist joint to the right one: the left palm normal at least 0.7 along it and the right '
                            'palm normal at most -0.7 (each palm within 45 degrees of facing the other wrist). With one wrist lying on the '
                            'other, as the G1 does it, that is the lower palm up and the upper palm down.'),
            'crossing': ('The examples cross the forearms; the two hands point about 70 degrees apart in the retarget of the calibration '
                         'example (1.16 to 1.35 rad) and at a right angle on the G1. The directions of the two metacarpals at least '
                         '1.05 rad (60 degrees) apart; hands 45 degrees apart, the nearest pose the G1 reaches with the wrists '
                         'together, do not count.'),
            'location': ('Dictionary: abdomen level. The examples hold the wrists in front of the upper chest. The left wrist joint 0.12 '
                         'to 0.45 m forward, within 0.12 m of the midline and from 0.36 m to 0.02 m below the shoulder line (the '
                         'example\'s retarget: 0.02 to 0.05 m below it; the G1 lays its wrists together 0.22 m below it).'),
            'hold': ('The example holds the wrists together for 0.73 s. A hold of at least 0.3 s in which the right wrist joint moves '
                     'at most 0.03 m/s relative to the left one, the bounds of HELP: a touch released at once stays in the contact band '
                     'about 0.3 s on the robot but is not still. At least one hold; the hands may part afterwards, as in the example.'),
            'hands': ('Self-contact is not simulated: the controller refuses motions that would push one hand or forearm more than 8 mm '
                      'into the other, and the checker fails an episode in which they overlap by more than 10 mm.'),
            'engineering': ENGINEERING},
        'execution_contract': (CHOOSE.replace('poses only. ', 'poses only (contact between the wrists from the collider hulls of both arms). ')
                               + 'Both hands sign; the hands skill chooses which hand moves. It requires the two wrists laid together '
                               'with their inner sides toward each other (for the right wrist lying on the left one: the left palm up, '
                               'the right palm down), both hands open or loosely curved and crossed at least cross_min_rad apart, in '
                               'front of the abdomen or the lower chest, held still together for at least contact_hold_min_s, neither '
                               'hand sinking into the body or into the other arm, and a stable end.' + NOT_EVALUATED),
    },
}


def identity(entry):
    return {'dataset': entry['dataset'], 'sample_id': str(entry['sample_id']), 'user_id': str(entry['user_id']),
            'semantic_action': entry['action'], 'variation_id': None}


def support(manifest, query):
    """Same signer, other signs, official training split; never the query."""
    return [{'sample_id': x['sample_id'], 'semantic_action': x['action'], 'signer_id': x['user_id'], 'class_id': x['provenance']['class_id'],
             'split': x['split'], 'video_sha256': x['provenance']['sha256']}
            for x in manifest if x['user_id'] == query['user_id'] and x['action'] != query['semantic_action'] and x['split'] == 'train'
            and str(x['sample_id']) != query['sample_id']]


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in SIGNS:
        raise SystemExit(__doc__)
    sign, s = sys.argv[1], SIGNS[sys.argv[1]]
    if set(s.get('scene', {}).get('extra_sites', ())) - set(OPTIONAL_SITES):
        raise ValueError('The contract names a contact site the scene does not offer')
    if hashlib.sha256(DICTIONARY.read_bytes()).hexdigest() != DICTIONARY_SHA:
        raise ValueError('The dictionary file differs from the recorded release')
    index = {x['number']: x for x in json.loads((ROOT / 'motion_player/index.json').read_text())['samples']}
    manifest = json.loads((ROOT / 'manifests/autsl.json').read_text())['samples']
    released = {str(x['sample_id']): x for x in manifest}
    cal = identity(index[s['calibration']])
    reading = json.loads((READINGS / f"{cal['sample_id']}.json").read_text())
    if (reading['dictionary_entry'] != s['entry'] or reading['gloss'] != sign or reading['dictionary']['file_sha256'] != DICTIONARY_SHA
            or cal['semantic_action'] != sign or s['calibration'] in s['queries']):
        raise ValueError('The calibration example does not match the sign, its dictionary entry or its independence from the queries')
    entry = {k: reading['dictionary'][k] for k in ('headword', 'pdf_page', 'printed_page', 'text_tr', 'text_en')}
    viewed = ', '.join(str(n) for n in (s['calibration'], *s['also_viewed']))
    for clip in s['queries']:
        query = identity(index[clip])
        if query['semantic_action'] != sign or query['dataset'] != 'autsl' or query['user_id'] == cal['user_id']:
            raise ValueError(f'Clip {clip} is not a {sign} query by a signer other than the calibration example\'s')
        labels = released[query['sample_id']]['provenance']
        contract = {
            'version': f'autsl_{sign}_humanoid_v1', 'family': s['family'], **({'hands': s['hands']} if s['hands'] else {}),
            **({'hand_contact': True} if s.get('hand_contact') else {}),
            'form': s['entry'], 'scope': s['scope'], 'source_condition': query, **({'scene': s['scene']} if 'scene' in s else {}),
            'source_labels': {'class_id': labels['class_id'], 'turkish_gloss': labels['turkish_gloss'], 'language': 'Turkish Sign Language (TID)'},
            'semantic_definition': {
                'protocol': 'description-assisted', 'paraphrase': True, 'same_text_for_every_persona_condition': True, 'text': s['text'],
                'sources': [{'id': 'tid_meb_dictionary_2015', 'citation': reading['dictionary']['source'] + '.', 'data_url': DICTIONARY_URL,
                             'data_file': DICTIONARY_URL.rsplit('/', 1)[1], 'data_sha256': DICTIONARY_SHA, 'entry': entry,
                             'use': s['dictionary_use']},
                            {'id': f"calibration_{s['calibration']}_source_frames", 'sample_id': cal['sample_id'], 'clip_id': s['calibration'],
                             'signer_id': cal['user_id'], 'variation_id': None, 'video_sha256': reading['video_sha256'],
                             'use': 'Independent same-sign example by another signer. Not the held-out query.'}]},
            'calibration': {'clip_id': s['calibration'], 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': None,
                            'report': f'reports/autsl_sign/{sign}_v1_clip{clip}_calibration.json', 'interpretation': s['interpretation']},
            'criteria': s['criteria'], 'control_placement': s['control_placement'], 'threshold_provenance': s['threshold_provenance'],
            'execution_contract': s['execution_contract'], **{k: SHARED[k] for k in ('persona', 'source_persona_status')},
            'user_history': support(manifest, query),
            **{k: SHARED[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
            'controls_required': {m: 'PASS' if m.startswith('positive') else 'FAIL' for m in s['controls']},
            'design_exposure': (f"The coding agent viewed source frames of clips {viewed} (the calibration example first), all outside B04 and "
                                f"none a query of this sign, on 2026-11-11 to read the form; none of the B04 queries "
                                f"({', '.join(map(str, s['queries']))}) was viewed. Thresholds come from the dictionary entry, the WLASL "
                                'contracts and the G1 body; the retarget of the calibration example was measured to check them, no query was.'),
        }
        out = ROOT / f'configs/tasks/autsl_{sign}_humanoid_v1_clip{clip}.json'
        with out.open('x') as f:
            json.dump(contract, f, indent=1, ensure_ascii=False)
            f.write('\n')
        print(out.relative_to(ROOT), query['sample_id'], query['user_id'], 'support', len(contract['user_history']),
              hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()
