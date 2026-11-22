"""Write the COMPUTER (released variation 1) contract: query 317 (B04), calibration 316 (outside B04), from the WHAT template.

ASL-LEX codes COMPUTER as two open-8 hands, symmetrical, circling in neutral space, repeated. The released variation-1 query
317 (signer 4) signs exactly that: open-8 hands palm forward in front of the shoulders, three mirror-image loops. The only
other variation-1 example, 316 (signer 38), circles two 5 hands beside the chin in the same direction. The contract scores
what both share: two open, spread hands held up palm forward in front of the shoulders, both circling in the frontal plane
at the same time, at least twice. It is run in the mirrored two-hand mode; the phase relation and the middle finger are not
scored.
Run from the worktree root: python -I scripts/tools/make_computer_v1_contract.py   (refuses to overwrite)
"""
import copy
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / 'scripts'))
from build_wlasl_yes_clip_contract import identity, sample, support  # noqa: E402

ASL_LEX = ROOT / 'outputs/wlasl_team/sources/asllex/signdata.csv'
ASL_LEX_SHA = '080ecc3de4b307a04dd9b2c2583c22bc623a5c731ab869d6e3905d4a3540fbd3'
FIELDS = ['Code', 'SignType.2.0', 'Handshape.2.0', 'NonDominantHandshape.2.0', 'SelectedFingers.2.0', 'Flexion.2.0', 'ThumbPosition.2.0',
          'MajorLocation.2.0', 'MinorLocation.2.0', 'Contact.2.0', 'Movement.2.0', 'RepeatedMovement.2.0']
CONTROLS = ('positive', 'no_action', 'static_in_place', 'half_loop', 'line_only', 'wrong_plane', 'wrong_handshape_s', 'wrong_location',
            'right_hand_only')


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'computer')
    template = json.loads((ROOT / 'configs/tasks/wlasl_what_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 317)), identity(*sample(manifest, 316))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    seen = reading['visible']
    if (reading['asl_lex_entry'] != 'computer' or not seen.get('both_hands_move') or seen.get('plane') != 'frontal'
            or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id'])):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'computer', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('Two hands, symmetrical, neutral space without contact, circular movement, repeated. The open-8 handshape and the '
                      'mirror-image phase are not scored: the independent example circles 5 hands in the same direction.')
    out = ROOT / 'configs/tasks/wlasl_computer_humanoid_v3.json'
    c = {
        'version': 'wlasl_computer_humanoid_v3',
        'family': 'two_hand_circle',
        'hands': 'mirrored',
        'form': 'computer',
        'scope': ('Scoped COMPUTER (two-handed variation 1) components on the welded G1 torso and both arms with the mounted Sharpa '
                  'hands, the left side mirroring the right: both open, spread hands held up palm forward in front of the shoulders, '
                  'circling in the frontal plane at the same time at least twice, clear of the body and of each other, with a stable '
                  'end. Not complete ASL recognition, the open-8 handshape (the middle finger is free), mirror-image versus '
                  'same-direction circling, nonmanual production or source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('COMPUTER, in the released variation-1 form, is made with both hands. Both hands are open with '
                                         'the fingers spread and pointing up, palms forward, each in front of its own shoulder between '
                                         'the upper chest and the chin, and both make small circles in the frontal plane at the same '
                                         'time, at least twice. In the independent same-gloss example two spread hands beside the chin '
                                         'circle twice together.'),
                                'sources': [asl_lex, {'id': 'calibration_316_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 316,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example. Not the held-out query.'}]},
        'calibration': {'clip_id': 316, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/computer_v3_clip317_calibration.json',
                        'interpretation': ('Both hands of the calibration example measured on its packaged retarget (the left as its '
                                           'mirror image) where usable, otherwise its source frames: open handshape, palms forward, '
                                           'fingers up, the place and the loops of each hand; the location box follows the G1 body.')},
        'criteria': {'handshape': 'open', 'finger_extension_max_rad': .35, 'finger_fan_min_rad': .2, 'thumb_extension_min_m': .07,
                     'palm_forward_min': .5, 'fingers_up_min': .5,
                     'location_box_body_m': {'x': [.10, .45], 'y': [-.35, -.06], 'z': [-.12, .14]}, 'no_contact_clearance_min_m': .01,
                     'circle_plane': 'yz', 'circle_radius_min_m': .02, 'circles_min': 2, 'circle_run_min_s': .5,
                     'circle_start_speed_max_m_s': .03, 'circle_start_still_s': .2, 'hands_gap_min_m': .02,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'control_placement': {'location': 'neutral_space_shoulder_height_wide', 'orientation': 'palm_forward', 'wrong_location': 'beside_head_eye'},
        'threshold_provenance': {
            'handshape': ('ASL-LEX and 317 show open-8 (the middle finger bent forward), 316 shows 5: the index, ring and little fingers '
                          'straight (at most 0.35 rad) with the fingers fanned (index-to-little spread at least 0.2 rad) and the thumb out '
                          '(at least 0.07 m) as for the 5 hand of MOTHER and WHAT; the middle finger is not scored.'),
            'palm_and_fingers': ('Both examples hold the palms toward the viewer with the fingers up: palm normal x at least 0.5 and '
                                 'metacarpal z at least 0.5.'),
            'location': ('317 circles in front of each shoulder from the upper chest to the chin, about 27 cm apart; 316 beside the chin, '
                         'about 20 cm apart, the palms at mouth height at the top of the loops. On the G1 a box 0.10 to 0.45 m forward, '
                         '0.06 to 0.35 m from the midline on the hand\'s own side and 0.12 m below to 0.14 m above the shoulder line '
                         '(upper chest to mouth on the G1), with the 1 cm body clearance; the left hand meets the same box as its mirror '
                         'image. The hands must stay 2 cm apart (link origins); the controller refuses motions bringing them within 4 cm.'),
            'circle': ('ASL-LEX Movement Circular, repeated; 317 makes three loops with each hand, 316 two. Two loops per hand, measured '
                       'as in COMPUTER variation 2 (version 2: enclosed area in the frontal plane over a 2 cm circle, counted from the '
                       'first standstill of 0.2 s at most 0.03 m/s inside the box). The two hands\' runs must overlap in time: both '
                       'examples circle both hands together. Mirror-image (317) and same-direction (316) circling both count.'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. Both hands sign: every action moves the right '
                               'hand and the controller makes the left hand its mirror image. The independent checker reads measured '
                               'rigid-body poses only, the left hand measured as its mirror image. It requires both open hands, palms '
                               'forward and fingers up, inside the box in front of the shoulders, each tracing at least circles_min loops '
                               'in the frontal plane at the same time, counted from a brief standstill after placing them, clear of the '
                               'body and of each other, and a stable end. The pelvis is welded. Nonmanual markers and source persona are '
                               'not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('A coding agent read every source frame of the released COMPUTER clips (313 to 317) and wrote the readings; the '
                            'coding agent that wrote this contract checked the frame sheets of 316 and 317. Thresholds come from ASL-LEX, '
                            'the two variation-1 readings, the COMPUTER variation-2 contract and the G1 body; no query frame was measured '
                            'for a threshold.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()
