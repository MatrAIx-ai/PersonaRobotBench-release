"""Write the TABLE (released variation 0) base contract: query 374, calibration 375, both B14, from the HELP version 3 template.

ASL-LEX codes TABLE as an open B hand at the back of the non-dominant forearm (OneHanded: the non-dominant arm is only the
location; Arm / ForearmBack, contact, straight, repeated). Both released variation-0 clips (374, signer 38; 375, signer 4) hold
both forearms level across the chest, the right one above the left, both hands flat B hands palm down, and bring the right
forearm and hand down onto the back of the left forearm: 374 twice (a short tap, then a rest), 375 once. The contract scores
that shared core on the G1: the left forearm held level across the body as a base (COMPUTER variation 0's bounds) and the
right B hand, palm down, landing from above on the top of the left forearm (not the wrist or hand) and resting there. 374 and
375 calibrate each other's contracts; the 375 contract is derived with scripts/build_wlasl_yes_clip_contract.py.
Run from the worktree root: python -I scripts/tools/make_table_contract.py   (refuses to overwrite)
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
CONTROLS = ('positive', 'no_action', 'hover_without_contact', 'brief_touch', 'wrong_handshape_right_s', 'wrong_handshape_right_5',
            'wrong_palm_orientation', 'forearm_not_across', 'rests_on_the_wrist', 'right_hand_only')
COMPUTER = 'configs/tasks/wlasl_computer_forearm_humanoid_v1.json'


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'table')
    template = json.loads((ROOT / 'configs/tasks/wlasl_help_humanoid_v3.json').read_text())
    computer = json.loads((ROOT / COMPUTER).read_text())['criteria']
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 374)), identity(*sample(manifest, 375))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    seen = reading['visible']
    if (reading['asl_lex_entry'] != 'table' or seen.get('handshape') != 'B' or seen.get('site') != 'left_forearm_back'
            or not seen.get('palm_down') or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id'])):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'table', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('Open B hand, location the back of the non-dominant forearm, contact, a straight repeated movement. ASL-LEX codes '
                      'the sign one-handed because the non-dominant arm only provides the location; both released examples hold the '
                      'left forearm level across the body, its hand flat, and the contract scores the right hand coming down onto it.')
    out = ROOT / 'configs/tasks/wlasl_table_humanoid_v1.json'
    base_bounds = {k: computer[k] for k in ('forearm_across_min', 'forearm_level_max', 'wrist_y_max_m', 'forearm_height_m')}
    c = {
        'version': 'wlasl_table_humanoid_v1',
        'family': 'two_hand_forearm_rest',
        'hands': 'two',
        'hand_contact': True,
        'form': 'table',
        'scope': ('Scoped TABLE (variation 0) components on the welded G1 torso and both arms with the mounted Sharpa hands: the left '
                  'forearm held level across the body as a base, the right B hand coming down from above, palm down, onto the top of '
                  'the left forearm and resting there, then a stable end. Contact between the arms is geometric (collider hulls; '
                  'self-contact is not simulated). Not complete ASL recognition, the right forearm lying along the left one, the number '
                  'of taps, a forearm fully across the body, contact force, nonmanual production or source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('TABLE, in the released variation-0 form, is made with both forearms held level across the front '
                                         'of the body, the right one above the left, both hands flat B hands (fingers straight and '
                                         'together) with the palms down. The left forearm is the base. The right hand and forearm come '
                                         'down from above onto the top of the left forearm and rest there briefly; the movement may be '
                                         'repeated. In the independent same-gloss example the right forearm, raised above the left one, '
                                         'lowers onto it and rests there for about 0.3 s.'),
                                'sources': [asl_lex, {'id': 'calibration_375_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 375,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example (a B14 query of its own). Not the held-out query.'}]},
        'calibration': {'clip_id': 375, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/table_v1_clip374_calibration.json',
                        'interpretation': ('On the calibration example\'s packaged retarget, in its reading\'s contact window: the base '
                                           'forearm, the right palm down, the right hand over the forearm and the landing; the contact, '
                                           'the handshape and the hold from its source frames (the retarget carries no collider hulls).')},
        'criteria': {'handshape': 'B', 'finger_extension_max_rad': .35, 'finger_together_max_rad': .15, **base_bounds,
                     'palm_down_min': .7, 'contact_regions': ['palm', 'fingers', 'little_side', 'index_side'], 'contact_max_m': .012,
                     'above_axis_min_m': .03, 'along_min_fraction': .25, 'forearm_margin_m': .03,
                     'contact_hold_min_s': .25, 'rest_speed_max_m_s': .03, 'rests_min': 1,
                     'landing_drop_min_m': .04, 'landing_window_s': 2., 'hands_penetration_max_m': .01,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'control_placement': PLACEMENT,
        'threshold_provenance': {
            'handshape': ('Both examples sign open B hands, palms down, fingers across the body. The right hand B as for BED and HELP\'s '
                          'base: fingers straight (at most 0.35 rad) and together (neighbouring spread at most 0.15 rad); its thumb is '
                          'free. The left hand (flat in both) is not scored.'),
            'base': ('Both examples hold the left forearm level across the chest. The bounds of COMPUTER variation 0 ('
                     + COMPUTER + '): the unit direction from elbow to wrist at least 0.7 toward the right, more across than forward; '
                     'level within 0.35 (20 degrees); the wrist at or beyond the midline; the middle of the forearm 0.05 to 0.30 m below '
                     'the shoulder line. The examples hold it at about 90 degrees; on the kinematic emulator the G1 left arm reaches '
                     'about 52 degrees (0.79), so a fully crossed forearm cannot be required.'),
            'palm': 'Both rest the right hand palm down: its palm normal within 45 degrees of straight down (body z at most -0.7).',
            'contact': ('Both rest the right hand, and its forearm, on the back of the left forearm, the right hand nearer the left '
                        'elbow than the wrist. A right hand region (palm, fingers, little-finger side or index side) within 12 mm of the '
                        'left forearm\'s collider hull (the contact band of the hand-contact contracts), never more than 10 mm into it, '
                        'with the right palm centre at least 0.03 m above the forearm axis (COMPUTER\'s above_axis_min_m) and, along the '
                        'forearm, from a quarter of its length from the wrist to 3 cm beyond the elbow: on the forearm, not on the wrist '
                        'or the left hand. With the palm down, the region that meets the forearm is the palm side of the hand. The right '
                        'forearm lying along the left one is not scored (the hands-and-forearms penetration guard keeps the arms apart '
                        'within 10 mm).'),
            'rest': ('A rest held at least 0.25 s: 375 rests 0.29 s and 374\'s second contact 0.43 s (its first tap, 0.13 s, is a tap '
                     'only; frames counted inclusively at 23.976 and 29.97 fps). During the rest the right palm centre moves at most '
                     '0.03 m/s relative to the middle of the forearm, as in HELP version 3, whose version-2 physical controls kept a '
                     'touch released at once in the contact band for 0.33 s. At least one rest: 374 taps twice, 375 once.'),
            'landing': ('Both bring the right forearm down from above (374 lifts it between its two contacts, 375 lowers it from above '
                        'the left): within 2 s before the rest begins, the right palm centre was at least 0.04 m higher. The controls '
                        'start the right hand 13 cm above the wrist end of the forearm (HELP version 1 measured 3.8 cm when the hand came '
                        'down only from touch_hand\'s 5 cm approach).'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. Both hands sign; the hands skill chooses which hand '
                               'moves. The independent checker reads measured rigid-body poses only (hand-forearm contact from the collider '
                               'hulls of both arms). It requires the left forearm held level across the body as a base and the right B hand, '
                               'palm down, coming down from above onto the top of the left forearm (not the wrist or the hand) and resting '
                               'there, still on it, for at least contact_hold_min_s, neither hand sinking into the body or into the other arm, '
                               'and a stable end. The pelvis is welded. Nonmanual markers and source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('Coding agents read every source frame of the contact windows of both released TABLE clips (374, 375; both '
                            'B14 queries) and sampled frames elsewhere, and wrote the readings (2026-10-21); the coding agent that wrote '
                            'this contract viewed zoomed frames of both contact windows, this query\'s among them. No other variation-0 '
                            'example exists, so 374 and 375 calibrate each other\'s contracts. Thresholds come from ASL-LEX, the two '
                            'readings, earlier contracts (COMPUTER variation 0, HELP version 3) and the G1 body; no query frame was '
                            'measured for a threshold. The base, start and near-miss placements of the controls were chosen on the '
                            'kinematic emulator.'),
    }
    if set(c['controls_required']) != set(CONTROLS):
        raise ValueError('controls_required must name every control')
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


# Control placements, chosen on the kinematic emulator (2026-11-06): the left forearm across as in COMPUTER variation 0; the
# right B hand waiting palm down 13 cm above the wrist end of the forearm, then touching the left_forearm site (the top of the
# forearm half way to the elbow, components_sign_humanoid.FOREARM_SITES) with the palm. Near misses: a fist on its fingers; spread fingers; palm up, the back of the
# hand on the forearm (turned on its edge the right forearm presses 12 to 50 mm into the left one); the left forearm pointing
# forward; straight down from the start onto the wrist end (the palm-down hand cannot reach over the left hand, and a slide
# toward the wrist presses the right forearm 33 mm into the left one).
PLACEMENT = {'base': {'location': 'across_body_lower_chest', 'orientation': 'fingers_across_palm_down'},
             'start': {'location': 'over_forearm_base_wrist', 'orientation': 'palm_down'},
             'handshape': 'B', 'base_handshape': 'B', 'region': 'palm', 'fist_region': 'fingers', 'wrong_orientation': 'palm_up',
             'not_across': {'location': 'base_chest_forward', 'orientation': 'palm_down'}, 'wrist_drop': [['down', 'large']]}


if __name__ == '__main__':
    main()
