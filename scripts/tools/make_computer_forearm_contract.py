"""Write the COMPUTER (released variation 0, the forearm form) contract: query 313 (B04), calibration 314 (outside B04), from the
YEAR template.

ASL-LEX codes COMPUTER only in its older form (two open-8 hands circling, no contact; variation 1 of the released clips).
Variation 0 holds three clips of a newer form: the left forearm held across the lower chest as a base and the right C hand
moving over its top from the wrist toward the elbow: 313 (B04 query) in about 1.6 large loops whose lower part runs along
the forearm, 314 (same signer) in one arc from a touch above the wrist to a rest next to the elbow, 315 (another signer) in
about 2.6 small loops over the wrist half. The contract scores what the three share: the forearm across the body, and the C
hand over its top near the wrist and then, by its own movement, further toward the elbow. 313 is the only B04 query of this
form, so there is no by-clip contract.
Run from the worktree root: python -I scripts/tools/make_computer_forearm_contract.py   (refuses to overwrite)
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
CONTROLS = ('positive', 'no_action', 'hand_still', 'reverse_pass', 'pass_above', 'short_pass', 'base_moves_instead',
            'wrong_handshape_right_b', 'forearm_not_across', 'right_hand_only')


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'computer')
    template = json.loads((ROOT / 'configs/tasks/wlasl_year_humanoid_v1.json').read_text())
    hand_c = json.loads((ROOT / 'configs/tasks/wlasl_computer_humanoid_v2.json').read_text())['criteria']
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 313)), identity(*sample(manifest, 314))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    seen = reading['visible']
    if (reading['asl_lex_entry'] != 'computer' or not seen.get('two_handed') or seen['handshapes']['right'] != 'C'
            or seen.get('pass_direction') != 'wrist -> elbow' or not seen.get('dominant_moves_base_static')
            or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id'])):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'computer', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('ASL-LEX codes the older two-handed circling form (variation 1 of the released clips); the variation-0 examples '
                      'sign the forearm form instead, which has no ASL-LEX entry, so the contract scores that form. Kept as the gloss '
                      'reference: the C hand of the forearm form is not coded there.')
    out = ROOT / 'configs/tasks/wlasl_computer_forearm_humanoid_v1.json'
    c = {
        'version': 'wlasl_computer_forearm_humanoid_v1',
        'family': 'two_hand_forearm_pass',
        'hands': 'two',
        'hand_contact': True,
        'form': 'computer',
        'scope': ('Scoped COMPUTER (variation 0, the forearm form) components on the welded G1 torso and both arms with the mounted '
                  'Sharpa hands: the left forearm held across the body in front of the lower chest as a base, and the right C hand over '
                  'its top near the wrist and then, by its own movement, over it further toward the elbow, then a stable end. Hand-forearm '
                  'proximity is geometric (collider hulls; self-contact is not simulated). Not complete ASL recognition, contact with the '
                  'forearm, the path between the two ends (loops or an arc), the number of passes, a forearm fully across the body, the '
                  'base handshape, nonmanual production or source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('COMPUTER, in the released variation-0 form, is made with both hands. The left forearm is held '
                                         'across the body in front of the lower chest, roughly level, the left hand (a loose fist, palm '
                                         'down) at the signer\'s right and the elbow at the left; it stays in place as a base. The right '
                                         'hand is a C hand (fingers together and curved, thumb open). It comes down onto the top of the '
                                         'left forearm near the wrist and moves over the top of the forearm toward the elbow, touching '
                                         'it or just above it. In the independent same-gloss example the C hand touches the top of the '
                                         'forearm just above the wrist, arcs up over it and lands next to the elbow, where it rests '
                                         'briefly; other examples move along the forearm in loops.'),
                                'sources': [asl_lex, {'id': 'calibration_314_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 314,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example (outside B04). Not the held-out query.'}]},
        'calibration': {'clip_id': 314, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/computer_forearm_v1_clip313_calibration.json',
                        'interpretation': ('The right palm along the left forearm measured on the calibration example\'s packaged retarget '
                                           '(both arms) in the reading\'s movement window; the base posture, the handshapes and the contact '
                                           'from its source frames, the retarget not reproducing the forearm across the body.')},
        'criteria': {'handshape': 'C', **{k: hand_c[k] for k in ('finger_extension_max_rad', 'finger_mcp_flexion_min_rad', 'finger_pip_flexion_min_rad',
                                                                  'finger_together_max_rad', 'thumb_extension_min_m')},
                     'forearm_across_min': .7, 'forearm_level_max': .35, 'wrist_y_max_m': 0., 'forearm_height_m': [-.30, -.05],
                     'near_forearm_max_m': .03, 'above_axis_min_m': .03, 'above_axis_max_m': .10, 'forearm_margin_m': .03,
                     'start_fraction_max': .35, 'pass_fraction_min': .3, 'pass_window_s': 4.,
                     'hands_penetration_max_m': .01, 'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03,
                     'final_hold_angular_speed_max_rad_s': .3, 'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03,
                     'max_sample_gap_s': .1},
        'control_placement': {'base': {'location': 'across_body_lower_chest', 'orientation': 'fingers_across_palm_down'},
                              'start': {'location': 'over_forearm_base_wrist', 'orientation': 'palm_down'},
                              'descent': [['down', 'large']], 'pass': [['toward_midline', 'large'], ['backward', 'small']],
                              'reverse': [['toward_midline', 'large'], ['backward', 'small'], ['down', 'large'], ['forward', 'small'],
                                          ['away_from_midline', 'large']],
                              'base_slide': {'right_wait': [['toward_midline', 'large'], ['backward', 'small']],
                                             'retract': [['backward', 'large'], ['away_from_midline', 'small']],
                                             'slide': [['forward', 'large'], ['toward_midline', 'small']]},
                              'not_across': {'start_orientation': 'fingers_across_palm_down',
                                             'right_wait': [['forward', 'large'], ['toward_midline', 'large']],
                                             'base': {'location': 'base_chest_forward', 'orientation': 'palm_down'},
                                             'base_moves': [['forward', 'large'], ['toward_midline', 'small']],
                                             'pass': [['down', 'large'], ['backward', 'large']]}},
        'threshold_provenance': {
            'handshape': ('C on the right hand in all three examples: the C bounds of the COMPUTER variation-2 contract (version 2). The '
                          'left hand is not scored (a loose fist in 313 and 314, a flat hand hanging down in 315).'),
            'base': ('All three hold the left forearm level across the lower chest or upper abdomen, the hand at the signer\'s right and '
                     'the elbow at the left: the wrist about 26 cm right of the midline in 313 and 314, at the midline in 315 (its hand '
                     'hanging to the right of it). Across: the unit direction from elbow to wrist at least 0.7 toward the right, more '
                     'across than forward (45 degrees). The examples hold it at about 90 degrees; on the kinematic emulator the G1 left '
                     'arm reaches about 52 degrees (0.79), so a fully crossed forearm cannot be required. Level within 0.35 (20 degrees). '
                     'The wrist at or beyond the midline. The middle of the forearm 0.05 to 0.30 m below the shoulder line (the G1 chest '
                     'and upper abdomen). The packaged retarget of 314 does not reproduce the base (its left forearm points forward and '
                     'up: elbow-to-wrist y -0.08 to -0.31 in the movement frames), so these bounds come from the readings.'),
            'over_forearm': ('313 passes along or just over the top of the forearm (contact not established), 314 touches its top at both '
                             'ends, 315 brings the thumb down to its top edge with a gap or shadow of 0.5 to 1.5 cm remaining. A right hand '
                             'region within 0.03 m of the left forearm\'s collider hulls (wrist and elbow links), the right palm centre '
                             '0.03 to 0.10 m above the forearm axis, between the wrist and the elbow with 0.03 m beyond either end. The G1 '
                             'forearm hulls are about 0.03 m in radius, so the palm centre is above the forearm\'s upper half; 314\'s C '
                             'stands upright on the forearm at the start, its palm centre about a forearm radius plus half the C above the '
                             'axis. On 314\'s retarget the palm centre is 0.05 to 0.07 m above its forearm axis at the start touch and about '
                             '0.09 m at the end. The upper bound also keeps a hand passing over the bulkier elbow link out of the forearm '
                             'band (on the emulator a hand 0.14 m above the axis comes within 0.022 m of the elbow hull).'),
            'pass': ('All three move from the wrist end toward the elbow: 313 from just beyond the wrist to a little past the middle, '
                     '314 from 20 to 30 % of the way from the wrist to next to the elbow, 315 in loops about 12 cm wide over the wrist half '
                     'of a forearm of about 25 cm. The start at most 0.35 of the forearm length from the wrist and a travel of at least 0.3 '
                     'of the length (the smallest, 315); on 314\'s retarget the palm moves from 0.00 to 0.05 to 0.95 to 1.04 of the length '
                     'relative to its forearm. The right palm itself must travel that far along the forearm: the base is held in place in '
                     'all three (it drifts 2 to 5 cm). Within 4 s: 314\'s arc takes 0.4 s and 315 loops in 0.37 s, while the robot\'s two '
                     'moves take about 2 s (an execution bound).'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. Both hands sign; the hands skill chooses which hand '
                               'moves. The independent checker reads measured rigid-body poses only (the left forearm from its elbow and '
                               'wrist links; hand-forearm proximity from the collider hulls of both arms). It requires the left forearm '
                               'held across the body, level, its wrist at or beyond the midline, in front of the chest; the right C hand '
                               'over the top of the forearm near the wrist and then, within pass_window_s, over it at least '
                               'pass_fraction_min of its length further toward the elbow by moving there itself; neither hand sinking into '
                               'the body or into the other arm; and a stable end. The pelvis is welded. Nonmanual markers and source persona '
                               'are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('Coding agents read every source frame of the three released variation-0 COMPUTER clips (313, a B04 query; '
                            '314 and 315, outside B04) and wrote the readings; the reading of 313 was corrected after a frame-by-frame '
                            're-read. Thresholds come from the three readings, the retarget of 314, earlier contracts and the G1 body; no '
                            'query frame was measured for a threshold. The base, start, pass and near-miss paths of the controls were chosen '
                            'on the kinematic emulator.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()
