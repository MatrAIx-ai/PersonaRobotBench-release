"""Write the BEFORE (released variation 1) contract: query 324 (B04), calibration 323 (outside B04), from the HELP v2 template.

ASL-LEX codes BEFORE as two flat-B hands, asymmetrical, the dominant hand at the front of the non-dominant fingers with contact,
moving away along a curve. Both released variation-1 clips sign two B hands with the palms toward the body and the fingers
toward the midline: in 324 (signer 38) the back of the right fingers touches the palm side of the left fingers and the right
hand moves 15-20 cm away to the right and holds; in 323 (signer 32) the fingertips meet and the right hand rises about 12 cm
toward the right shoulder and comes back. The contract scores what both share: the right fingers touching the left fingers,
then the right hand moving at least 8 cm away while the left hand stays.
The contract is named before2 (two-handed variation 1); wlasl_before_humanoid_v1 is the one-handed variation 0.
Run from the worktree root: python -I scripts/tools/make_before2_contract.py   (refuses to overwrite)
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
CONTROLS = ('positive', 'no_action', 'contact_only', 'depart_without_contact', 'short_departure', 'base_moves_too',
            'wrong_handshape_right_5', 'wrong_handshape_left_5')


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'before')
    template = json.loads((ROOT / 'configs/tasks/wlasl_help_humanoid_v2.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 324)), identity(*sample(manifest, 323))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    seen = reading['visible']
    if (reading['asl_lex_entry'] != 'before' or seen.get('handshapes') != {'right': 'B', 'left': 'B'} or not seen.get('contact')
            or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id'])):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'before', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('Two flat-B hands, asymmetrical, the dominant hand at the non-dominant fingers with contact, moving away, not '
                      'repeated; both released variation-1 examples sign this form.')
    out = ROOT / 'configs/tasks/wlasl_before2_humanoid_v1.json'
    c = {
        'version': 'wlasl_before2_humanoid_v1',
        'family': 'two_hand_depart',
        'hands': 'two',
        'hand_contact': True,
        'form': 'before',
        'scope': ('Scoped BEFORE (two-handed variation 1) components on the welded G1 torso and both arms with the mounted Sharpa hands: '
                  'two B hands with the palms toward the body, the right fingers touching the left fingers, then the right hand moving '
                  'at least 8 cm away while the left hand stays, then a stable end. Contact between the hands is geometric (collider '
                  'hulls; self-contact is not simulated). Not complete ASL recognition, which finger surfaces touch, the direction and '
                  'path of the departure, contact force, nonmanual production or source-motion fidelity. (The one-handed variation 0 '
                  'is wlasl_before_humanoid_v1.)'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('BEFORE, in the released two-handed variation 1, is made with two flat B hands (fingers straight '
                                         'and together) held in front of the chest with the palms toward the body and the fingers pointing '
                                         'toward the midline. The left hand stays as a base; the right fingers first touch the left '
                                         'fingers, then the right hand moves away from the left hand, toward the right side. In the '
                                         'independent same-gloss example the fingertips meet, then the right hand rises about 12 cm '
                                         'toward the right shoulder while the left hand stays.'),
                                'sources': [asl_lex, {'id': 'calibration_323_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 323,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example. Not the held-out query.'}]},
        'calibration': {'clip_id': 323, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/before2_v1_clip324_calibration.json',
                        'interpretation': ('Both hands of the calibration example measured on its packaged retarget (the left as its mirror '
                                           'image; hand contact from the collider hulls) where usable, otherwise its source frames: the '
                                           'handshapes, the palms, the finger contact and the departure from the still left hand.')},
        'criteria': {'handshape': 'B', 'finger_extension_max_rad': .35, 'finger_together_max_rad': .15, 'palm_back_min': .3,
                     'contact_region': 'fingers', 'base_region': 'fingers', 'contact_max_m': .012, 'contact_min_s': .1,
                     'depart_min_m': .08, 'depart_window_s': 6., 'base_still_max_m': .08, 'base_follow_ratio_max': .8,
                     'hands_penetration_max_m': .01,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'control_placement': {'base': {'location': 'base_chest_forward', 'orientation': 'fingers_across_palm_toward_body'},
                              'start': {'location': 'neutral_space_lower_chest_side', 'orientation': 'fingers_across_palm_toward_body'},
                              'depart': [['away_from_midline', 'large'], ['up', 'large']]},
        'threshold_provenance': {
            'handshapes': ('B on both hands in both examples (thumbs up, not scored): fingers straight (at most 0.35 rad) and together '
                           '(neighbouring spread at most 0.15 rad) as for BED and HELP.'),
            'palms': ('Both examples hold both palms toward the body (324 angled toward the midline and the signer\'s right): palm '
                      'normal x at most -0.3 on both hands during the contact.'),
            'contact': ('323 meets fingertip to fingertip for 0.13 s, 324 lays the back of the right fingers on the palm side of the '
                        'left fingers for 0.3 s: the right fingers within 12 mm of the left fingers\' collider hulls (the upper end of the '
                        'contact band of the other contracts), never more than 10 mm into them, for at least 0.1 s.'),
            'departure': ('323 rises about 12 cm toward the right shoulder (then returns to 3 cm beside the left hand), 324 moves 15 to '
                          '20 cm to the right and holds there: within 6 s after the contact (the examples take 0.2 to 0.3 s; an execution '
                          'bound for the robot\'s 1 s steps) the right palm centre at least 0.08 m from where it was at the end of the '
                          'contact. The left hand drifts about 5 cm in 323 by the reading (7.2 cm on its retarget) and 3 cm in 324: it must '
                          'stay within 0.08 m meanwhile and move at most 0.8 times as far as the right hand (323\'s retarget: 0.75; 324: '
                          'about 0.2), so a base that follows the right hand away fails. The direction is not scored (up in 323, sideways '
                          'in 324).'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. Both hands sign; the hands skill chooses which hand '
                               'moves. The independent checker reads measured rigid-body poses only (the left hand measured as its mirror '
                               'image; hand-hand contact from the collider hulls of both hands). It requires two B hands with the palms toward '
                               'the body, the right fingers touching the left fingers for at least contact_min_s, then the right hand moving '
                               'at least depart_min_m away while the left hand stays within base_still_max_m, neither hand sinking into the '
                               'body or into the other hand, and a stable end. The pelvis is welded. Nonmanual markers and source persona '
                               'are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('Coding agents read every source frame of the four released BEFORE clips (321, 322, 324: B04 queries; 323 outside '
                            'B04) and wrote the readings; the coding agent that wrote this contract checked the frame sheets of 321, 322 '
                            'and 324. Thresholds come from ASL-LEX, the two variation-1 readings, earlier contracts and the G1 body; no query '
                            'frame was measured for a threshold. The base, start and departure of the controls were chosen on the kinematic '
                            'emulator.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()
