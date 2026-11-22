"""Write the THIN (released variation 0) contract: query 345, calibration 346 (both B14), from the BEFORE two-handed template.

ASL-LEX codes THIN (C_02_002) as two i hands (the little finger straight, thumbs closed), symmetrical, in neutral space, with
contact and a straight movement, not repeated. Both released variation-0 clips (345 signer 39, SignSchool; 346 signer 38,
StartASL) hold the left I hand at the nose, touch the right little fingertip to the left one from below and move the right hand
straight down (about 35 and 20 cm) while the left hand stays. They are the only variation-0 examples, so each calibrates the
other's contract (disclosed). The contract scores what both share, within the G1's range: two I hands, the little fingers
touching, then the right hand moving at least 10 cm straight down while the left hand stays. The variation-1 one-handed form is
wlasl_thin_humanoid_v1 (face_stroke); this is named thin2.
Run from the worktree root: python -I scripts/tools/make_thin2_contract.py   (refuses to overwrite)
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
            'wrong_thumb_right', 'wrong_handshape_left_5', 'wrong_direction')
# Chosen on the kinematic emulator (2026-11-07): the G1 cannot hold an I hand across in front of the face with the palm toward
# it (no reachable pose above chest height), and an upright left hand puts its forearm where the right hand must come from.
# The left I hand lies across in front of the mouth palm down, its little finger the front edge pointing to the right; the right
# I hand comes up from below, little finger up, touches the underside of the left little-finger edge, and moves straight down.
PLACEMENT = {'handshape': 'I', 'left_first': True,
             'base': {'location': 'base_nose_height_across', 'orientation': 'fingers_across_palm_down'},
             'start': {'location': 'under_base_nose_height', 'orientation': 'fingers_up_palm_back_left'},
             'touch': ['left_little_bottom', 'little_side'], 'depart': [['down', 'large']],
             # A right 5 or 1 hand is refused at its start (its straight index would press 12-13 mm into the left hand above it)
             # and an S fist at the touch (13.9 mm, emulator 2026-11-07); an I hand with its thumb extended reaches the touch and
             # the drop, so only the handshape fails.
             'wrong_handshapes': {'left': ['5']}, 'wrong_thumb': True,
             'wrong_depart': [['away_from_midline', 'large'], ['away_from_midline', 'large']]}


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'thin')
    template = json.loads((ROOT / 'configs/tasks/wlasl_before2_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 345)), identity(*sample(manifest, 346))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    seen = reading['visible']
    if (reading['asl_lex_entry'] != 'thin' or seen.get('handshapes') != {'right': 'I', 'left': 'I'} or not seen.get('contact_hand_hand')
            or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id'])):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'thin', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('Two i hands (little finger straight, thumb closed), symmetrical, contact, a straight movement, not repeated; both '
                      'released variation-0 examples sign this form, the left hand held at the nose (ASL-LEX codes neutral space).')
    out = ROOT / 'configs/tasks/wlasl_thin2_humanoid_v1.json'
    c = {
        'version': 'wlasl_thin2_humanoid_v1',
        'family': 'two_hand_depart',
        'hands': 'two',
        'hand_contact': True,
        'form': 'thin',
        'scope': ('Scoped THIN (two-handed variation 0) components on the welded G1 torso and both arms with the mounted Sharpa hands: '
                  'two I hands, the right little finger touching the left little finger, then the right hand moving at least 10 cm '
                  'straight down while the left hand stays, then a stable end. Contact between the hands is geometric (collider hulls; '
                  'self-contact is not simulated). Not complete ASL recognition, the palm directions, which parts of the little fingers '
                  'touch, where the hands are, contact force, nonmanual production or source-motion fidelity. (The one-handed variation 1 '
                  'is wlasl_thin_humanoid_v1.)'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('THIN, in the released variation 0, is made with two I hands (a fist with the little finger '
                                         'straight). The left hand is held still in front of the face, its little finger pointing toward '
                                         'the right; the right little fingertip touches the left little finger from below, then the right '
                                         'hand moves straight down, away from the left hand, which stays. In the independent same-gloss '
                                         'example the little fingertips meet in front of the mouth, then the right hand moves straight '
                                         'down about 20 cm to the chest while the left fist stays at the nose.'),
                                'sources': [asl_lex, {'id': 'calibration_346_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 346,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': ('The only other released variation-0 example (a B14 query of its own, whose '
                                                              'contract is calibrated on this query). Not the held-out query.')}]},
        'calibration': {'clip_id': 346, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/thin2_v1_clip345_calibration.json',
                        'interpretation': ('Both hands of the calibration example measured on its packaged retarget where one exists and is '
                                           'usable, otherwise its source frames: the handshapes, the little-finger contact, the drop of the '
                                           'right hand and the still left hand.')},
        'criteria': {'handshape': 'I', 'finger_extension_max_rad': .35, 'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05,
                     'thumb_cross_max_m': .008, 'contact_region': 'little_side', 'base_region': 'little_side', 'contact_max_m': .012,
                     'contact_min_s': .1, 'depart_min_m': .10, 'depart_window_s': 6., 'base_still_max_m': .05, 'base_follow_ratio_max': .5,
                     'depart_direction_body': [0., 0., -1.], 'depart_direction_min': .8,
                     'hands_penetration_max_m': .01,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'control_placement': PLACEMENT,
        'threshold_provenance': {
            'handshapes': ('I on both hands in both examples (ASL-LEX i): the little finger straight (knuckle and middle joint at most 0.35 '
                           'rad, as for straight fingers elsewhere), the index, middle and ring fingers closed (at least 1.05 rad, as for '
                           'the A, G and S hands), the thumb across them (thumb.cross_m at most 0.008 m, as for the S hand; hidden behind '
                           'the fists in most frames, ASL-LEX codes it closed).'),
            'palms': ('Not scored. Both examples hold both palms toward the body; the G1 reaches an I hand lying across in front of the '
                      'face only palm down (emulator scan, 2026-11-07), and ASL-LEX codes no palm direction.'),
            'contact': ('Both examples touch little fingertip to little fingertip for about 0.13 s: the right little-finger edge within '
                        '12 mm of the left one\'s collider hulls (the contact band of the other hand-contact contracts), never more than '
                        '10 mm into them, for at least 0.1 s. Which parts of the little fingers touch is not scored (the robot touches '
                        'the underside of the left little finger).'),
            'departure': ('345 drops about 35 cm to the waist, 346 about 20 cm to the chest, both straight down while the left hand '
                          'stays at the nose (drift about 1 cm by the readings; 2.8 and 3.3 cm on the packaged retargets, which move '
                          'the right palm centre 0.21 and 0.16 m). Within 6 s after the contact (the examples take about '
                          '0.2 s; an execution bound for the robot\'s 1 s steps) the right palm centre at least 0.10 m from where it was '
                          'at the end of the contact, its displacement within about 37 degrees of straight down (cosine at least 0.8); the '
                          'left hand within 0.05 m of its place and moving at most half as far as the right one. 0.10 m is half the '
                          'shorter drop: the G1 arm is about three quarters of an adult\'s and holds an upright hand only down to about '
                          'lower-chest height.'),
            'location': ('Not scored: both examples hold the left hand at the nose, ASL-LEX codes neutral space. The controls hold it in '
                         'front of the mouth.'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. Both hands sign; the hands skill chooses which hand '
                               'moves. The independent checker reads measured rigid-body poses only (the left hand measured as its mirror '
                               'image; hand-hand contact from the collider hulls of both hands). It requires two I hands, the right '
                               'little-finger edge touching the left one for at least contact_min_s, then the right hand moving at least '
                               'depart_min_m straight down (along depart_direction_body) while the left hand stays within base_still_max_m, '
                               'neither hand sinking into the body or into the other hand, and a stable end. The pelvis is welded. '
                               'Nonmanual markers and source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('The coding agent that wrote this contract read every source frame of both released variation-0 clips (345 and '
                            '346: both B14 queries, each the other\'s calibration example) and wrote their readings; the variation-1 clips '
                            '347-351 were read earlier for wlasl_thin_humanoid_v1. Thresholds come from ASL-LEX, the two readings, earlier '
                            'contracts and the G1 body; no query frame was measured for a threshold. The base, start and departure of the '
                            'controls were chosen on the kinematic emulator.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()
