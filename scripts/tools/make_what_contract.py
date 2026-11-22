"""Write the WHAT variation-1 base contract (query 380, calibration 381; both hands, mirrored) from the MOTHER template.

ASL-LEX what_1: two 5 hands, symmetrical, neutral space, a straight movement, repeated. Both released variation-1
examples (380, 381) are in B14 and calibrate each other's contracts; the 381 contract is derived from this one with
scripts/build_wlasl_yes_clip_contract.py. Thresholds were set from the two readings before either retarget was measured.
Run from the worktree root: python -I scripts/tools/make_what_contract.py   (refuses to overwrite)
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
CONTROLS = ('positive', 'no_action', 'static_palms_up', 'one_way', 'small_shake', 'palms_down', 'wrong_handshape_s', 'wrong_location',
            'forward_back_shake', 'right_hand_only')


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'what_1')
    template = json.loads((ROOT / 'configs/tasks/wlasl_mother_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 380)), identity(*sample(manifest, 381))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    if reading['asl_lex_entry'] != 'what_1' or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id']):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'what_1', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('Two 5 hands, symmetrical, neutral space without contact, a straight movement, repeated. Both released '
                      'variation-1 examples hold the palms up and move the hands in and out together.')
    out = ROOT / 'configs/tasks/wlasl_what_humanoid_v1.json'
    c = {
        'version': 'wlasl_what_humanoid_v1',
        'family': 'two_hand_shake',
        'hands': 'mirrored',
        'form': 'what_1',
        'scope': ('Scoped WHAT (variation 1) components on the welded G1 torso and both arms with the mounted Sharpa hands, the left '
                  'side mirroring the right: both 5 hands palm up in front of the body between waist and chest height, moving in and '
                  'out together at least once, clear of the body and of each other, with a stable end. Not complete ASL recognition, '
                  'nonmanual production (the questioning face and shoulders), contact between the hands (not simulated) or '
                  'source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('WHAT, in the released variation-1 form, is made with both hands, mirror-symmetric. Both hands '
                                         'are 5 hands (fingers spread, thumbs open) held palm up in front of the body between waist and '
                                         'chest height, each on its own side, and they move in and out together. In the independent '
                                         'same-gloss example the palm-up hands rise in front of the chest, swing outward and come back '
                                         'inward once, mirror-symmetric.'),
                                'sources': [asl_lex, {'id': 'calibration_381_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 381,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example. Not the held-out query.'}]},
        'calibration': {'clip_id': 381, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/what_v1_clip380_calibration.json',
                        'interpretation': ('Both hands of the calibration example measured on its packaged retarget (the left as its '
                                           'mirror image) where usable, otherwise its source frames: handshape, palms up, location and '
                                           'the in-and-out movement; the location box follows the G1 body.')},
        'criteria': {'handshape': '5', 'finger_extension_max_rad': .35, 'finger_fan_min_rad': .2, 'thumb_extension_min_m': .07,
                     'palm_up_min': .5, 'location_box_body_m': {'x': [.12, .45], 'y': [-.40, -.03], 'z': [-.35, -.03]},
                     'no_contact_clearance_min_m': .01, 'shake_amplitude_min_m': .05, 'shake_reversals_min': 1,
                     'shake_reversal_min_m': .02, 'shake_run_min_s': .5, 'shake_lateral_dominance_min': 2., 'hands_gap_min_m': .02,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'control_placement': {'location': 'neutral_space_waist_height_wide', 'orientation': 'palm_up',
                              'wrong_location': 'neutral_space_shoulder_height_wide'},
        'threshold_provenance': {
            'handshape': 'ASL-LEX 5 on both hands: the 5 hand of MOTHER and FINISH (palmward bend at most 0.35 rad, fan at least 0.2 rad, thumb out at least 0.07 m).',
            'palm': 'Both examples hold the palms up: palm normal z at least 0.5, as for BOWLING.',
            'location': ('ASL-LEX Neutral space without contact. 380 holds the hands at waist height out to the sides, 381 at chest '
                         'height; on the G1 a box 0.12 to 0.45 m forward, 0.03 to 0.40 m from the midline on the hand\'s own side and '
                         '0.35 to 0.03 m below the shoulder line (waist to chest on the G1), with the 1 cm body clearance. The left hand '
                         'meets the same box as its mirror image.'),
            'movement': ('ASL-LEX Movement Straight, repeated. Both examples move the hands in and out together: 380 with three '
                         'reversals, 381 with one (outward, then inward); each hand travels roughly 0.08 to 0.1 m sideways. One reversal '
                         'suffices. At least 0.05 m of sideways travel, about half that of the examples and more than the robot\'s small '
                         '4 cm step; a reversal counts after 2 cm of return. Only moments whose sideways motion is at least twice the '
                         'rest of the motion count (dominance 2): on the robot, placing the hands swings them out past the target and '
                         'back in by about 6 cm at a sideways-to-other ratio of 1.3, and that settle must not count as an in-and-out '
                         'movement. The handshape, palms up and box must hold for at least 0.5 s.'),
            'hands': ('Contact between the hands is not simulated, so their link origins must stay at least 2 cm apart; the controller '
                      'refuses motions that would bring them within 4 cm.'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. Both hands sign: every action moves the right '
                               'hand and the controller makes the left hand its mirror image. The independent checker reads measured '
                               'rigid-body poses only, the left hand measured as its mirror image. It requires both 5 hands held palm up '
                               'inside the box in front of the body to move sideways, in and out, over at least shake_amplitude_min_m with '
                               'at least shake_reversals_min reversals, clear of the body, the hands apart, and a stable end. The pelvis is '
                               'welded. Nonmanual markers and source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('The coding agent viewed source frames of both B14 WHAT variation-1 clips (380, 381), which calibrate each '
                            'other\'s contracts; no other variation-1 example exists. Thresholds come from ASL-LEX, the two readings, '
                            'earlier contracts and the G1 body, and were set before either clip\'s retarget was measured.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()
