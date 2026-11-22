"""Write the FINISH base contract (query 362, calibration 363) from the MOTHER template.

ASL-LEX codes FINISH with two 5 hands; both released variation-1 examples (362, 363, both in B14) sign it with the
dominant hand only, so the contract scores the one-handed form. 362 and 363 calibrate each other's contracts.
Run from the worktree root: python -I scripts/tools/make_finish_contract.py   (refuses to overwrite)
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
FIELDS = ['Code', 'Handshape.2.0', 'SelectedFingers.2.0', 'Flexion.2.0', 'ThumbPosition.2.0', 'SignType.2.0', 'MajorLocation.2.0',
          'MinorLocation.2.0', 'Contact.2.0', 'Movement.2.0', 'RepeatedMovement.2.0', 'UlnarRotation.2.0']
CONTROLS = ('positive', 'no_action', 'static_in_place', 'small_twist', 'wrong_handshape_s', 'wrong_location', 'wrong_motion_nod',
            'wrong_motion_wave')


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'finish')
    template = json.loads((ROOT / 'configs/tasks/wlasl_mother_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 362)), identity(*sample(manifest, 363))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    if reading['asl_lex_entry'] != 'finish' or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id']):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'finish', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('Handshape 5, neutral space, no contact, ulnar rotation (forearm twist), not repeated. ASL-LEX codes two hands; '
                      'both released variation-1 examples use the dominant hand only, so the second hand is not scored.')
    out = ROOT / 'configs/tasks/wlasl_finish_humanoid_v1.json'
    c = {
        'version': 'wlasl_finish_humanoid_v1',
        'family': 'neutral_twist',
        'form': 'finish',
        'scope': ('Scoped FINISH (one-handed variation) components on the welded G1 torso and right arm with the mounted Sharpa hand: '
                  'handshape 5 raised in front at shoulder to face height and a forearm twist there, clear of the body, with a stable '
                  'end. Not complete ASL recognition, the two-handed citation form, nonmanual production or source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('FINISH, in the released one-handed variation, is made with the dominant right hand. Handshape 5: '
                                         'all fingers extended and spread, thumb open. The hand is raised in front of the body between '
                                         'shoulder and face height and the forearm twists, turning the palm. In the independent '
                                         'same-gloss example the hand is raised in front of the face and the forearm turns the palm from '
                                         'facing forward to facing the side once.'),
                                'sources': [asl_lex, {'id': 'calibration_363_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 363,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example. Not the held-out query.'}]},
        'calibration': {'clip_id': 363, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/finish_v1_clip362_calibration.json',
                        'interpretation': ('Handshape, one-handedness, height and the twist from the source frames of the calibration '
                                           'example, checked against its retarget where usable; the location box follows the G1 body.')},
        'criteria': {'handshape': '5', 'finger_extension_max_rad': .35, 'finger_fan_min_rad': .2, 'thumb_extension_min_m': .07,
                     'location_box_body_m': {'x': [.14, .42], 'y': [-.30, .05], 'z': [-.05, .25]}, 'no_contact_clearance_min_m': .01,
                     'twist_min_rad': .35, 'twist_reversals_min': 0, 'twist_reversal_min_rad': .1, 'twist_run_min_s': .3,
                     'twist_axis_dominance_min': 1.,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'control_placement': {'location': 'neutral_space_shoulder_height', 'orientation': 'palm_contralateral',
                              'wrong_location': 'neutral_space_chest_height'},
        'threshold_provenance': {
            'handshape': 'ASL-LEX 5: all fingers FullyOpen, thumb Open; bounds as for the MOTHER and FINE 5 hand.',
            'location': ('ASL-LEX Neutral space without contact. The examples raise the hand in front of the shoulder (362) and the face '
                         '(363); on the G1 a box in front of the body (x 0.14 to 0.42 m), on the dominant side (y -0.30 to 0.05 m), from '
                         '0.05 m below to 0.25 m above the shoulder line, with the YES clearance of 1 cm from the body.'),
            'twist': ('ASL-LEX UlnarRotation 1, RepeatedMovement 0: one twist suffices (363 twists once, 362 more than once). The 0.35 rad '
                      'span is the visible-rotation bound of the CANDY twist; a reversal counts after 0.1 rad of return; the hand must '
                      'stay in the box with the handshape for at least 0.3 s. ASL-LEX Movement None (no path movement), and 363 raises '
                      'the hand before it twists: a step counts toward the twist only if its turn about the finger axis is at least as '
                      'large as its change of finger direction (dominance 1), so the turning that comes with raising the hand into '
                      'place is excluded. Added after the kinematic emulator showed that the placement turn inside the box (0.22 rad) '
                      'lifted a 0.30 rad control twist over the bound; set before any physical run.'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. The independent checker reads measured '
                               'rigid-body poses only. It requires handshape 5 held in front of the body between shoulder and face '
                               'height, clear of the body, while the hand turns about its finger axis by at least twist_min_rad; turning '
                               'that comes with raising or moving the hand does not count. The hand must not sink into the body and the episode must end with a stable hand. The pelvis is welded. '
                               'Nonmanual markers and source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('The coding agent viewed source frames of both B14 FINISH clips (362, 363), which calibrate each other\'s '
                            'contracts; no other variation-1 example exists. Thresholds come from ASL-LEX, earlier contracts and the '
                            'G1 body; no query frame was measured for a threshold.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()
