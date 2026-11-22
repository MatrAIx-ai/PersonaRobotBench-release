"""Write the BEFORE (released variation 0) base contract: query 321, calibration 322, both B04, from the FINISH template.

ASL-LEX codes BEFORE as two flat-B hands, the dominant hand moving away from the non-dominant fingers. Both released
variation-0 clips (321, signer 32; 322, signer 4) sign a one-handed form instead: a 10 hand (fist, thumb extended) held
in front of the right shoulder, palm toward the body, thumb up and back over the shoulder; the contract scores that
form. 321 and 322 calibrate each other's contracts; the 322 contract is derived with
scripts/build_wlasl_yes_clip_contract.py. Thresholds come from the two readings, ASL-LEX and earlier contracts, and the
location from the G1 body; the readings, written by coding agents from every source frame, are disclosed in
design_exposure.
Run from the worktree root: python -I scripts/tools/make_before_contract.py   (refuses to overwrite)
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
CONTROLS = ('positive', 'no_action', 'brief_visit', 'wrong_handshape_b', 'wrong_handshape_thumb_in', 'wrong_location', 'wrong_orientation')


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'before')
    template = json.loads((ROOT / 'configs/tasks/wlasl_finish_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 321)), identity(*sample(manifest, 322))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    if (reading['asl_lex_entry'] != 'before' or reading['visible'].get('handshape') != '10' or not reading['visible'].get('one_handed')
            or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id'])):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'before', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('ASL-LEX codes two flat-B hands with contact; both released variation-0 examples sign a one-handed form at the '
                      'shoulder instead, so the contract scores that form (handshape, place and hold from the examples). Kept as the '
                      'gloss reference.')
    out = ROOT / 'configs/tasks/wlasl_before_humanoid_v1.json'
    c = {
        'version': 'wlasl_before_humanoid_v1',
        'family': 'location_hold',
        'form': 'before',
        'scope': ('Scoped BEFORE (one-handed variation 0) components on the welded G1 torso and right arm with the mounted Sharpa hand: '
                  'a 10 hand (fist, thumb extended) held still in front of the right shoulder, at the shoulder, palm toward the body and '
                  'thumb up, then a stable end. Not complete ASL recognition, the two-handed citation form, body contact at the '
                  'shoulder (seen in one example only), the backward direction of the thumb, nonmanual production or source-motion '
                  'fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('BEFORE, in the released variation-0 form, is made with the dominant right hand alone. Handshape '
                                         '10: a fist with the thumb extended up, away from the fist rather than across the fingers. The '
                                         'hand comes up to the front of the right shoulder and is held there, at the shoulder, with the '
                                         'palm toward the body and the thumb pointing up and back over the shoulder. In the independent '
                                         'same-gloss example the open hand swings up from the right side, closes into the 10 hand and '
                                         'rests its curled fingers on the front of the right shoulder for about one second.'),
                                'sources': [asl_lex, {'id': 'calibration_322_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 322,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example (a B04 query of its own). Not the held-out query.'}]},
        'calibration': {'clip_id': 322, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/before_v1_clip321_calibration.json',
                        'interpretation': ('Handshape, one-handedness, the place at the shoulder, the palm and thumb directions and the '
                                           'hold from the source frames of the calibration example (no packaged retarget exists); the '
                                           'location box follows the G1 body.')},
        'criteria': {'handshape': '10', 'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05, 'thumb_cross_max_m': .008,
                     'thumb_extension_min_m': .07, 'location_box_body_m': {'x': [.02, .16], 'y': [-.20, -.06], 'z': [-.08, .06]},
                     'near_body_max_m': .03, 'palm_back_min': .5, 'thumb_up_min_m': .03, 'hold_min_s': .5, 'hold_speed_max_m_s': .03,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'control_placement': {'location': 'front_of_shoulder_right', 'orientation': 'fingers_up_palm_back_left',
                              'wrong_location': 'neutral_space_chest_height', 'wrong_orientation': 'palm_forward'},
        'threshold_provenance': {
            'handshape': ('Both examples show a 10 hand: the four fingers curled into a fist (tight in 321, looser in 322) and the thumb '
                          'extended away from it. The fingers closed as for the A and S hands (knuckle and middle joint at least 1.05 rad), '
                          'the thumb beside the fist rather than across the fingers as for the WOMAN A hand (thumb.cross_m above 0.008 m), '
                          'and extended as for the 5 hand (tip at least 0.07 m from the index knuckle).'),
            'location': ('Both examples hold the fist in front of the right shoulder with the curled fingers at its outline (322 rests '
                         'them on the shoulder; in 321 contact cannot be seen). On the G1 a box 0.02 to 0.16 m forward of the shoulder '
                         'joints, 0.06 to 0.20 m to the dominant side and 0.08 m below to 0.06 m above the shoulder joint line, with the '
                         'hand no more than 0.03 m from the torso and head outline (at the shoulder, not held in front of the chest), and '
                         'no deeper than the 1 cm penetration bound. Contact itself is not required.'),
            'palm_and_thumb': ('Both examples show the back of the hand to the camera (palm toward the body) and the thumb pointing up '
                               'and back over the shoulder; the backward part cannot be measured from the frontal views. The palm normal '
                               'must point backward (body x at most -0.5); straight back is outside the arm\'s reach in front of its own '
                               'shoulder, the 45-degree upright fist is not. The thumb tip must lie at least 0.03 m above the palm centre.'),
            'hold': ('321 holds 0.50 s and 322 holds 1.0 s, each without repetition: at least 0.5 s with the palm centre moving at most '
                     '0.03 m/s (the final-hold speed bound).'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. The independent checker reads measured rigid-body '
                               'poses only. It requires handshape 10 held still for at least hold_min_s inside the box in front of the right '
                               'shoulder, at the body there, with the palm toward the body and the thumb up, and a stable end. The hand must '
                               'not sink into the body. The pelvis is welded. Nonmanual markers and source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('Coding agents read every source frame of the four released BEFORE clips (321, 322, variation 0; 323, 324, '
                            'variation 1) and wrote the readings; the coding agent that wrote this contract checked the frame sheets of '
                            '321, 322 and 324. 321 and 322 calibrate each other\'s contracts, since no other variation-0 example exists. '
                            'Thresholds come from ASL-LEX, the two readings, earlier contracts and the G1 body; no query frame was '
                            'measured for a threshold.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()
