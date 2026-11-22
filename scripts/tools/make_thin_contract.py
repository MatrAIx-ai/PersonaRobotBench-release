"""Write the THIN (released variation 1) base contract: query 347, calibration 349, both B04, from the BLACK template.

ASL-LEX codes THIN as two I hands touching and pulled apart (variation 0: 345, 346). Variation 1 holds five B04 clips. Four
of them (347, 348, 349, 350) share one one-handed form: the hand touches the chin or lips and is drawn straight down to the
base of the neck or the chest, each with a different handshape (index with thumb; two spread fingers; fist; open hand
closing to a fist). The contract scores that shared form and leaves the handshape and the touching hand part free. 351 (an
I hand drawn down the body from the collar, no face contact) is a different form with no second example and gets no
contract. The other contracts are derived with scripts/build_wlasl_yes_clip_contract.py, each calibrated on a clip of
another signer: 348 and 350 on 349, 349 on 347.
Run from the worktree root: python -I scripts/tools/make_thin_contract.py   (refuses to overwrite)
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
CONTROLS = ('positive', 'no_action', 'touch_only', 'stroke_without_contact', 'upward_stroke', 'short_stroke', 'sideways_stroke', 'wrong_start')


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'thin')
    template = json.loads((ROOT / 'configs/tasks/wlasl_black_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 347)), identity(*sample(manifest, 349))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    if (reading['asl_lex_entry'] != 'thin' or not reading['visible'].get('one_handed') or reading['visible'].get('movement') != 'straight_down'
            or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id'])):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'thin', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('ASL-LEX codes two I hands with contact, pulled apart (the variation-0 form); the variation-1 examples sign a '
                      'one-handed stroke down from the chin instead, so the contract scores that form. Kept as the gloss reference: '
                      'movement Straight, not repeated.')
    out = ROOT / 'configs/tasks/wlasl_thin_humanoid_v1.json'
    c = {
        'version': 'wlasl_thin_humanoid_v1',
        'family': 'face_stroke',
        'form': 'thin',
        'scope': ('Scoped THIN (one-handed variation 1, the form of clips 347 to 350) components on the welded G1 torso and right arm '
                  'with the mounted Sharpa hand: a hand point touches the chin, then the hand moves straight down to the base of the neck '
                  'or lower, then a stable end. The handshape and the touching hand part are not scored (the four examples differ); nor '
                  'are the forward component of the stroke, the lips (the robot face has no lip surface), nonmanual production or '
                  'source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('THIN, in the released variation-1 form, is made with the dominant right hand alone. The hand '
                                         'touches the chin, just below the lower lip, and is then drawn straight down, past the throat, '
                                         'to the base of the neck or the chest, once. The released examples use different handshapes '
                                         '(an index finger with the thumb, two spread fingers, a fist, an open hand closing to a fist), so '
                                         'the handshape is free. In the independent same-gloss example the top of a fist rests on the '
                                         'lower lip and chin and then moves straight down to the upper chest.'),
                                'sources': [asl_lex, {'id': 'calibration_349_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 349,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example (a B04 query of its own). Not the held-out query.'}]},
        'calibration': {'clip_id': 349, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/thin_v1_clip347_calibration.json',
                        'interpretation': ('One-handedness, the touch at the chin, the straight downward stroke, its length in head '
                                           'heights and its end height from the source frames of the calibration example (no packaged '
                                           'retarget exists); heights and lengths are converted with the G1 head.')},
        'criteria': {'contact_site': 'chin', 'contact_points': ['thumb_tip', 'index_tip', 'palm'], 'contact_normal_band_m': [-.006, .012],
                     'contact_lateral_max_m': .025, 'contact_min_s': .05, 'stroke_max_s': 3., 'stroke_drop_min_m': .07,
                     'stroke_end_z_max_m': .04, 'stroke_lateral_dominance_min': 2.,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'stroke_sites': {'start': 'chin', 'end': 'chest'},
        'threshold_provenance': {
            'contact': ('347 touches the chin below the lower lip with the index and thumb tips, 348 the lips and chin with the fingers, '
                        '349 the lower lip and chin with the top of the fist, 350 the lips and the side of the nose with the fingertips. '
                        'The robot face has a visible surface at the chin rim but none at the lips (contact sites need one within 1 cm '
                        'of the collision hull), so the touch is required at the chin site, with any of the thumb tip, the index tip or '
                        'the palm, within the contact band of the other contracts.'),
            'stroke': ('All four move straight down after the touch, once, travelling 0.50 to 0.90 head heights (frontal pixel '
                       'estimates) and ending at the base of the neck (347, 348), the upper chest (349) or mid-chest (350). The G1 head '
                       'measures about 0.15 m from the chin to the crown, so the palm centre must drop at least 0.07 m and end at or '
                       'below 0.04 m above the shoulder line, where the G1 torso outline widens above the shoulders (the neck base). '
                       'Straight: the sideways change at most half the drop (no example moves sideways); the forward component is not '
                       'visible in the frontal views and is not scored. The examples take 0.13 to 0.33 s; the robot\'s slide or two '
                       'moves take up to about 2.6 s, so the stroke must be complete within 3 s of the contact (an execution bound).'),
            'handshape': 'Not scored: the four examples use four different handshapes, and the gloss reference codes a different form.',
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. The independent checker reads measured rigid-body '
                               'poses only. It requires a contact of the thumb tip, index tip or palm with the chin site, then, within '
                               'stroke_max_s, a straight downward movement of the hand of at least stroke_drop_min_m ending at or below '
                               'stroke_end_z_max_m, and a stable end. The hand must not sink into the body. The pelvis is welded. '
                               'Nonmanual markers and source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('Coding agents read every source frame of the seven released THIN clips (345, 346: variation 0; 347 to 351: '
                            'variation 1, all B04 queries) and wrote the readings; the coding agent that wrote this contract checked the '
                            'frame sheet of 347. No variation-1 example outside B04 exists, so the four clips of this form calibrate each '
                            'other\'s contracts, each on a clip of another signer. Thresholds come from the four readings, earlier contracts '
                            'and the G1 head; no query frame was measured for a threshold.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()
