"""Write the THANKSGIVING base contract (query 376, calibration 377) from the MOTHER template.

Both released examples (376, 377, both in B14) lay the index of a G hand at the chin and move the hand down to the chest
once: the movement of the THIN variation-1 contracts with the handshape scored (family handshape_face_stroke). The chin site
has a visible surface on the released G1 mesh, so no face visor is needed. 376 and 377 calibrate each other's contracts; the
377 contract is derived with scripts/build_wlasl_yes_clip_contract.py.
Run from the worktree root: python -I scripts/tools/make_thanksgiving_contract.py   (refuses to overwrite)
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
CONTROLS = ('positive', 'no_action', 'touch_only', 'stroke_without_contact', 'upward_stroke', 'short_stroke', 'sideways_stroke',
            'wrong_start', 'wrong_handshape_1', 'wrong_handshape_h')
# The calibration sentence of each contract: what the other clip shows.
EXAMPLE = {377: ('the index finger of a G hand lies across at the chin, pointing to the non-dominant side, and the hand moves down and '
                 'toward the midline to the mid-chest, where it stops'),
           376: ('the index finger of a G hand lies across under and against the chin, pointing to the non-dominant side, and the hand '
                 'moves down to the upper chest, its fingers turning downward, and holds there')}


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'thanksgiving')
    template = json.loads((ROOT / 'configs/tasks/wlasl_mother_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 376)), identity(*sample(manifest, 377))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    if reading['asl_lex_entry'] != 'thanksgiving' or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id']):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'thanksgiving', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('One hand at the mouth with contact. ASL-LEX codes the index and middle fingers flat with the thumb open and no '
                      'path movement; both released examples extend the index finger and thumb only (a G hand), lay the index at the '
                      'chin and move the hand down to the chest, which the contract scores.')
    out = ROOT / 'configs/tasks/wlasl_thanksgiving_humanoid_v1.json'
    c = {
        'version': 'wlasl_thanksgiving_humanoid_v1',
        'family': 'handshape_face_stroke',
        'form': 'thanksgiving',
        'scope': ('Scoped THANKSGIVING components on the welded G1 torso and right arm with the mounted Sharpa hand: the index or thumb '
                  'tip of a G hand touches the chin, then the hand moves down to the chest in that handshape, then a stable end. Not '
                  'scored: which part of the index finger touches, the direction the fingers point at the end, the forward component '
                  'of the movement, the lips (the examples touch the chin), nonmanual production or source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('THANKSGIVING is one-handed, made with the dominant right hand. Handshape G: the index finger '
                                         'and thumb extended side by side, the other fingers closed. The index finger is laid at the '
                                         'chin, just below the lower lip, and the hand then moves down to the chest in one movement, '
                                         f'keeping the handshape. In the independent same-gloss example {EXAMPLE[377]}.'),
                                'sources': [asl_lex, {'id': 'calibration_377_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 377,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example. Not the held-out query.'}]},
        'calibration': {'clip_id': 377, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/thanksgiving_v1_clip376_calibration.json',
                        'interpretation': ('Handshape, one-handedness, the touch at the chin, the downward movement, its length in head '
                                           'heights, its sideways part and its end height from the source frames of the calibration '
                                           'example (no packaged retarget is used); lengths are converted with the G1 head.')},
        'criteria': {'handshape': 'G', 'finger_extension_max_rad': .35, 'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05,
                     'thumb_cross_max_m': .008,
                     'contact_site': 'chin', 'contact_points': ['index_tip', 'thumb_tip'], 'contact_normal_band_m': [-.006, .012],
                     'contact_lateral_max_m': .025, 'contact_min_s': .05,
                     'stroke_max_s': 3., 'stroke_drop_min_m': .06, 'stroke_end_z_max_m': 0., 'stroke_lateral_dominance_min': 1.25,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'stroke_sites': {'start': 'chin', 'end': 'chest'},
        'threshold_provenance': {
            'handshape': ('Both examples extend the index finger and thumb side by side with the other fingers closed (G); ASL-LEX '
                          'codes the middle finger extended too. Scored as the G hand of GRADUATE with its bounds: the index straight '
                          'within 0.35 rad, the other fingers closed beyond 1.05 rad, the thumb not across the fingers (the checker '
                          'does not tell a thumb along the index from one held away from it).'),
            'contact': ('ASL-LEX Head, Mouth, with contact. 377 lays the index at the chin just below the lower lip, 376 under and '
                        'against the chin. On the G1 the chin site is the visible lower rim of the face ring; the index or thumb tip '
                        'must touch it within the contact band of the other contracts for at least 0.05 s (377 about 0.08 s, 376 0.2 s).'),
            'stroke': ('Both move the hand down once after the touch, ending in front of the upper chest (376) or the mid-chest (377). '
                       'The middle of the hand travels about 0.47 (376) and 0.7 (377) head heights, the index tip about 0.95 and 0.8 '
                       '(frontal pixel estimates). The G1 head measures about 0.15 m from the chin to the crown, so the palm centre must '
                       'drop at least 0.06 m (0.4 head heights) and end at or below the shoulder line (the chest). The examples move '
                       'toward the midline by about 0.55 and 0.7 of the drop, because the hand reaches the chin from the dominant side: '
                       'the sideways change may be at most 0.8 of the drop (dominance 1.25); the forward component is not visible in '
                       'the frontal views and is not scored. The examples take about 0.1 s; the robot\'s slide takes up to about 2.6 s, '
                       'so the stroke must be complete within 3 s of the contact (an execution bound, as for THIN).'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. The independent checker reads measured '
                               'rigid-body poses only. It requires handshape G while the index tip or thumb tip touches the chin site, '
                               'then, within stroke_max_s, a downward movement of the hand of at least stroke_drop_min_m ending at or '
                               'below stroke_end_z_max_m with the handshape kept, and a stable end. The hand must not sink into the '
                               'body. The pelvis is welded. Nonmanual markers and source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('The coding agent viewed every source frame of both released THANKSGIVING clips (376, 377, both B14 '
                            'queries) and wrote their readings; the two calibrate each other\'s contracts because no other released '
                            'example exists. Thresholds come from the two readings, ASL-LEX, the THIN and GRADUATE contracts and the '
                            'G1 head; no frame was measured for a threshold beyond the readings\' estimates.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()
