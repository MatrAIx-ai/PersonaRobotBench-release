"""Write the GRADUATE (released variation 0) base contract: query 400, calibration 398, both B14, from the HELP version 3 template.

Version 2 (2026-11-06): the planning margin hands_guard_margin_m is 8 mm (version 1 used the controller default of 2 mm); every
criterion is unchanged. The version-1 episodes of 398-400 stand as run under version 1.

ASL-LEX codes GRADUATE as a g hand over the non-dominant B palm (AsymmetricalDifferentHandshape, Hand / HandAway / Palm,
circular movement, contact, not repeated). The four released variation-0 clips share this core: the right hand a G (index and
thumb extended side by side, the other fingers closed) comes down from at least chin height onto the upturned left palm and
rests there, on its little-finger side, for about 0.4 s. They differ in the path before the landing: 400 (signer 38) makes one
small loop in front of the face and then drops; 397, 398 and 399 (signer 45; source files titled 'Graduate, Guarantee') swing
up beside the head and down onto the palm in one arc, without a closed loop. As for HELP (whose two examples do not show
ASL-LEX's rising movement), the contract scores the shared core: the right G hand raised to at least shoulder height, then
coming down onto the left B palm and resting there upright on its little-finger side; the loop or arc is not scored. The G1
holds the hand upright only from lower-chest height down, so the high approach is scored in any orientation. 398 calibrates this contract; 400 calibrates the 398 and 399 contracts, derived with
scripts/build_wlasl_yes_clip_contract.py.
Run from the worktree root: python -I scripts/tools/make_graduate_contract.py   (refuses to overwrite)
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
          'MajorLocation.2.0', 'MinorLocation.2.0', 'SecondMinorLocation.2.0', 'Contact.2.0', 'Movement.2.0', 'RepeatedMovement.2.0']
CONTROLS = ('positive', 'no_action', 'hover_without_contact', 'brief_touch', 'no_high_approach', 'wrong_handshape_right_1',
            'wrong_handshape_right_s', 'wrong_handshape_left_5', 'wrong_contact_region', 'right_hand_only')
HELP = 'configs/tasks/wlasl_help_humanoid_v3.json'
# Control placements, chosen on the kinematic emulator (2026-11-06): the right G hand raised to chin height, palm toward the
# midline (as 400 at its chin); the left B hand palm up in front of the waist (HELP version 3); the right hand then upright over
# it (HELP version 3's start, 20 cm above the palm) and touching it with its little-finger side. Upright (palm toward the body,
# fingers across) the G1 does not reach chin or shoulder height, and from rest via the lower chest the G index meets the resting
# left thumb. Near misses: raised only to chest height (no high approach); a 1 hand (thumb across); an S fist; a 5 base;
# touching with the fingers, palm down; the right hand alone.
PLACEMENT = {'base': {'location': 'base_waist_center', 'orientation': 'fingers_forward_left_palm_up'},
             'high': {'location': 'neutral_space_chin_height', 'orientation': 'palm_contralateral'},
             'low': {'location': 'neutral_space_chest_height', 'orientation': 'palm_contralateral'},
             'start': {'location': 'over_base_waist_center', 'orientation': 'fingers_across_palm_toward_body'},
             'base_handshape': 'B', 'handshape': 'G', 'region': 'little_side', 'wrong_region_orientation': 'palm_down'}


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'graduate')
    template = json.loads((ROOT / HELP).read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 400)), identity(*sample(manifest, 398))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    seen = reading['visible']
    if (reading['asl_lex_entry'] != 'graduate' or seen.get('handshapes') != {'right': 'G', 'left': 'B'} or not seen.get('contact_hand_hand')
            or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id'])):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'graduate', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('Dominant g hand, non-dominant B hand, location the non-dominant palm, contact. ASL-LEX also codes a circular '
                      'movement; the released examples differ there (one small loop in front of the face in 400, one arc from beside '
                      'the head in 397 to 399), so the contract scores the G hand landing from high above and resting on the palm, '
                      'which all of them show.')
    out = ROOT / 'configs/tasks/wlasl_graduate_humanoid_v2.json'
    help_criteria = template['criteria']
    c = {
        'version': 'wlasl_graduate_humanoid_v2',
        'family': 'two_hand_high_rest',
        'hands': 'two',
        'hand_contact': True,
        'form': 'graduate',
        'scope': ('Scoped GRADUATE (variation 0) components on the welded G1 torso and both arms with the mounted Sharpa hands: the '
                  'left B hand held palm up in front of the waist as a base, the right G hand raised to at least shoulder height and '
                  'then coming down onto the left palm, resting upright on its little-finger side, then a stable end. Contact '
                  'between the hands is geometric (collider hulls; self-contact is not simulated). Not complete ASL recognition, the '
                  'circular movement before the landing, the G thumb\'s direction (G against L), contact force, nonmanual production '
                  'or source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('GRADUATE, in the released variation-0 form, is made with both hands. The left hand is a flat B '
                                         'hand (fingers straight and together) held palm up in front of the lower chest, as a base. The '
                                         'right hand is a G hand (index and thumb extended side by side, the other fingers closed); it '
                                         'moves round above the left hand at about face height and comes down from there onto the left '
                                         'palm, resting upright on its little-finger side, and stays there briefly. In the independent '
                                         'same-gloss example the right hand swings up beside the head and down in one arc onto the '
                                         'upturned left palm, and rests there for about 0.4 s.'),
                                'sources': [asl_lex, {'id': 'calibration_398_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 398,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example (a B14 query of its own). Not the held-out query.'}]},
        'calibration': {'clip_id': 398, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/graduate_v2_clip400_calibration.json',
                        'interpretation': ('On the calibration example\'s packaged retarget, in its reading\'s contact window: the left palm '
                                           'up and in place, the right hand above it and upright, the landing and the high approach; the '
                                           'handshapes, the contact surfaces and the hold from its source frames (the retarget carries no '
                                           'collider hulls).')},
        'criteria': {'handshape': 'G', 'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05, 'thumb_cross_max_m': .008,
                     'handshape_base': 'B', 'finger_extension_max_rad': .35, 'finger_together_max_rad': .15,
                     'palm_up_min': .5, 'base_box_body_m': copy.deepcopy(help_criteria['base_box_body_m']),
                     'contact_region': 'little_side', 'contact_max_m': .012, 'above_min_m': .02, 'contact_hold_min_s': .3,
                     'landing_drop_min_m': .04, 'landing_window_s': 2., 'high_approach_z_min_m': 0., 'high_approach_window_s': 6.,
                     'hands_penetration_max_m': .01, 'hands_guard_margin_m': .008,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1,
                     'thumb_side_up_min': .5, 'rest_speed_max_m_s': .03},
        'control_placement': PLACEMENT,
        'threshold_provenance': {
            'planning_margin': ('hands_guard_margin_m 0.008 m (version 2, 2026-11-06): the controller plans hand-to-hand motions this far inside '
                                'hands_penetration_max_m (its default is 0.002 m). In the version-1 episodes the landing from shoulder height '
                                'was planned at most 8 mm into the left thumb and measured 11.3 and 12.2 mm (398) and 13.6 mm (399) in '
                                'physics, 4-6 mm deeper than planned, against 1-3 mm for the HELP, YEAR and BEFORE landings; with 8 mm the '
                                'planned overlap is at most 2 mm and the physical one at most about 8 mm. The bound itself is unchanged.'),
            'handshapes': ('Right: all four examples sign a G hand, the index and the thumb extended side by side (slightly bent in 398), '
                           'the other three fingers closed. On the robot: the index straight (knuckle and middle joint at most 0.35 rad), '
                           'the middle, ring and little fingers closed as for the A hand (at least 1.05 rad), the thumb not across the '
                           'fingers (thumb.cross_m above 0.008 m, as for the A hand of HELP). Whether the thumb runs along the index (G) or '
                           'away from it (L) is not scored. Left: a flat B hand as for HELP, its thumb not scored.'),
            'base': template['threshold_provenance']['base'].replace('Both examples hold', 'All four examples hold'),
            'contact': ('All four rest the right hand on its bottom (little-finger side) on the middle of the left palm, upright, the '
                        'index and thumb pointing forward and toward the signer\'s left. As for HELP version 3: the right little-finger '
                        'side within 12 mm of the left palm\'s collider hull, never more than 10 mm into it, the right palm centre at '
                        'least 0.02 m above the left one, the thumb side up (body z at least 0.5), held at least 0.3 s (400 and 398 '
                        'rest 0.40 s, 399 0.37 s) while moving at most 0.03 m/s relative to the left palm.'),
            'landing': ('As for HELP version 3: within 2 s before the rest begins, the right palm centre was at least 0.04 m higher '
                        '(it comes down onto the palm from above); the controls come down from 20 cm above the palm, which measured '
                        '0.12 m in the HELP version 3 physical positive controls.'),
            'high_approach': ('All four come down onto the palm from at least chin height: 397 from the chin, 400 from the nose after '
                              'its loop, 398 and 399 from beside the head, above the shoulder. Within 6 s before the rest begins, the '
                              'right palm centre was at the shoulder line or above (body z at least 0), in any orientation: the '
                              'examples turn the hand on the way down, and the G1 holds it upright only from lower-chest height down. '
                              'The height is in the body frame, not above the left palm, which rests low at the side until the base '
                              'is placed. 6 s, not the examples\' 0.2 to 0.5 s: the robot moves at 4 to 8 cm per second and places '
                              'the base in between (an execution bound).'),
            'loop': ('Not scored. 400 loops once in front of the face (about 10-15 cm) before dropping; 397 to 399 swing up beside the '
                     'head and down in one arc, which encloses no closed loop. A loop measured from a standstill above the palm (the '
                     'COMPUTER version 2 rule, which keeps the approach from rest out of the enclosed area) is shown by 400 only, so no '
                     'independent example would calibrate it for the 400 contract.'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. Both hands sign; the hands skill chooses which hand '
                               'moves. The independent checker reads measured rigid-body poses only (the left hand measured as its mirror '
                               'image; hand-hand contact from the collider hulls of both hands). It requires the left B hand palm up inside the '
                               'base box and the right G hand, after being raised to at least shoulder height, coming down onto the left palm, '
                               'upright on its little-finger side, and resting there, still on it, for at least contact_hold_min_s, neither hand sinking into the body or '
                               'into the other hand, and a stable end. The pelvis is welded. Nonmanual markers and source persona are not '
                               'evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('The coding agent that wrote this contract read every source frame of 398, 399 and 400 (tiled sheets and '
                            'zoomed frames of the movement) and of 397, and wrote the readings of 398, 399 and 400 (2026-11-06); 398 and '
                            '399 are B14 queries as well as calibration examples, as is 400, this query. Thresholds come from ASL-LEX, the '
                            'readings, earlier contracts (HELP version 3) and the G1 body; no query frame was measured for a threshold. '
                            'The base, start and near-miss placements of the controls were chosen on the kinematic emulator.'),
    }
    if set(c['controls_required']) != set(CONTROLS):
        raise ValueError('controls_required must name every control')
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()
