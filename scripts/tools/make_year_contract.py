"""Write the YEAR (released variation 0) base contract: query 356 (B04), calibration 355 (outside B04), from the HELP v2 template.

ASL-LEX codes YEAR as two S hands, one circling around the other and landing on it (SymmetricalOrAlternating, circular,
contact, not repeated). All three released variation-0 clips sign that: 355 (signer 36) and the B04 queries 356 and 357
(signer 4) loop the right fist down past the left fist and land its little-finger edge on the top of the left fist, which
also moves. The contract scores the right fist passing under the left one and then landing upright on its top and resting
there. 357's contract is derived with scripts/build_wlasl_yes_clip_contract.py, also calibrated on 355.
Run from the worktree root: python -I scripts/tools/make_year_contract.py   (refuses to overwrite)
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
CONTROLS = ('positive', 'no_action', 'land_without_loop', 'loop_without_landing', 'brief_landing', 'wrong_handshape_right_b',
            'wrong_handshape_left_b', 'wrong_contact_region', 'right_hand_only')


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'year')
    template = json.loads((ROOT / 'configs/tasks/wlasl_help_humanoid_v2.json').read_text())
    many = json.loads((ROOT / 'configs/tasks/wlasl_many_humanoid_v1.json').read_text())['criteria']
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 356)), identity(*sample(manifest, 355))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    seen = reading['visible']
    if (reading['asl_lex_entry'] != 'year' or (seen.get('handshape'), seen.get('handshape_nondominant')) != ('S', 'S') or seen.get('contact') != 'hand_hand'
            or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id'])):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'year', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = 'Two S hands, neutral space, one circling the other, contact, not repeated.'
    out = ROOT / 'configs/tasks/wlasl_year_humanoid_v1.json'
    c = {
        'version': 'wlasl_year_humanoid_v1',
        'family': 'two_hand_orbit_land',
        'hands': 'two',
        'hand_contact': True,
        'form': 'year',
        'scope': ('Scoped YEAR (variation 0) components on the welded G1 torso and both arms with the mounted Sharpa hands: both S '
                  'fists, the right fist passing under the left one and then landing upright on its little-finger edge on the top of the '
                  'left fist and resting there, then a stable end. Contact between the hands is geometric (collider hulls; self-contact '
                  'is not simulated). Not complete ASL recognition, the full circle around the left fist, the left fist\'s '
                  'counter-movement, contact force, nonmanual production or source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('YEAR, in the released variation-0 form, is made with both hands as S fists (fingers closed, thumb '
                                         'across them) in front of the chest. The left fist is held with its thumb side up. The right '
                                         'fist circles around it once: down past it, under it and up again, and lands upright, its '
                                         'little-finger edge on the top of the left fist, where it rests briefly. In the independent '
                                         'same-gloss example the right fist drops from the left fist to the waist, rises to collarbone '
                                         'level and lands on the top of the left fist for about 0.4 s.'),
                                'sources': [asl_lex, {'id': 'calibration_355_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 355,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example. Not the held-out query.'}]},
        'calibration': {'clip_id': 355, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/year_v1_clip356_calibration.json',
                        'interpretation': ('Both hands of the calibration example measured on its packaged retarget (the left as its mirror '
                                           'image) where usable, otherwise its source frames: the pass under the left fist, the landing on '
                                           'its top and the hold; contact surfaces from the source frames.')},
        'criteria': {'handshape': 'S', **{k: many[k] for k in ('finger_mcp_flexion_min_rad', 'finger_pip_flexion_min_rad', 'thumb_front_min_m',
                                                                'thumb_cross_max_m', 'thumb_contact_max_m')},
                     'contact_region': 'little_side', 'base_region': 'index_side', 'contact_max_m': .012, 'above_min_m': .02,
                     'thumb_side_up_min': .5, 'contact_hold_min_s': .3, 'below_min_m': .03, 'lateral_max_m': .20, 'orbit_window_s': 15.,
                     'hands_penetration_max_m': .01, 'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03,
                     'final_hold_angular_speed_max_rad_s': .3, 'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03,
                     'max_sample_gap_s': .1},
        'control_placement': {'base': {'location': 'base_chest_center', 'orientation': 'fingers_across_palm_toward_body'},
                              'start': {'location': 'neutral_space_shoulder_height', 'orientation': 'fingers_forward_palm_contralateral'},
                              'loop': [['down', 'large'], ['down', 'large'], ['down', 'small'], ['down', 'small'], ['toward_midline', 'small'],
                                       ['away_from_midline', 'small'], ['up', 'large'], ['up', 'large'], ['up', 'large']]},
        'threshold_provenance': {
            'handshapes': 'S on both hands in all three examples: the fist and thumb bounds of the MANY contract.',
            'landing': ('All three examples land the little-finger edge (bottom) of the right fist on the top (index and thumb side) of '
                        'the left fist, the right fist thumb side up, and rest there 0.37 s (355), 0.3 s (356) and 0.4 s (357). The '
                        'right hand\'s little-finger side within 12 mm of the left index and thumb side (the upper end of the contact band '
                        'of the other contracts), never more than 10 mm into the other hand, the right palm centre at least 0.02 m above '
                        'the left one, the right thumb side up (body z at least 0.5, as for HELP version 2); held at least 0.3 s.'),
            'orbit': ('All three loop the right fist past the left fist before landing: 355 drops it to the waist and back up, 356 and 357 '
                      'take it down on the outside, under the left fist and up on the midline side; each starts with the right fist level '
                      'with or above the left one (355 on top of it, 356 raised above it, 357 wrists crossed then up beside the cheek). The '
                      'loop is scored as a pass from above to below: within 15 s before the landing (the examples loop in 0.6 to 0.83 s; '
                      'the robot steps 4 to 8 cm per second, an execution bound) the right palm centre first at least 0.02 m above the '
                      'left one and then at least 0.03 m below it, having itself come down at least 0.05 m, within 0.20 m sideways '
                      '(355\'s retarget drops the right palm 0.30 m below the left one while 0.15 to 0.19 m to its side; 356 and 357 loop '
                      '0.12 to 0.15 m wide). The full circle and its direction (front-to-back in 355, frontal in 356 and 357) are not '
                      'scored.'),
            'base_motion': 'Not scored: the left fist moves against the loop in all three examples.',
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. Both hands sign; the hands skill chooses which hand '
                               'moves. The independent checker reads measured rigid-body poses only (the left hand measured as its mirror '
                               'image; hand-hand contact from the collider hulls of both hands). It requires both S fists, the right one '
                               'passing under the left one and then landing upright on its little-finger edge on the top of the left fist '
                               'and resting there for at least contact_hold_min_s, neither hand sinking into the body or into the other hand, '
                               'and a stable end. The pelvis is welded. Nonmanual markers and source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('Coding agents read every source frame of the three released YEAR clips (355, outside B04; 356 and 357, B04 '
                            'queries) and wrote the readings; the coding agent that wrote this contract checked the frame sheet of 356. '
                            'Thresholds come from ASL-LEX, the three readings, earlier contracts and the G1 body; no query frame was '
                            'measured for a threshold. The base, start and loop of the controls were chosen on the kinematic emulator.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()
