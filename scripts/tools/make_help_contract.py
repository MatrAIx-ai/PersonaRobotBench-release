"""Write the HELP (released variation 0) base contract: query 343, calibration 344, both B04, from the WHAT template.

ASL-LEX codes HELP as an A hand resting on the non-dominant B palm (AsymmetricalDifferentHandshape, Hand / Palm, contact,
straight, repeated). Both released variation-0 clips (343, signer 36; 344, signer 4) put an A-family fist down onto the
upturned left palm at lower-chest height and hold it there: 343 lands twice, 344 swings down once from beside the head (its
source file is titled "Stamp, Help"). The contract scores that shared core: the left B hand palm up as a base, the right A
hand landing from above on its little-finger side and resting on the left palm. 343 and 344 calibrate each other's
contracts; the 344 contract is derived with scripts/build_wlasl_yes_clip_contract.py.
Version 2 (argument v2) requires the resting fist upright, thumb side up, and its controls start the fist 20 cm above the
left palm: the version-1 physical positive control (2026-10-26) landed from 3.8 cm against the 4 cm bound. Version 3
(argument v3) also requires the fist to rest, moving at most 0.03 m/s relative to the left palm: in the version-2 physical
controls a touch released at once stayed in the contact band 0.33 s and passed the 0.3 s rest.
Run from the worktree root: python -I scripts/tools/make_help_contract.py [v2|v3]   (refuses to overwrite)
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
CONTROLS = ('positive', 'no_action', 'hover_without_contact', 'brief_touch', 'wrong_handshape_right_s', 'wrong_handshape_left_5',
            'wrong_contact_region', 'right_hand_only')


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'help')
    template = json.loads((ROOT / 'configs/tasks/wlasl_what_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 343)), identity(*sample(manifest, 344))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    seen = reading['visible']
    if (reading['asl_lex_entry'] != 'help' or seen.get('handshapes') != {'right': 'A', 'left': 'B'} or not seen.get('contact_hand_hand')
            or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id'])):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'help', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('Dominant A hand, non-dominant B hand, location the non-dominant palm, contact. ASL-LEX also codes a straight, '
                      'repeated movement (the two hands rising together); neither released example rises, so the contract scores the '
                      'A hand landing and resting on the palm, which both examples show.')
    version = sys.argv[1] if sys.argv[1:] in (['v2'], ['v3']) else 'v1'
    out = ROOT / f'configs/tasks/wlasl_help_humanoid_{version}.json'
    c = {
        'version': f'wlasl_help_humanoid_{version}',
        'family': 'two_hand_rest',
        'hands': 'two',
        'hand_contact': True,
        'form': 'help',
        'scope': ('Scoped HELP (variation 0) components on the welded G1 torso and both arms with the mounted Sharpa hands: the left B '
                  'hand held palm up in front of the waist as a base, the right A hand coming down from above and resting on its '
                  'little-finger side on the left palm, then a stable end. Contact between the hands is geometric (collider hulls; '
                  'self-contact is not simulated). Not complete ASL recognition, the joint upward lift of the citation form, the base '
                  'hand\'s own motion, contact force, nonmanual production or source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('HELP, in the released variation-0 form, is made with both hands. The left hand is a flat B hand '
                                         '(fingers straight and together) held palm up in front of the lower chest, as a base. The right '
                                         'hand is an A hand (a fist with the thumb up beside it, not across the fingers) that comes down '
                                         'from above and rests its little-finger side on the middle of the left palm, and stays there '
                                         'briefly. In the independent same-gloss example the right fist swings down from beside the head '
                                         'onto the upturned left palm and rests there for about 0.7 s.'),
                                'sources': [asl_lex, {'id': 'calibration_344_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 344,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example (a B04 query of its own). Not the held-out query.'}]},
        'calibration': {'clip_id': 344, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': f'reports/wlasl_sign_smoke/help_{version}_clip343_calibration.json',
                        'interpretation': ('Handshapes, the palm-up base, the landing from above, the resting contact and its duration '
                                           'from the source frames of the calibration example (no packaged retarget exists); the base box '
                                           'follows the G1 body.')},
        'criteria': {'handshape': 'A', 'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05, 'thumb_cross_max_m': .008,
                     'handshape_base': 'B', 'finger_extension_max_rad': .35, 'finger_together_max_rad': .15,
                     'palm_up_min': .5, 'base_box_body_m': {'x': [.15, .45], 'y': [-.10, .15], 'z': [-.35, -.05]},
                     'contact_region': 'little_side', 'contact_max_m': .012, 'above_min_m': .02, 'contact_hold_min_s': .3,
                     'landing_drop_min_m': .04, 'landing_window_s': 2., 'hands_penetration_max_m': .01,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'control_placement': {'base': {'location': 'base_waist_center', 'orientation': 'fingers_forward_left_palm_up'},
                              'start': {'location': 'neutral_space_lower_chest_height', 'orientation': 'fingers_across_palm_toward_body'},
                              'base_handshape': 'B', 'handshape': 'A', 'region': 'little_side'},
        'threshold_provenance': {
            'handshapes': ('Right: both examples show an A-family fist with the thumb open (up in 343, along the top in 344\'s hold): the '
                           'fingers closed as for the A and S hands (knuckle and middle joint at least 1.05 rad), the thumb beside the '
                           'fist as for the WOMAN A hand (thumb.cross_m above 0.008 m). Left: a flat B hand, fingers straight (at most '
                           '0.35 rad) and together (neighbouring spread at most 0.15 rad) as for BED; its thumb (open in both) is not scored.'),
            'base': ('Both examples hold the left palm up across the body at lower-chest height. Palm up as for WHAT and BOWLING (normal z '
                     'at least 0.5). On the G1 a box 0.15 to 0.45 m forward, 0.10 m right to 0.15 m left of the midline and 0.05 to 0.35 m '
                     'below the shoulder line (lower chest to waist on the G1), with the 1 cm body clearance bound.'),
            'contact': ('Both examples rest the little-finger side (bottom) of the fist on the middle of the left palm. The right hand\'s '
                        'little-finger side (the little finger and its metacarpal) within 12 mm of the left palm\'s collider hull (the '
                        'upper end of the contact band of the body-contact contracts), never more than 10 mm into the other hand, with the '
                        'right palm centre at least 0.02 m above the left one; held at least 0.3 s (343 rests 0.37 s, 344 about 0.7 s).'),
            'landing': ('Both examples bring the fist down from above (343 lifts it about 9 cm between its two landings and comes from '
                        'shoulder height; 344 swings down from eye level): within 2 s before the rest begins, the right palm centre was '
                        'at least 0.04 m higher. touch_hand approaches from 5 cm out along the palm normal.'),
            'base_motion': 'Not scored: the base hand bobs in 343 and rises to meet the fist in 344.',
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. Both hands sign; the hands skill chooses which hand '
                               'moves. The independent checker reads measured rigid-body poses only (the left hand measured as its mirror '
                               'image; hand-hand contact from the collider hulls of both hands). It requires the left B hand palm up inside the '
                               'base box and the right A hand landing from above on its little-finger side on the left palm and resting '
                               'there for at least contact_hold_min_s, neither hand sinking into the body or into the other hand, and a '
                               'stable end. The pelvis is welded. Nonmanual markers and source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('Coding agents read every source frame of both released HELP clips (343, 344; both B04 queries) and wrote the '
                            'readings; the coding agent that wrote this contract checked their frame sheets. No other variation-0 example '
                            'exists, so 343 and 344 calibrate each other\'s contracts. Thresholds come from ASL-LEX, the two readings, '
                            'earlier contracts and the G1 body; no query frame was measured for a threshold. The base and start placements '
                            'of the controls were chosen on the kinematic emulator, where the arm reaches the orientations.'),
    }
    if version in ('v2', 'v3'):
        c['criteria']['thumb_side_up_min'] = .5
        c['control_placement']['start'] = {'location': 'over_base_waist_center', 'orientation': 'fingers_across_palm_toward_body'}
        c['control_placement']['wrong_region_orientation'] = 'palm_down'
        c['threshold_provenance']['upright_fist'] = (
            'Version 2. Both examples rest the fist thumb side up, little-finger edge down (343: thumb up; 344: thumb along the top): '
            'the right hand\'s thumb side (index knuckle away from the ring knuckle) must point up, body z at least 0.5, while it rests. '
            'Version 1 lacked this, and a fist landing knuckles first also brings the little finger within 12 mm of the other hand '
            '(found on the emulator while building the YEAR contract).')
        c['threshold_provenance']['landing'] += (' Version 2 keeps the 0.04 m bound; its controls start the fist 20 cm above the left '
                                                 'palm, since the version-1 positive control, starting beside it and touching down only '
                                                 'from touch_hand\'s 5 cm approach, measured 3.8 cm in physics (the contact band begins '
                                                 '8 mm above the palm).')
        c['scope'] = c['scope'].replace('resting on its little-finger side', 'resting upright on its little-finger side')
        c['execution_contract'] = c['execution_contract'].replace('landing from above on its little-finger side',
                                                                  'landing from above, upright, on its little-finger side')
        c['design_exposure'] += (' Version 2 was written after the version-1 physical controls (2026-10-26), whose positive control failed '
                                 'the landing bound; version 1 had no model episode.')
    if version == 'v3':
        c['criteria']['rest_speed_max_m_s'] = .03
        c['threshold_provenance']['rest'] = (
            'Version 3. Both examples hold the fist on the palm (343 still for 0.37 s; 344 0.7 s, both hands sinking together): '
            'during the rest the right palm centre moves at most 0.03 m/s (the final-hold speed bound) relative to the left one. In '
            'the version-2 physical controls a touch released at once stayed within the 12 mm contact band for 0.33 s, at relative '
            'speeds above 0.03 m/s except for 0.07 s, and passed the 0.3 s rest of version 2.')
        c['execution_contract'] = c['execution_contract'].replace('and resting there for at least contact_hold_min_s',
                                                                  'and resting there, still on it, for at least contact_hold_min_s')
        c['design_exposure'] += (' Version 3 was written after the version-2 physical controls (2026-10-26), whose touch-and-release '
                                 'control passed the rest; version 2 had no model episode.')
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()
