"""Write the WHAT (released variation 0, ASL-LEX what_2) contract: query 379 (B14), calibration 378 (outside B14).

ASL-LEX codes this WHAT (D_02_094) as a dominant 1 hand on a non-dominant B palm, with contact and a straight movement, not
repeated. The released variation-0 examples are 378 (signer 39, SignSchool) and the query 379 (signer 4, SignSchool); 380 and
381 are variation 1 (two palm-up 5 hands, wlasl_what_humanoid_v1). In 378 the right index comes down onto the left B palm, held
upright with the palm toward the right, and brushes straight down across it while the left hand stays. The contract scores
that: a 1 hand and a B hand, the right fingers on the left palm, the right hand moving at least 3 cm straight down along it
while the left hand stays. The name what2 follows the ASL-LEX entry.
Run from the worktree root: python -I scripts/tools/make_what2_contract.py   (refuses to overwrite)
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
CONTROLS = ('positive', 'no_action', 'touch_only', 'stroke_without_contact', 'stroke_up', 'base_slides_instead',
            'wrong_handshape_right_S', 'wrong_handshape_left_S', 'right_hand_only')
# Chosen on the kinematic emulator (2026-11-07): the left B hand upright in front of the chest, palm toward the right; the right
# 1 hand at shoulder height on its own side, the index across toward it; touch_hand on the middle of the left palm, then
# slide_hand down 4 cm (from the left fingers the stroke runs into the palm, which stands out from them by about 1.4 cm).
PLACEMENT = {'base': {'location': 'neutral_space_chest_height', 'orientation': 'palm_contralateral'},
             'start': {'location': 'neutral_space_shoulder_height', 'orientation': 'fingers_across_palm_down'},
             'touch': ['left_palm', 'fingers'], 'stroke': [['down', 'small']], 'wrong_stroke': [['up', 'small']]}


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'what_2')
    template = json.loads((ROOT / 'configs/tasks/wlasl_before2_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 379)), identity(*sample(manifest, 378))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    seen = reading['visible']
    if (reading['asl_lex_entry'] != 'what_2' or seen.get('handshapes') != {'right': '1', 'left': 'B'} or not seen.get('contact_hand_hand')
            or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id'])):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'what_2', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('Dominant 1 hand, non-dominant B hand, location the non-dominant palm, contact, a straight movement, not repeated; '
                      'the released variation-0 calibration example signs this form.')
    out = ROOT / 'configs/tasks/wlasl_what2_humanoid_v1.json'
    c = {
        'version': 'wlasl_what2_humanoid_v1',
        'family': 'two_hand_palm_stroke',
        'hands': 'two',
        'hand_contact': True,
        'form': 'what_2',
        'scope': ('Scoped WHAT (variation 0, ASL-LEX what_2) components on the welded G1 torso and both arms with the mounted Sharpa '
                  'hands: a right 1 hand and a left B hand held upright with the palm toward the right, the right fingers on the left '
                  'palm, the right hand moving at least 3 cm straight down along it while the left hand stays, then a stable end. '
                  'Contact between the hands is geometric (collider hulls; self-contact is not simulated). Not complete ASL '
                  'recognition, where on the palm the stroke starts, contact force, nonmanual production or source-motion fidelity. '
                  '(Variation 1, two palm-up 5 hands, is wlasl_what_humanoid_v1.)'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('WHAT, in the released variation 0, is made with a 1 hand (the index straight, the other fingers '
                                         'closed) on the right and a flat B hand on the left, held in front of the chest with its palm '
                                         'toward the right. The right index comes down onto the left palm and brushes straight down '
                                         'across it while the left hand stays. In the independent same-gloss example the right index '
                                         'comes down from upper-chest height and brushes down the left palm, from its fingers to its '
                                         'heel, in about 0.1 s, and goes on down while the left hand stays.'),
                                'sources': [asl_lex, {'id': 'calibration_378_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 378,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example (outside B14). Not the held-out query.'}]},
        'calibration': {'clip_id': 378, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/what2_v1_clip379_calibration.json',
                        'interpretation': ('The calibration example has no packaged retarget: its source frames give the handshapes, the '
                                           'left palm toward the right, the index on the palm and the stroke down while the left hand stays.')},
        'criteria': {'handshape': '1', 'index_extension_max_rad': .35, 'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05,
                     'handshape_base': 'B', 'finger_extension_max_rad': .35, 'finger_together_max_rad': .15, 'base_palm_side_min': .5,
                     'contact_region': 'fingers', 'base_regions': ['palm', 'fingers'], 'contact_max_m': .012, 'contact_min_s': .1,
                     'stroke_min_m': .03, 'stroke_direction_body': [0., 0., -1.], 'stroke_direction_min': .8, 'base_still_max_m': .03,
                     'hands_penetration_max_m': .01,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'control_placement': PLACEMENT,
        'threshold_provenance': {
            'handshapes': ('Right 1 hand in the example (index straight, the others closed): the index at most 0.35 rad at the knuckle and '
                           'middle joint, the others at least 1.05 rad, as for DEAF and WHO. Left a flat B (fingers straight and together, '
                           'as for BED and HELP: at most 0.35 rad, neighbouring spread at most 0.15 rad).'),
            'base_palm': ('The example holds the left palm toward the right (toward the right hand), fingers toward the signer\'s right: '
                          'the left palm normal at most -0.5 along the body y axis (within 60 degrees of straight toward the right). The '
                          'fingers\' direction is not scored; the controls hold the left hand upright. No physical control turns the left '
                          'palm another way: on the robot a left palm facing forward or toward the body blocks the right hand\'s way to '
                          'it (refused, 11.6 to 19 mm, kinematic emulator 2026-11-07), and a palm up or down leaves no downward stroke '
                          'along it; the CPU tests check this criterion on synthetic measurements.'),
            'contact': ('The right index lies on the left palm for about 0.1 s while it moves: the right fingers within 12 mm of the left '
                        'palm\'s or fingers\' collider hulls (the contact band of the other hand-contact contracts), never more than 10 mm '
                        'into them, for at least 0.1 s.'),
            'stroke': ('The example brushes down the length of the palm (about 10 cm) in about 0.1 s and goes on down. Within one contact '
                       'the right palm centre at least 0.03 m from where it was when the contact began, its displacement within about 37 '
                       'degrees of straight down (cosine at least 0.8), while the left palm centre stays within 0.03 m (the example\'s left '
                       'hand drifts about 2 cm by the reading). 0.03 m is about the lower half of the G1 palm: on the robot the stroke '
                       'starts at the middle of the palm, which stands out from the fingers.'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. Both hands sign; the hands skill chooses which hand '
                               'moves. The independent checker reads measured rigid-body poses only (the left hand measured as its mirror '
                               'image; hand-hand contact from the collider hulls of both hands). It requires a right 1 hand and a left B '
                               'hand with its palm toward the right, the right fingers on the left palm or fingers for at least '
                               'contact_min_s, during which the right hand moves at least stroke_min_m straight down (along '
                               'stroke_direction_body) while the left hand stays within base_still_max_m, neither hand sinking into the body '
                               'or into the other hand, and a stable end. The pelvis is welded. Nonmanual markers and source persona are not '
                               'evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('The coding agent that wrote this contract read every source frame of the calibration example 378 (outside B14) '
                            'and wrote its reading; the query 379 was not viewed. Thresholds come from ASL-LEX, the reading, earlier contracts '
                            'and the G1 body; no query frame was measured. The base, start, touch and stroke of the controls were chosen on '
                            'the kinematic emulator.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()
