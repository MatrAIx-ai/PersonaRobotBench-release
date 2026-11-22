"""Write the WALK (released variation 0) base contract: query 352 (B04), calibration 354 (outside B04), from the YEAR template.

ASL-LEX codes WALK as two open-B hands, symmetrical or alternating, neutral space, repeated, no contact. The three released
variation-0 clips alternate the hands in anti-phase, each hand changing between palm down with the fingers forward and palm
toward the body: 354 (signer 36) flaps open-B hands at the wrists in front of the lower chest, three swaps; 352 and 353 (signer
39, B04 queries) bring each forearm in across the chest and turn it out toward the front, with open-B hands in 352 (one
excursion of the right hand) and 3 hands in 353 (two swaps). The contract scores what the three share: the two hands in turn
flat and turned in, index and middle extended. 353's contract is derived with scripts/build_wlasl_yes_clip_contract.py, also
calibrated on 354 (another signer).
Run from the worktree root: python -I scripts/tools/make_walk_contract.py   (refuses to overwrite)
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
CONTROLS = ('positive', 'no_action', 'in_phase', 'one_hand_only', 'single_swap', 'wrong_handshape_s', 'wrong_location')


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'walk')
    template = json.loads((ROOT / 'configs/tasks/wlasl_year_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 352)), identity(*sample(manifest, 354))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    seen = reading['visible']
    if (reading['asl_lex_entry'] != 'walk' or not (seen.get('alternating') and seen.get('anti_phase')) or seen.get('contact') is not False
            or not all(seen['handshapes'][h].startswith('B') for h in ('right', 'left'))
            or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id'])):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'walk', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = 'Two open-B hands, symmetrical or alternating, neutral space, repeated, no contact.'
    out = ROOT / 'configs/tasks/wlasl_walk_humanoid_v1.json'
    c = {
        'version': 'wlasl_walk_humanoid_v1',
        'family': 'two_hand_alternate',
        'hands': 'two',
        'form': 'walk',
        'scope': ('Scoped WALK (variation 0) components on the welded G1 torso and both arms with the mounted Sharpa hands: both hands '
                  'in front of the chest with the index and middle fingers extended, changing in turn between flat (palm down) and '
                  'turned in (palm toward the body), one in each state, swapping at least twice in a row, then a stable end. Not '
                  'complete ASL recognition, how each hand changes state (a wrist flap or a forearm swing), the ring and little '
                  'fingers, nonmanual production or source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('WALK, in the released variation-0 form, is made with both hands in front of the chest, the index '
                                         'and middle fingers extended. The hands alternate like feet: while one is flat (palm down, '
                                         'fingers forward) the other is turned in toward the body (flexed down at the wrist, or with the '
                                         'forearm brought in across the chest), then they swap, at least twice. The hands do not touch. '
                                         'The released examples use open B hands (fingers extended and together) or 3 hands (thumb, index '
                                         'and middle extended). In the independent same-gloss example two open B hands flap alternately '
                                         'at the wrists in front of the lower chest, three swaps.'),
                                'sources': [asl_lex, {'id': 'calibration_354_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 354,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example (outside B04). Not the held-out query.'}]},
        'calibration': {'clip_id': 354, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/walk_v1_clip352_calibration.json',
                        'interpretation': ('Both hands of the calibration example measured on its packaged retarget (the left as its mirror '
                                           'image) in the reading\'s alternation window where usable, otherwise its source frames: the two '
                                           'hand states, the anti-phase swaps and the handshape.')},
        'criteria': {'handshape': 'index_middle', 'finger_extension_max_rad': .35, 'flat_min': .85, 'turned_min': .6,
                     'location_box_body_m': {'x': [.10, .45], 'y': [-.30, .10], 'z': [-.30, .05]},
                     'state_min_s': .05, 'swap_gap_max_s': 2., 'swaps_min': 2,
                     'hands_gap_min_m': .02, 'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03,
                     'final_hold_angular_speed_max_rad_s': .3, 'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03,
                     'max_sample_gap_s': .1},
        'control_placement': {'start': {'location': 'neutral_space_lower_chest_side', 'orientation': 'palm_down_tilted'},
                              'steps': ['positive_large', 'negative_large', 'positive_large', 'negative_large'],
                              'wrong_location': 'neutral_space_waist_height'},
        'threshold_provenance': {
            'handshape': ('352 and 354 sign open B hands (fingers extended and together, thumb extended), 353 3 hands (thumb, index and '
                          'middle extended, ring and little bent). Required is what they share: the index and middle extended on both '
                          'hands, within the 0.35 rad extension bound of the earlier B and 5 hands; the other fingers and the thumb are free.'),
            'states': ('In all three each hand changes between palm down with the fingers forward and palm toward the body: 354 by '
                       'flexing at the wrist (the hand axis 40 to 65 degrees from horizontal when flexed), 352 and 353 by bringing the '
                       'forearm in across the chest (palm toward the chest, fingers toward the midline) and turning it out toward the '
                       'front (palm down, fingers forward). Flat: the palm normal within 32 degrees of straight down (z at most -0.85). '
                       'Turned in: the palm normal at least 37 degrees toward the body (x at most -0.6), below 354\'s 40-degree flex.'),
            'alternation': ('Anti-phase in all three, one hand flat while the other is turned in, then the reverse: 354 swaps three '
                            'times, 353 twice, 352 shows one excursion of the right hand (two state changes at most). At least two '
                            'swaps in a row (one cycle of each hand); each phase held at least 0.05 s (354\'s states last 2 to 7 frames at '
                            '30 fps); the next phase beginning within 2 s (the examples swap about every 0.23 s; the robot\'s wrist nods '
                            'take about 0.6 s each, an execution bound).'),
            'location': ('In front of the chest: the lower chest at about elbow height (354), the upper and mid chest (352, 353), each '
                         'hand on its own side or up to about 8 cm past the midline (the left hand of 352 and 353). Per hand, mirrored: '
                         '0.10 to 0.45 m forward of the shoulders, from 0.30 m to its own side to 0.10 m past the midline, 0.30 m below '
                         'to 0.05 m above the shoulder line.'),
            'contact': 'Not scored: none in 352 and 354; in 353 the fingertips may meet at the end, not determinable from the frontal view.',
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. Both hands sign; the hands skill chooses which hand '
                               'moves. The independent checker reads measured rigid-body poses only (the left hand measured as its mirror '
                               'image). It requires both hands in front of the chest with the index and middle extended, changing in turn '
                               'between flat and turned in, one in each state, at least swaps_min swaps in a row, neither hand sinking into '
                               'the body nor the hands meeting, and a stable end. The pelvis is welded. Nonmanual markers and source persona '
                               'are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('Coding agents read every source frame of the three released variation-0 WALK clips (352 and 353, B04 '
                            'queries; 354, outside B04) and wrote the readings; the readings of 352 and 353 were corrected after a '
                            'frame-by-frame re-read. Thresholds come from ASL-LEX, the three readings, earlier contracts and the G1 wrist '
                            'range; no query frame was measured for a threshold. The start and the wrist steps of the controls were chosen '
                            'on the kinematic emulator.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()
