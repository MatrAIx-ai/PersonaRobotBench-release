"""Write the COMPUTER (released variation 2) base contract, version 2: query 319, calibration 320, both B04, from the FINISH template.

ASL-LEX codes COMPUTER as two open-8 hands circling in neutral space. The two released variation-2 clips (319, 320;
both signer 4) sign it with one C hand beside the dominant side of the head at eye level, making small circles; the
contract scores that one-handed form. 319 and 320 calibrate each other's contracts; the 320 contract is derived with
scripts/build_wlasl_yes_clip_contract.py. Version 2 counts the loops from the first standstill inside the box; version 1
(commit 5af4f14c9) counted from the first frame in the box and its results stand in reports/wlasl_sign_smoke/computer_v1.md.
Run from the worktree root: python -I scripts/tools/make_computer_contract.py   (refuses to overwrite)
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
CONTROLS = ('positive', 'no_action', 'static_in_place', 'half_loop', 'line_only', 'wrong_plane', 'wrong_handshape_5', 'wrong_handshape_s',
            'wrong_location')


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'computer')
    template = json.loads((ROOT / 'configs/tasks/wlasl_finish_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, 319)), identity(*sample(manifest, 320))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    if reading['asl_lex_entry'] != 'computer' or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id']):
        raise ValueError('Calibration example does not match the gloss, variation or form')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'computer', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('Circular movement, repeated, neutral space, no contact. ASL-LEX codes two open-8 hands; both released variation-2 '
                      'examples use one C hand beside the head, so the contract scores that form (handshape and location from the examples).')
    out = ROOT / 'configs/tasks/wlasl_computer_humanoid_v2.json'
    c = {
        'version': 'wlasl_computer_humanoid_v2',
        'family': 'location_circle',
        'form': 'computer',
        'scope': ('Scoped COMPUTER (one-handed variation 2) components on the welded G1 torso and right arm with the mounted Sharpa '
                  'hand: a C hand held beside the dominant side of the head at eye level, clear of it, tracing small circles there, '
                  'with a stable end in place. Not complete ASL recognition, the two-handed citation form, nonmanual production or '
                  'source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('COMPUTER, in the released one-handed variation, is made with the dominant right hand. Handshape '
                                         'C: the four fingers together and curved, the thumb open, as if holding a cup. The hand is held '
                                         'beside the dominant side of the head at eye level, not touching it, and makes small circles '
                                         'there, more than once. In the independent same-gloss example the C hand circles beside the '
                                         'head about four times with the forearm vertical.'),
                                'sources': [asl_lex, {'id': 'calibration_320_source_frames', 'sample_id': cal['sample_id'], 'clip_id': 320,
                                                      'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': 'Independent same-gloss, same-variation example (a B04 query of its own). Not the held-out query.'}]},
        'calibration': {'clip_id': 320, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': 'reports/wlasl_sign_smoke/computer_v2_clip319_calibration.json',
                        'interpretation': ('Handshape, one-handedness, the place beside the head and the repeated circling from the '
                                           'source frames of the calibration example, checked against its retarget where usable; the '
                                           'location box follows the G1 body.')},
        'criteria': {'handshape': 'C', 'finger_extension_max_rad': .35, 'finger_mcp_flexion_min_rad': 1.05, 'finger_pip_flexion_min_rad': 1.05,
                     'finger_together_max_rad': .15, 'thumb_extension_min_m': .07,
                     'location_box_body_m': {'x': [0., .25], 'y': [-.30, -.10], 'z': [.06, .26]}, 'no_contact_clearance_min_m': .01,
                     'circle_plane': 'yz', 'circle_radius_min_m': .02, 'circles_min': 2, 'circle_run_min_s': .5,
                     'circle_start_speed_max_m_s': .03, 'circle_start_still_s': .2,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'control_placement': {'location': 'beside_head_eye', 'orientation': 'palm_contralateral', 'wrong_location': 'neutral_space_chest_height'},
        'threshold_provenance': {
            'handshape': ('The examples show a C hand: fingers together and curved, thumb open. Curved as for the BOWLING curved 5 (each '
                          'finger between 0.35 and 1.05 rad at the knuckle and the middle joint), together as for B and H (neighbouring '
                          'fingers at most 0.15 rad apart), thumb out at least 0.07 m as for the 5 hand.'),
            'location': ('Both examples hold the hand beside the dominant side of the head at eye level with no contact; on the G1 a box '
                         'from the face plane to 0.25 m forward, 0.10 to 0.30 m to the dominant side, 0.06 to 0.26 m above the shoulder '
                         'line, with the 1 cm body clearance of the other contracts.'),
            'circle': ('ASL-LEX Movement Circular, RepeatedMovement 1; 319 circles about three times, 320 about four. Two loops are '
                       'required. A loop is the enclosed area of the palm path in the frontal plane over the area of a 2 cm circle: the '
                       'robot traces a loop with four 4 cm steps (16 cm2, 1.27 reference loops), so two such loops give 2.5 and one gives '
                       '1.3; moving along a line encloses nothing. The handshape and the box must hold for at least 0.5 s, and the hand '
                       'must end there. Version 2 counts the loops from the first standstill inside the box (the palm at most 0.03 m/s, the '
                       'final-hold bound, for 0.2 s, six samples at 30 Hz): in version 1 the run began while the placement was still '
                       'travelling and the approach path added area, so a still hand measured 0.55 reference loops, a line 0.99 and a '
                       'half loop 1.23 against 2.10 for two scripted loops (computer_v1.md).'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. The independent checker reads measured rigid-body '
                               'poses only. It requires handshape C held beside the dominant side of the head at eye level, clear of the '
                               'body, while the palm centre traces at least circles_min loops in the frontal plane, and the hand must still '
                               'be there with the handshape at the end. Hold the hand still briefly after placing it: the loops are '
                               'counted from that standstill, and the approach into the box counts for nothing. The hand must not sink into the body and the episode must end with '
                               'a stable hand. The pelvis is welded. Nonmanual markers and source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': ('The coding agent viewed source frames of all four released COMPUTER clips (313, 317, 319, 320; all signer 4) to '
                            'sort their three variations; 319 and 320 calibrate each other\'s contracts, since no other variation-2 '
                            'example exists. Thresholds come from ASL-LEX, the two readings, earlier contracts, the move skill\'s step and '
                            'the G1 body; no query frame was measured for a threshold. Version 2 was written after the version-1 physical controls and '
                            'model episodes (2026-10-21) showed the approach-path noise floor; the version-1 results stand in computer_v1.md and '
                            'version 2 runs its own controls and episodes.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()
