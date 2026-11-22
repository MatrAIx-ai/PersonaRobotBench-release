"""Write the SECRETARY (released variation 0) contract: query 310 (B04), calibration 309 (B13, another signer).

ASL-LEX codes SECRETARY (A_03_059) as a one-handed P hand (index and middle fingers selected) at the mouth, with contact and
no path movement: the first part of the sign only. The released variation-0 example 309 (signer 31, SignSchool, left-handed)
makes both parts: the index fingertip of a K hand touches the cheek below the outer corner of the eye, then the hand comes
down onto the open palm of the other hand, held palm up, and its index and middle fingers (an H hand, palm down) slide along
that palm and off past its fingertips, as if writing. The contract scores those two parts in that order: a right hand with
the index and middle fingers selected, its index fingertip on the right-cheek site, then its index or middle finger landing
on the left palm and moving at least 3 cm along it toward the left fingertips while the left hand stays.
The query 310 (signer 36) was not viewed.
Run from the worktree root: python -I scripts/tools/make_secretary_contract.py   (refuses to overwrite)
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
QUERY, CALIBRATION = 310, 309
CONTROLS = ('positive', 'no_action', 'site_only', 'palm_only', 'reversed_order', 'stroke_after_long_pause', 'touch_palm_without_stroke',
            'stroke_without_contact', 'stroke_across', 'wrong_site', 'wrong_handshape_1', 'right_hand_only')
# Chosen on the kinematic emulator (2026-11-12). The left B hand palm up in front of the waist, fingers forward: the only
# palm-up base the right hand reaches from above without the forearms meeting (at chest height the left arm does not reach a
# palm-up pose, or the right hand's way to it passes through the left arm). The right H hand touches the cheek site with its
# index across (as the 1 hand of DEAF does), then goes over the base with its fingers 45 degrees down, so that the tips of
# the two straight fingers are its lowest part; touch_hand lands them on the middle of the left palm and slide_hand draws
# them 8 cm forward, along the left fingers: 3 cm of it within 12 mm of the palm, whose far edge stands about 1 cm above
# the fingers, the rest about 2 cm over the fingers.
# The reversed-order control strokes 4 cm only: after 8 cm the way back up passes through the left thumb.
PLACEMENT = {'base': {'location': 'base_waist_center', 'orientation': 'palm_up'}, 'base_handshape': 'B',
             'face_start': {'location': 'neutral_space_chin_height', 'orientation': 'index_across_palm_down'},
             'site': 'cheek_right', 'point': 'index_tip',
             'start': {'location': 'over_base_waist_center', 'orientation': 'fingers_forward_down_palm_down'},
             'touch': ['left_palm', 'index_middle'], 'stroke': [['forward', 'large']], 'short_stroke': [['forward', 'small']],
             'wrong_stroke': [['away_from_midline', 'small']], 'wrong_site': 'chin', 'long_pause_s': 12.}


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'secretary')
    template = json.loads((ROOT / 'configs/tasks/wlasl_before2_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, QUERY)), identity(*sample(manifest, CALIBRATION))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    seen = reading['visible']
    if (reading['asl_lex_entry'] != 'secretary' or not seen.get('two_handed') or seen.get('handshape') != 'H' or seen.get('base_palm') != 'up'
            or not seen.get('face_contact') or seen.get('face_contact_point') != 'index fingertip' or not seen.get('palm_contact')
            or seen.get('stroke') != 'from_palm_heel_past_fingertips' or not seen.get('base_static')
            or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id'])
            or query['user_id'] == cal['user_id']):
        raise ValueError('Calibration example does not match the gloss, variation or form, or is the query signer')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'secretary', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('Index and middle fingers selected (a P hand), at the head, with contact: the first part of the sign. ASL-LEX '
                      'codes the place as the mouth and no path movement; the released variation-0 example touches the cheek and '
                      'then writes on the other palm, and the contract scores what the example shows.')
    out = ROOT / 'configs/tasks/wlasl_secretary_humanoid_v1.json'
    c = {
        'version': 'wlasl_secretary_humanoid_v1',
        'family': 'two_hand_site_palm_stroke',
        'hands': 'two',
        'hand_contact': True,
        'form': 'secretary',
        'scope': ('Scoped SECRETARY (variation 0) components on the welded G1 torso and both arms with the mounted Sharpa hands: a '
                  'right hand with the index and middle fingers selected (the ring and little fingers closed), its index fingertip '
                  'on the right-cheek site, then its index or middle finger landing on the left palm, held flat with the palm up, '
                  'and the index fingertip moving at least 3 cm along that palm toward the left fingertips, the two fingers staying '
                  'within 2.5 cm of the left hand, while the left hand stays, then a stable end. Contact is geometric (collider '
                  'hulls; neither the head nor the other hand resolves contact physically). Not complete ASL recognition, the '
                  'mouth that ASL-LEX codes as the place (the example touches the cheek), a stroke from the heel of the palm (on '
                  'the robot it starts at the middle of the palm), unbroken contact along the stroke (the Sharpa fingers lie about '
                  '1 cm below the palm), contact force, nonmanual production or source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('SECRETARY is made with the index and middle fingers selected (the ring and little fingers '
                                         'closed) and, in the released variation 0, in two parts, as if a pencil were taken from beside '
                                         'the face and used on a pad: the fingertip of the right hand touches the right cheek, then the '
                                         'hand comes down onto the open left palm, held palm up in front of the body, and its index and '
                                         'middle fingers are drawn along that palm toward the left fingertips while the left hand stays. '
                                         'In the independent same-gloss example the index fingertip rests on the cheek below the outer '
                                         'corner of the eye for about 0.2 s, the index up and the middle finger forward; about 0.2 s '
                                         'later the index and middle fingers, side by side and palm down, land on the other palm near '
                                         'its heel and slide along it and off past its fingertips, where the hands hold.'),
                                'sources': [asl_lex, {'id': f'calibration_{CALIBRATION}_source_frames', 'sample_id': cal['sample_id'],
                                                      'clip_id': CALIBRATION, 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': ('Independent same-gloss, same-variation example of another signer (B13, not a '
                                                              'query of B04, B08 or B14). The signer is left-handed: the sign is read as '
                                                              'its mirror image. Not the held-out query.')}]},
        'calibration': {'clip_id': CALIBRATION, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': f'reports/wlasl_sign_smoke/secretary_v1_clip{QUERY}_calibration.json',
                        'interpretation': ('The calibration example is left-handed: its left hand is measured as the signing hand (as its '
                                           'mirror image) and its right hand as the base. Its packaged retarget is measured in the '
                                           'frames the reading names; what the retarget does not reproduce comes from the reading of the '
                                           'source frames.')},
        'criteria': {'handshape': 'index_middle_selected', 'finger_extension_max_rad': .35, 'finger_mcp_flexion_min_rad': 1.05,
                     'finger_pip_flexion_min_rad': 1.05, 'handshape_base': 'flat', 'base_palm_up_min': .5,
                     'contact_site': 'cheek_right', 'contact_point': 'index_tip', 'contact_normal_band_m': [-.006, .012],
                     'contact_lateral_max_m': .025, 'site_contact_min_s': .1,
                     'contact_max_m': .012, 'contact_min_s': .1, 'stroke_gap_max_m': .025, 'stroke_min_m': .03, 'stroke_direction_min': .5,
                     'base_still_max_m': .03,
                     'transfer_max_s': 12., 'hands_penetration_max_m': .01,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'control_placement': PLACEMENT,
        'threshold_provenance': {
            'handshapes': ('The example holds a K at the cheek (the index up, the middle finger forward from its knuckle, the thumb '
                           'out) and an H on the palm (index and middle side by side); ASL-LEX codes a P hand, selected fingers index '
                           'and middle. All three share: the index straight (at most 0.35 rad at the knuckle and middle joint, as for '
                           'the other contracts), the middle finger straight at its middle joint (its knuckle is free), the ring and '
                           'little fingers closed (at least 1.05 rad at both joints). The thumb and the spread of the two fingers are '
                           'not scored. The base hand is open and flat in the example (B to 5): its four fingers at most 0.35 rad at '
                           'the knuckle and middle joint; their spread and the thumb are not scored.'),
            'site_contact': ('The index fingertip rests on the cheek for about 0.17 s in the example. The index_tip point within the '
                             'contact band of the site contracts on the cheek_right site (normal offset from 6 mm inside to 12 mm out, '
                             'at most 25 mm along the surface) for at least 0.1 s, with the handshape. ASL-LEX codes the mouth; the '
                             'example touches the cheek at eye-corner height, the side where a pencil is kept, and the contract scores '
                             'the cheek.'),
            'base_palm': ('The example holds the base palm up and a little toward the midline; on its packaged retarget the palm '
                          'normal lies 55 to 59 degrees from straight up. The left palm normal within 60 degrees of straight up (z at '
                          'least 0.5, the bound of the base palm of WHAT). Where the base hand is held and which way its fingers '
                          'point are not scored (the example: chest height, fingers forward and outward; the G1 reaches a palm-up '
                          'base from above only in front of the waist).'),
            'palm_contact': ('The index and middle fingers lie on the base palm in the example. The right index or middle finger within '
                             '12 mm of the left palm\'s or fingers\' collider hulls (index_middle_gap_m; the contact band of the other '
                             'hand-contact contracts), never more than 10 mm into them, for at least 0.1 s: the landing. The closed '
                             'ring and little fingers do not count: under a level H hand they are the lowest part.'),
            'stroke': ('The example slides from near the heel of the base palm along it and off past the fingertips (its length is not '
                       'measurable in the frontal view). From the landing the index fingertip moves at least 0.03 m along the palm '
                       '(its displacement since the landing began, less that of the left palm centre; 0.03 m is the stroke bound of '
                       'WHAT), within 60 degrees of the direction of the left fingers (cosine at least 0.5; the reading: forward and '
                       'outward along the base fingers; the packaged retarget, which does not reproduce the handshapes, runs about '
                       '40 degrees from them), while the left palm centre stays within 0.03 m, the bound of WHAT, and moves less '
                       'than the fingertip. During the stroke the two fingers must stay within 25 mm of the left palm or fingers, '
                       'not within the 12 mm of the landing: the Sharpa fingers lie about 1 cm below the palm, whose plane the slide '
                       'keeps (touch_hand lands at the middle of the palm, 3 cm from its far edge), and in physics the moving arm '
                       'rode up to 20 mm from the palm in mid-stroke and came back (two controls of 2026-11-12, whose stroke the '
                       'first version of this bound, 12 mm throughout, split in two).'),
            'order': ('The example goes from the cheek to the palm in about 0.2 s. The landing of the stroke must begin after a '
                      'site contact has ended, at most 12 s later: on the robot the release, the placement over the base and the '
                      'approach take about 3.6 s (kinematic emulator), and the bound allows about three times that, so that the two '
                      'parts are one sign.'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. Both hands sign; the hands skill chooses which hand '
                               'moves, and touch, release, touch_hand, slide_hand and release_hand always move the right hand. The '
                               'independent checker reads measured rigid-body poses only (the left hand measured as its mirror image; '
                               'contact from the collider hulls of the head and of both hands). It requires, with the right index and '
                               'middle fingers selected: the index fingertip on the cheek_right site for at least site_contact_min_s; '
                               'then, beginning at most transfer_max_s later, the right index or middle finger landing on the left '
                               'palm or fingers (within contact_max_m for at least contact_min_s), the left hand flat with its palm '
                               'up, and from that landing the index fingertip moving at least stroke_min_m along the palm, toward the '
                               'left fingertips, the two fingers staying within stroke_gap_max_m of the left hand, while the left hand '
                               'stays within base_still_max_m; neither hand sinking into the body or into the other hand; and a stable '
                               'end. The pelvis is welded. Nonmanual markers and source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': (f'The coding agent that wrote this contract read every source frame of the calibration example {CALIBRATION} '
                            f'(B13, another signer) and wrote its reading; the query {QUERY} was not viewed. Thresholds come from ASL-LEX, '
                            'the reading, earlier contracts and the G1 body; no query frame was measured. The base, the places, the touch '
                            'and the stroke of the controls were chosen on the kinematic emulator.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()
