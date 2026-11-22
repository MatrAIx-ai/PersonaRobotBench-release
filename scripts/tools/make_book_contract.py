"""Write the BOOK (released variation 0) contract: query 302 (B04), calibration 301 (B13, another signer).

ASL-LEX codes BOOK (A_01_027) as two open B hands, symmetrical, in neutral space, with a curved movement, repeated, with
contact. The released variation-0 example 301 (signer 31, SignSchool) holds the hands palm to palm in front of the lower chest,
fingers up, and turns them apart about their little-finger edges, which stay together, until the palms face up: a book opened,
closed again and opened a second time. The contract scores that: both hands B, their little-finger edges in contact, closed
(each palm within 30 degrees of facing the other hand) and then open (each at least 35 degrees from it toward up), twice, each
opening from a new closed hold, in front of the trunk. The query 302 (signer 36) was not viewed.
Run from the worktree root: python -I scripts/tools/make_book_contract.py   (refuses to overwrite)
"""
import copy
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / 'scripts'))
from build_wlasl_yes_clip_contract import identity, sample, support  # noqa: E402

ASL_LEX = ROOT / 'outputs/wlasl_team/sources/asllex/signdata.csv'
ASL_LEX_SHA = '080ecc3de4b307a04dd9b2c2583c22bc623a5c731ab869d6e3905d4a3540fbd3'
FIELDS = ['Code', 'SignType.2.0', 'Handshape.2.0', 'NonDominantHandshape.2.0', 'SelectedFingers.2.0', 'Flexion.2.0', 'ThumbPosition.2.0',
          'MajorLocation.2.0', 'MinorLocation.2.0', 'Contact.2.0', 'Movement.2.0', 'RepeatedMovement.2.0']
QUERY, CALIBRATION = 302, 301
CONTROLS = ('positive', 'no_action', 'closed_only', 'single_opening', 'small_openings', 'right_hand_only')
# Chosen on the kinematic emulator (2026-11-13). Palm to palm the robot hands cannot close (the thumb bases meet 34 to 39 mm
# deep), and in front of the chest the forearms of the opening hands meet; held level at the waist, fingers forward, the hands
# turn about their little-finger edges from 20 degrees (each palm from facing the other) to 90 (palm up).
PLACEMENT = {'location': 'book_waist_center', 'orientation': 'book_closed'}
CLOSED_MAX_DEG, OPEN_MIN_DEG = 30, 35


def main():
    if hashlib.sha256(ASL_LEX.read_bytes()).hexdigest() != ASL_LEX_SHA:
        raise ValueError('ASL-LEX file differs from the recorded release')
    lex = next(r for r in csv.DictReader(ASL_LEX.open(encoding='utf-8', errors='replace')) if r['EntryID'] == 'book')
    template = json.loads((ROOT / 'configs/tasks/wlasl_before2_humanoid_v1.json').read_text())
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query, cal = identity(*sample(manifest, QUERY)), identity(*sample(manifest, CALIBRATION))
    reading = json.loads((ROOT / f"reports/wlasl_sign_smoke/source_readings/{cal['sample_id']}.json").read_text())
    seen = reading['visible']
    if (reading['asl_lex_entry'] != 'book' or not seen.get('two_handed') or not seen.get('symmetrical') or seen.get('handshape') != 'B'
            or seen.get('closed') != 'palm_to_palm' or seen.get('open') != 'palms_up' or seen.get('edges_together') != 'little_finger'
            or seen.get('openings') != 2
            or (query['semantic_action'], query['variation_id']) != (cal['semantic_action'], cal['variation_id'])
            or query['user_id'] == cal['user_id']):
        raise ValueError('Calibration example does not match the gloss, variation or form, or is the query signer')
    asl_lex = copy.deepcopy(template['semantic_definition']['sources'][0])
    asl_lex['entry'] = {'EntryID': 'book', **{k: lex[k] for k in FIELDS}}
    asl_lex['use'] = ('Two open B hands (all four fingers selected, fully open, the thumb open), symmetrical, in neutral space, a '
                      'curved movement, repeated, with contact: the hands turning apart about their touching edges like the covers '
                      'of a book, more than once.')
    out = ROOT / 'configs/tasks/wlasl_book_humanoid_v1.json'
    c = {
        'version': 'wlasl_book_humanoid_v1',
        'family': 'two_hand_book',
        'hands': 'two',
        'hand_contact': True,
        'form': 'book',
        'scope': ('Scoped BOOK (variation 0) components on the welded G1 torso and both arms with the mounted Sharpa hands: both '
                  'hands B (the four fingers extended and together), their little-finger edges in contact, turned from closed '
                  '(each palm within 30 degrees of facing the other hand) to open (each palm at least 35 degrees from facing the '
                  'other hand, toward up), twice, each opening from a new closed hold, both palm centres in front of the trunk '
                  'near the midline, then a stable end. Contact is geometric (collider hulls; the two hands do not resolve contact '
                  'physically). Not complete ASL recognition, the palms pressed together in the closed book (the robot thumb '
                  'bases keep each palm at least 20 degrees from facing the other: the closed book stays 40 degrees open), the '
                  'book held up in front of the lower chest (the G1 opens it level at the waist), which way the fingers point (the '
                  'example: up when closed, up and forward when open; the G1: forward), contact force, nonmanual production or '
                  'source-motion fidelity.'),
        'source_condition': query,
        'semantic_definition': {**{k: template['semantic_definition'][k] for k in ('protocol', 'paraphrase', 'same_text_for_every_persona_condition')},
                                'text': ('BOOK is made with both hands open and flat (B hands: the four fingers extended and '
                                         'together), like the two covers of a book: the hands are held palm to palm in front of the '
                                         'body and turn apart about their little-finger edges, which stay together, until the palms '
                                         'face up; in the released variation 0 the book is closed and opened again. In the '
                                         'independent same-gloss example the closed hands, fingers up, open in front of the lower '
                                         'chest, close again and open a second time, the open book held up as if to be read; each '
                                         'turn from closed to open takes less than 0.1 s.'),
                                'sources': [asl_lex, {'id': f'calibration_{CALIBRATION}_source_frames', 'sample_id': cal['sample_id'],
                                                      'clip_id': CALIBRATION, 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                                                      'video_sha256': reading['video_sha256'],
                                                      'use': ('Independent same-gloss, same-variation example of another signer (B13, not a '
                                                              'query of B04, B08 or B14). Not the held-out query.')}]},
        'calibration': {'clip_id': CALIBRATION, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'], 'variation_id': cal['variation_id'],
                        'report': f'reports/wlasl_sign_smoke/book_v1_clip{QUERY}_calibration.json',
                        'interpretation': ('Both hands of the calibration example measured on its packaged hand retarget (two floating '
                                           'hands, no body; the left one a mirror-image hand) in the frames the reading names: each '
                                           "hand's opening, half the book's opening (180 degrees less the angle between the two palm "
                                           'normals), and the openings counted with the checker\'s rule. The handshape, the little-'
                                           'finger edges in contact and where the book is held come from the reading of the source '
                                           'frames.')},
        'criteria': {'handshape': 'B', 'finger_extension_max_rad': .35, 'finger_together_max_rad': .15,
                     'closed_max_rad': round(math.radians(CLOSED_MAX_DEG), 4), 'open_min_rad': round(math.radians(OPEN_MIN_DEG), 4),
                     'contact_max_m': .012,
                     'location_box_body_m': {'x': [.15, .45], 'y': [-.12, .02], 'z': [-.35, -.05]},
                     'closed_hold_min_s': .08, 'open_hold_min_s': 0., 'open_within_s': 1., 'openings_min': 2,
                     'hands_penetration_max_m': .01,
                     'penetration_max_m': .01, 'final_hold_s': .5, 'final_hold_speed_max_m_s': .03, 'final_hold_angular_speed_max_rad_s': .3,
                     'base_anchor_max_error_m': .005, 'joint_limit_tolerance_rad': .03, 'max_sample_gap_s': .1},
        'control_placement': PLACEMENT,
        'threshold_provenance': {
            'handshape': ('Open B on both hands in the example (the thumbs alongside while closed, spread when open) and in ASL-LEX '
                          '(open_b, fingers imrp fully open, the thumb open). The four fingers at most 0.35 rad at the knuckle and '
                          'middle joint and spread at most 0.15 rad, the B hand of BEFORE; the thumb is not scored.'),
            'opening': ("Each hand's opening is the angle of its palm normal from facing the other hand toward up (atan2(z, y) in "
                        'the body frame; the left hand in its mirror image). On the example\'s packaged retarget (two floating hands '
                        "without a body: each hand's opening is taken as half the book's) the hands are closed at 7 to 12 degrees "
                        'in frames 9, 10 and 14 to 16, open to 35.5 degrees in frame 12 between them, and to 38 to 48 degrees in '
                        'frames 18 to 23. Closed: both openings at most 30 degrees (8 of the 10 frames of the reading\'s closed '
                        'windows on the retarget); open: both at least 35 degrees (6 of the 7 frames of its open windows), the '
                        'highest whole-degree bound under which the first, shorter opening of the example counts. The reading sees '
                        'the palms up when open; the retarget, from RGB video, does not reach 50 degrees, and the bound follows the '
                        'retarget. On the robot the thumb bases stop each hand at 20 degrees (a book 40 degrees open); the hinge '
                        'skill opens each hand to 90 degrees.'),
            'contact': ('The little-finger edges stay together while the book opens in the example (the reading), and ASL-LEX codes '
                        'contact; on its retarget the little-finger knuckles, centre to centre, are 41 to 76 mm apart in frames 9 '
                        'to 24, while the book closes and opens. hand_regions_m["little_side|little_side"] (the collider hulls of the '
                        'little fingers and their metacarpals) within 12 mm, the contact bound of every hand-contact contract, '
                        'never more than 10 mm into each other.'),
            'location': ('The example holds the book in front of the lower chest at the midline; on the G1 the forearms of the '
                         'opening hands meet there (kinematic emulator) and the book opens at the waist. Both palm centres in a box '
                         '0.15 to 0.45 m forward, from 0.12 m out to 0.02 m across the midline and 0.05 to 0.35 m below the '
                         'shoulder line (lower chest to waist on the G1, the base box of HELP).'),
            'timing': ('In the example (23.976 frames per second) the closed holds last 3 and 7 source frames (0.08 and 0.25 s) in '
                       'the reading, 5 frames each on the retarget; each turn from closed to open takes one frame (0.04 s); the '
                       'first opening is open for a single frame, the second for 6 (0.21 s). An opening: closed for at least 0.08 s, then '
                       'open in at least one measured frame (open_hold_min_s 0), beginning at most 1 s after the closed hold ends '
                       '(the hinge skill turns in 10-degree steps, a full turn in 1 s at its default pace); at least two openings, '
                       'each from a new closed hold, as in the example.'),
            'engineering': template['threshold_provenance']['engineering']},
        'execution_contract': ('Choose actions yourself; there is no trajectory playback. Both hands sign; the hands skill chooses which '
                               'hand the following actions move, and the hinge skill turns both hands together about their little-'
                               'finger edges. The independent checker reads measured rigid-body poses only (the left hand measured '
                               'as its mirror image; contact from the collider hulls of both hands). It requires, with both hands in '
                               'the B handshape, their little-finger edges within contact_max_m of each other and both palm centres '
                               'in location_box_body_m: the book closed (each palm within closed_max_rad of facing the other hand) '
                               'for at least closed_hold_min_s, then open (each palm at least open_min_rad from facing the other '
                               'hand, toward up) beginning within open_within_s, at least openings_min times, each opening from a new '
                               'closed hold; neither hand sinking into the body or into the other hand; and a stable end. The pelvis '
                               'is welded. Nonmanual markers and source persona are not evaluated.'),
        **{k: template[k] for k in ('persona', 'source_persona_status')},
        'user_history': support(manifest, query),
        **{k: template[k] for k in ('history_usage', 'excluded_policy_inputs', 'source_persona_evaluation')},
        'controls_required': {m: 'PASS' if m == 'positive' else 'FAIL' for m in CONTROLS},
        'design_exposure': (f'The coding agent that wrote this contract read every source frame of the calibration example {CALIBRATION} '
                            f'(B13, another signer), wrote its reading and measured its packaged retarget; the query {QUERY} was not '
                            'viewed. Thresholds come from ASL-LEX, the reading, the retarget, earlier contracts and the G1 body; no '
                            'query frame was measured. The pose of the book, the steps of its hinge and the controls were chosen on the '
                            'kinematic emulator. A first draft of the bounds (closed at most 35 degrees, open at least 70, open held '
                            '0.2 s), set before the retarget was measured, was dropped: on the retarget the openings of the example '
                            'reach 35.5 and 48 degrees, and its first opening is open for a single frame. There is no wrong-handshape '
                            'control: with the fingers spread (5), curled (C) or closed (S, A) the two hands meet in the closed book '
                            'or as it opens and the skills refuse; the handshape is still scored.'),
    }
    with out.open('x') as f:
        json.dump(c, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(out.relative_to(ROOT), query['sample_id'], 'support', len(c['user_history']), hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == '__main__':
    main()
