"""Independent same-gloss calibration record for two hands changing in turn between flat and turned in (WALK, variation 0).

Reads only the contract's calibration example: its packaged G1+Sharpa retarget with both hands, when one exists, and a manual
reading of its source frames. On the retarget frames of the reading's alternation window both hands are measured, the left
one as its mirror image: the shared handshape, the flat and turned-in states, the location box and the anti-phase swaps, with
the contract's own bounds and rule. Whatever the retarget does not support comes from the source reading's state sequence.
Refuses the query and an example of another form.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from calibrate_wlasl_contact import MIN_FRACTION
from calibrate_wlasl_two_hand import frames_two_hands
from calibrate_wlasl_yes_humanoid import READINGS, sample_dir
from components_sign_humanoid_metrics import HANDSHAPES, measurements
from components_sign_humanoid_scene import build_scene

ROOT = Path(__file__).resolve().parents[1]
# Reading state words -> the contract's two states (2026-11-06: the readings use two vocabularies). 354's reading names its
# wrist flap up (palm down, fingers forward) and down (flexed, palm toward the body); 352's and 353's name the forearm
# turned out toward the front far (palm down, fingers forward) and brought in across the chest near (palm toward the chest).
# 353's left hand changes between near-high and low; in low the reading does not resolve its palm ("probably turned
# down/oblique"), so low counts as flat only as a probable state, and every status that relies on it says PROBABLE.
STATE = {'up': 'flat', 'far': 'flat', 'down': 'turned_in', 'near': 'turned_in', 'near-high': 'turned_in'}
PROBABLE_STATE = {'low': 'flat'}
# Reading handshapes -> extended fingers (the thumb is free in this family's criteria).
EXTENDED = {'B': {'index', 'middle', 'ring', 'little'}, '3': {'index', 'middle'}}
REQUIRED = {'index_middle': {'index', 'middle'}}


def contract_state(word):
    """(state, probable) for a reading state word; (None, False) for a word that names no contract state."""
    if word in STATE:
        return STATE[word], False
    if word in PROBABLE_STATE:
        return PROBABLE_STATE[word], True
    return None, False


def reading_swaps(states, allow_probable=False):
    """Swaps in a row in the reading's state sequence: consecutive states with one hand flat and the other turned in,
    reversed. Probable states count only with allow_probable."""
    def state(word):
        value, probable = contract_state(word)
        return None if probable and not allow_probable else value
    best = chain = 0
    for before, after in zip(states, states[1:]):
        b, f = [state(before[s]) for s in ('right', 'left')], [state(after[s]) for s in ('right', 'left')]
        opposite = set(b) == set(f) == {'flat', 'turned_in'} and b[0] != f[0]
        chain = chain + 1 if opposite else 0
        best = max(best, chain)
    return best


def reading_states(states):
    """Per hand: (contract states the reading shows, further states it shows only as probable)."""
    out = {}
    for side in ('right', 'left'):
        seen = [contract_state(s[side]) for s in states]
        certain = {v for v, probable in seen if v and not probable}
        out[side] = (certain, {v for v, probable in seen if v and probable} - certain)
    return out


def reading_handshape_met(handshapes, criterion):
    """Whether both hands' read handshapes extend the fingers the criterion requires (the reading's first word names it)."""
    return all(REQUIRED[criterion] <= EXTENDED.get(handshapes[s].split()[0], set()) for s in ('right', 'left'))


def states_status(seen, retarget_states):
    """The flat_and_turned_in_states status from the reading's state sequence (the retarget did not show both states)."""
    shown = reading_states(seen.get('state_sequence', []))
    both = {'flat', 'turned_in'}
    words = '; '.join(f'{k} = {v}' for k, v in seen.get('hand_states', {}).items())
    detail = (f"reading: {words}; per hand right {sorted(shown['right'][0])} + probable {sorted(shown['right'][1])}, "
              f"left {sorted(shown['left'][0])} + probable {sorted(shown['left'][1])}; retarget states right "
              f"{retarget_states['right']}, left {retarget_states['left']}")
    if all(both <= certain for certain, _ in shown.values()):
        return f'MET_BY_SOURCE_READING ({detail})'
    if all(both <= certain | probable for certain, probable in shown.values()):
        return f'PROBABLE_BY_SOURCE_READING ({detail})'
    return f'NOT_MET ({detail})'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--scene-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    contract = json.loads(a.contract.read_text())
    c = contract['criteria']
    if contract.get('family') != 'two_hand_alternate':
        raise ValueError('Use the calibration script of this contract family')
    calibration_id, query_id = contract['calibration']['sample_id'], contract['source_condition']['sample_id']
    if calibration_id == query_id:
        raise ValueError('Calibration must use an independent example, never the held-out query')
    reading_path = READINGS / f'{calibration_id}.json'
    reading = json.loads(reading_path.read_text())
    if (reading['gloss'] != contract['source_condition']['semantic_action'] or reading['sample_id'] != calibration_id
            or reading.get('asl_lex_entry') != contract['form']):
        raise ValueError('Calibration reading must be the same gloss, sample and form as the contract calibration example')
    try:
        folder = sample_dir(calibration_id)
    except FileNotFoundError:
        folder = None  # not every WLASL clip has a packaged humanoid retarget
    rows, source_frames, meta = [], [], None
    if folder is not None:
        meta = json.loads((folder / 'sample.json').read_text())
        a.scene_dir.mkdir(parents=True, exist_ok=False)
        spec = build_scene(a.scene_dir / 'initial.usda', two_hands=True)
        motion = folder / 'robot_motion.npz'
        with np.load(motion) as z:
            right, left = set(z['right_link_names'].tolist()), set(z['left_link_names'].tolist())
            links = {n: ('/World/Hand/' + n if n in right else '/World/LeftHand/' + n if n in left else n)
                     for n in [*z['g1_link_names'].tolist(), *right, *left]}
            pelvis = z['g1_positions_m'][0, z['g1_link_names'].tolist().index('pelvis')].tolist()
            source_frames = z['source_frame_indices'].tolist()
            rows = [measurements(f, {**spec, 'links': links, 'base': {'position_m': pelvis}, 'hand_hulls': None})
                    for f in frames_two_hands(z, links)]
    window = [i for i, s in enumerate(source_frames) if any(first <= s <= last for first, last in reading['bimanual_alternation_frames'])]
    seen = reading['visible']
    box = c['location_box_body_m']
    hands = lambda i: (rows[i], rows[i]['left'])
    shape = [all(HANDSHAPES[c['handshape']](h, c) for h in hands(i)) for i in window]
    inside = [all(all(lo <= v <= hi for v, (lo, hi) in zip(h['palm_center_body_m'], (box['x'], box['y'], box['z']))) for h in hands(i))
              for i in window]
    flat = lambda h: h['palm_normal_body'][2] <= -c['flat_min']
    turned = lambda h: h['palm_normal_body'][0] <= -c['turned_min']
    # The checker's phases on the retarget frames (handshape and box set aside, reported separately), and its swap rule.
    phase = [1 if flat(rows[i]) and turned(rows[i]['left']) else -1 if turned(rows[i]) and flat(rows[i]['left']) else 0 for i in window]
    states = {side: sorted({('flat' if flat(h) else 'turned_in' if turned(h) else 'between') for i in window for h in [hands(i)[k]]})
              for k, side in enumerate(('right', 'left'))}
    runs, chain, best = [], 0, 0
    for k, value in enumerate(phase):
        if value and (not runs or runs[-1][0] != value):
            runs.append([value, k])
    for (before, _), (after, _) in zip(runs, runs[1:]):
        chain = chain + 1 if before != after else 0
        best = max(best, chain)
    frac = lambda flags: float(np.mean(flags)) if flags else 0.
    note = lambda flags: f'retarget meets it in {frac(flags):.0%} of alternation frames' if flags else 'no packaged retarget frames'
    swaps_read, swaps_probable = reading_swaps(seen['state_sequence']), reading_swaps(seen['state_sequence'], allow_probable=True)
    handshape_read = f"reading: {seen['handshapes']['right']} / {seen['handshapes']['left']}; {note(shape)}"
    status = {
        f"handshape_{c['handshape']}_both": ('MET' if shape and frac(shape) >= MIN_FRACTION else
                                             f'MET_BY_SOURCE_READING ({handshape_read})'
                                             if reading_handshape_met(seen['handshapes'], c['handshape']) else f'NOT_MET ({handshape_read})'),
        'flat_and_turned_in_states': ('MET' if all({'flat', 'turned_in'} <= set(v) for v in states.values()) else states_status(seen, states)),
        'anti_phase_swaps': (f"MET (retarget: {best} swaps in a row, bound {c['swaps_min']})" if best >= c['swaps_min'] else
                             f"MET_BY_SOURCE_READING (reading: {swaps_read} swaps in a row in its state sequence, bound {c['swaps_min']}; "
                             f"retarget {best})" if swaps_read >= c['swaps_min'] else
                             f"PROBABLE_BY_SOURCE_READING (reading: {swaps_probable} swaps in a row only when its probable states "
                             f"({', '.join(f'{k} = {v}' for k, v in PROBABLE_STATE.items())}) count, {swaps_read} without; bound "
                             f"{c['swaps_min']}; retarget {best})" if swaps_probable >= c['swaps_min'] else
                             f"NOT_MET (reading: {swaps_read} swaps in a row, {swaps_probable} with probable states; bound {c['swaps_min']}; "
                             f"retarget {best})"),
        'in_front_of_the_chest': ('MET' if inside and frac(inside) >= MIN_FRACTION else
                                  f"MET_BY_SOURCE_READING (reading: {seen.get('height')}; {note(inside)})" if 'chest' in str(seen.get('height'))
                                  else 'NOT_MET'),
        'contact': f"NOT_REQUIRED (reading: contact {seen.get('contact')})",
        'final_stable_hold': 'NOT_APPLICABLE: robot execution requirement.',
    }
    record = {
        'scope': 'Independent same-gloss calibration record; not a semantic or persona validation',
        'contract_version': contract['version'], 'contract_sha256': hashlib.sha256(a.contract.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'query_sample_id': query_id, 'heldout_query_read': False,
        'calibration_sample': {k: reading[k] for k in ('sample_id', 'signer_id', 'gloss', 'variation_id', 'asl_lex_entry')},
        'retarget': ({'path': str(motion.relative_to(ROOT)), 'sha256': hashlib.sha256(motion.read_bytes()).hexdigest(),
                      'status': meta['overall_status'], 'offscreen_upper_target_frame_counts': meta['offscreen_upper_target_frame_counts'],
                      'alternation_frames': len(window), 'phases': phase, 'swaps_in_a_row': best}
                     if folder is not None else {'available': False, 'reason': 'No packaged humanoid retarget for this sample; source reading only.'}),
        'source_reading': {'path': str(reading_path.relative_to(ROOT)), 'sha256': hashlib.sha256(reading_path.read_bytes()).hexdigest(), **reading},
        'retarget_frames': [{'frame': i, 'source_frame': source_frames[i], 'right_palm_normal_body': rows[i]['palm_normal_body'],
                             'left_palm_normal_mirrored': rows[i]['left']['palm_normal_body'],
                             'right_palm_center_body_m': rows[i]['palm_center_body_m'],
                             'left_palm_center_mirrored_m': rows[i]['left']['palm_center_body_m']} for i in window],
        'criteria_status': status,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as stream:
        json.dump(record, stream, indent=1)
        stream.write('\n')
    print(json.dumps(record['criteria_status'], indent=1))


if __name__ == '__main__':
    main()
