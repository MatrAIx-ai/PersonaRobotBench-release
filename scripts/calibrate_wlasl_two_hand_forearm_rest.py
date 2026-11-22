"""Independent same-gloss calibration record for a hand coming down onto the top of the other forearm, held across the body,
and resting there (TABLE, variation 0).

Reads only the contract's calibration example: its packaged G1+Sharpa retarget with both hands, when one exists, and a manual
reading of its source frames. On the retarget frames of the reading's contact window, with the contract's own bounds: the left
forearm held level across the body, the right palm down, the right palm centre above the forearm axis and along it (not over
the wrist or the hand), and the landing (the right palm centre higher before the contact window). The contact itself (the
retarget carries no collider hulls), the handshape and the hold come from the source reading, the hold from its longest run
of contact frames (inclusive) at the video's frame rate, read with ffprobe from the video whose sha256 the reading records.
Refuses the query and an example of another form.
"""
import argparse
import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np

from calibrate_wlasl_contact import MIN_FRACTION
from calibrate_wlasl_two_hand import frames_two_hands
from calibrate_wlasl_yes_humanoid import READINGS, sample_dir
from components_sign_humanoid_metrics import HANDSHAPES, _along_forearm, _forearm_across, measurements
from components_sign_humanoid_scene import build_scene

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ROOT / 'data/raw/wlasl/videos'


def frame_rate(reading):
    """The source video's frame rate (frames per second), after checking the video is the one the reading was made from."""
    video = VIDEOS / f"{reading['sample_id']}.mp4"
    if hashlib.sha256(video.read_bytes()).hexdigest() != reading['video_sha256']:
        raise ValueError(f'{video} is not the video the reading records')
    rate = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=r_frame_rate',
                           '-of', 'csv=p=0', str(video)], check=True, capture_output=True, text=True).stdout.strip()
    return float(Fraction(rate)), rate, str(video.relative_to(ROOT))


def longest_hold_s(contact_frames, fps):
    """The longest run of contact frames, counted inclusively, in seconds."""
    return max(((last - first + 1) / fps for first, last in contact_frames), default=0.)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--scene-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    contract = json.loads(a.contract.read_text())
    c = contract['criteria']
    if contract.get('family') != 'two_hand_forearm_rest':
        raise ValueError('Use the calibration script of this contract family')
    calibration_id, query_id = contract['calibration']['sample_id'], contract['source_condition']['sample_id']
    if calibration_id == query_id:
        raise ValueError('Calibration must use an independent example, never the held-out query')
    reading_path = READINGS / f'{calibration_id}.json'
    reading = json.loads(reading_path.read_text())
    if (reading['gloss'] != contract['source_condition']['semantic_action'] or reading['sample_id'] != calibration_id
            or reading.get('asl_lex_entry') != contract['form']):
        raise ValueError('Calibration reading must be the same gloss, sample and form as the contract calibration example')
    fps, rate, video = frame_rate(reading)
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
            # Hand-forearm contact needs every collider body in the retarget; it is read from the source frames instead.
            measured = {**spec, 'links': links, 'base': {'position_m': pelvis}, 'hand_hulls': None}
            rows = [measurements(f, measured) for f in frames_two_hands(z, links)]
    landed = [i for i, s in enumerate(source_frames) if any(first <= s <= last for first, last in reading['contact_frames'])]

    def on_forearm(r):
        along, length, height, _ = _along_forearm(r)
        return bool(height >= c['above_axis_min_m'] and c['along_min_fraction'] * length <= along <= length + c['forearm_margin_m'])

    across = [_forearm_across(rows[i], c) for i in landed]
    palm_down = [rows[i]['palm_normal_body'][2] <= -c['palm_down_min'] for i in landed]
    over = [on_forearm(rows[i]) for i in landed]
    shape = [HANDSHAPES[c['handshape']](rows[i], c) for i in landed]
    # The landing as the checker measures it: the highest right palm centre within landing_window_s before the first contact
    # frame, above where the contact begins (source frames converted at the video's frame rate).
    drop = None
    if landed:
        first = landed[0]
        before = [i for i in range(first) if (source_frames[first] - source_frames[i]) / fps <= c['landing_window_s'] + 1e-9]
        drop = max((rows[i]['palm_center_body_m'][2] for i in before), default=-np.inf) - rows[first]['palm_center_body_m'][2]
    seen, said = reading['visible'], reading.get('observations', {})
    hold = longest_hold_s(reading['contact_frames'], fps)
    frac = lambda flags: float(np.mean(flags)) if flags else 0.
    note = lambda flags: f'retarget meets it in {frac(flags):.0%} of contact-window frames' if flags else 'no packaged retarget frames'
    by_reading = lambda ok, text: f'MET_BY_SOURCE_READING ({text})' if ok else f'NOT_MET ({text})'
    status = {
        f"right_handshape_{c['handshape']}": ('MET' if shape and frac(shape) >= MIN_FRACTION else
                                              by_reading(seen.get('handshape') == c['handshape'],
                                                         f"reading: {seen.get('handshape')}; {said.get('handshape')}; {note(shape)}")),
        'left_forearm_across_level': ('MET' if across and frac(across) >= MIN_FRACTION else
                                      by_reading(seen.get('nondominant_forearm_horizontal') is True,
                                                 f"reading: {said.get('location')}; {note(across)}")),
        'right_palm_down': ('MET' if palm_down and frac(palm_down) >= MIN_FRACTION else
                            by_reading(seen.get('palm_down') is True, f"reading: palm {reading.get('palm_direction')}; {note(palm_down)}")),
        'right_palm_over_the_forearm': ('MET' if over and frac(over) >= MIN_FRACTION else
                                        by_reading(seen.get('site') == 'left_forearm_back',
                                                   f"reading: site {seen.get('site')}; {said.get('location')}; {note(over)}")),
        'contact_on_the_forearm': by_reading(seen.get('site') == 'left_forearm_back' and seen.get('contact_point') == 'palm'
                                             and seen.get('contacts', 0) >= c['rests_min'],
                                             f"reading: {seen.get('contact_point')} on {seen.get('site')}, {seen.get('contacts')} contact(s), "
                                             f"frames {reading['contact_frames']}"),
        'landing_from_above': ('MET' if drop is not None and drop >= c['landing_drop_min_m'] else
                               by_reading(any(w in str(said.get('movement')) for w in ('comes down onto', 'lowers')),
                                          f"reading: {said.get('movement')}; retarget drop "
                                          f"{'none' if drop is None else round(float(drop), 3)} m, bound {c['landing_drop_min_m']} m")),
        'contact_hold': by_reading(hold >= c['contact_hold_min_s'] - 1e-9,
                                   f"longest contact run {hold:.2f} s ({rate} fps, frames inclusive), bound {c['contact_hold_min_s']} s"),
        'number_of_taps': f"NOT_SCORED (reading: {seen.get('contacts')} contact(s); the contract requires {c['rests_min']} rest)",
        'final_stable_hold': 'NOT_APPLICABLE: robot execution requirement.',
    }
    record = {
        'scope': 'Independent same-gloss calibration record; not a semantic or persona validation',
        'contract_version': contract['version'], 'contract_sha256': hashlib.sha256(a.contract.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'query_sample_id': query_id, 'heldout_query_read': False,
        'calibration_sample': {k: reading[k] for k in ('sample_id', 'signer_id', 'gloss', 'variation_id', 'asl_lex_entry')},
        'video_frame_rate': {'video': video, 'r_frame_rate': rate, 'fps': fps},
        'retarget': ({'path': str(motion.relative_to(ROOT)), 'sha256': hashlib.sha256(motion.read_bytes()).hexdigest(),
                      'status': meta['overall_status'], 'offscreen_upper_target_frame_counts': meta['offscreen_upper_target_frame_counts'],
                      'contact_frames': len(landed), 'landing_drop_m': None if drop is None else float(drop)}
                     if folder is not None else {'available': False, 'reason': 'No packaged humanoid retarget for this sample; source reading only.'}),
        'source_reading': {'path': str(reading_path.relative_to(ROOT)), 'sha256': hashlib.sha256(reading_path.read_bytes()).hexdigest(), **reading},
        'retarget_frames': [{'frame': i, 'source_frame': source_frames[i], 'right_palm_center_body_m': rows[i]['palm_center_body_m'],
                             'right_palm_normal_body': rows[i]['palm_normal_body'], 'left_forearm_body_m': rows[i]['left_forearm_body_m']}
                            for i in landed],
        'criteria_status': status,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as stream:
        json.dump(record, stream, indent=1)
        stream.write('\n')
    print(json.dumps(record['criteria_status'], indent=1))


if __name__ == '__main__':
    main()
