"""Measure the same wrist features on a simulated G1 episode as on released recordings.

Reads saved measured link poses only (trace.json, verification.json), never commanded targets. The body
frame and shoulder-width scaling match v2d_source_motion_features. An optional start time restricts the
measurement to the lexical part of the episode, after the frozen checker's ready state.
"""
import gzip
import json
from pathlib import Path

import numpy as np

from v2d_source_motion_features import wrist_features

WRIST_LINKS = ('pelvis', 'left_shoulder_pitch_link', 'right_shoulder_pitch_link',
               'left_wrist_yaw_link', 'right_wrist_yaw_link')


def read_record(folder, name):
    folder = Path(folder)
    if (folder / name).is_file():
        return json.loads((folder / name).read_text())
    return json.loads(gzip.open(folder / (name + '.gz')).read())


def link_tracks(evidence):
    report, trace = read_record(evidence, 'verification.json'), read_record(evidence, 'trace.json')
    if trace and 'bodies' in trace[0]:
        return native_link_tracks(evidence, trace=trace)
    names = [p.split('/')[-1] for p in report['link_paths']]
    index = {n: names.index(n) for n in WRIST_LINKS}
    positions = np.array([f['link_positions_m'] for f in trace], float)
    return np.array([f['t'] for f in trace], float), {k: positions[:, v] for k, v in index.items()}


def native_link_tracks(evidence, *, trace=None):
    """Read native measured body poses without changing their times or positions.

    This only adapts storage shape. It supplies no ready state, neutral trace,
    geometry equivalence or source-persona validity. Existing feature extraction
    retains its own body frame and 15 Hz resampling; no native palm fields replace
    the measured G1 wrist origins.
    """
    trace = read_record(evidence, 'trace.json') if trace is None else trace
    links = read_record(evidence, 'scene.json')['links']
    try:
        paths = {name: links[name] for name in WRIST_LINKS}
        if len(set(paths.values())) != len(WRIST_LINKS):
            raise ValueError('Native wrist feature links must map to distinct measured bodies')
        times = np.asarray([frame['t'] for frame in trace], dtype=float)
        tracks = {name: np.asarray([frame['bodies'][path]['position'] for frame in trace], dtype=float)
                  for name, path in paths.items()}
    except (KeyError, TypeError) as exc:
        raise ValueError('Native trace lacks an explicitly mapped measured G1 link') from exc
    if (len(times) < 4 or not np.isfinite(times).all() or not np.all(np.diff(times) > 0)
            or any(values.shape != (len(times), 3) or not np.isfinite(values).all()
                   for values in tracks.values())):
        raise ValueError('Native wrist tracks require finite measured XYZ and strictly increasing unchanged timestamps')
    return times, tracks


def episode_features(evidence, start_s=0.0, scale=1.0, tracks=None):
    """Features after start_s. scale != 1 stretches the right wrist about its mean: persona control use only."""
    times, links = tracks or link_tracks(evidence)
    right, left, pelvis = links['right_shoulder_pitch_link'], links['left_shoulder_pitch_link'], links['pelvis']
    width = float(np.median(np.linalg.norm(right - left, axis=1)))
    origin = 0.5 * (right + left)
    x = left - right
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    up = origin - pelvis
    up -= np.sum(up * x, axis=1, keepdims=True) * x
    z = up / np.linalg.norm(up, axis=1, keepdims=True)
    rotation = np.stack([x, np.cross(z, x), z], axis=1)
    keep = times >= start_s
    if keep.sum() < 4:
        raise ValueError('Too few measured frames after the start time')
    out = dict(shoulder_width_m=width, frames=int(keep.sum()), start_s=float(start_s))
    for side in ('right', 'left'):
        local = np.einsum('fij,fj->fi', rotation, links[f'{side}_wrist_yaw_link'] - origin) / width
        track = local[keep]
        if side == 'right' and scale != 1.0:
            track = track.mean(axis=0) + scale * (track - track.mean(axis=0))
        out[side] = wrist_features(times[keep], track)
    return out


def contact_tracks(evidence, scene):
    """Link tracks for contact episodes, whose traces keep joints only: forward kinematics on the frozen USD."""
    from pxr import Usd
    from interaction_geometry import forward_kinematics, joint_graph
    report, trace = read_record(evidence, 'verification.json'), read_record(evidence, 'trace.json')
    stage = Usd.Stage.Open(str(Path(scene) / 'initial.usda'))
    root, graph = joint_graph(stage)
    wanted = {n: next(b for _, b, *_ in graph if b.endswith('/' + n)) for n in ('left_shoulder_pitch_link', 'right_shoulder_pitch_link', 'left_wrist_yaw_link', 'right_wrist_yaw_link')}
    frames = trace[::4]  # 120 Hz to 30 Hz; features resample to 15 Hz regardless
    tracks = {n: [] for n in wanted}
    for f in frames:
        poses = forward_kinematics(root, graph, dict(zip(report['joint_names'], f['joint_positions_rad'])))
        for n, path in wanted.items():
            tracks[n].append(poses[path][:3, 3])
    links = {n: np.array(v) for n, v in tracks.items()}
    links['pelvis'] = np.tile(root[:3, 3], (len(frames), 1))
    return np.array([f['t'] for f in frames], float), links
