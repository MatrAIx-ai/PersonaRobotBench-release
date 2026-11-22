"""Trajectory similarity to persona reference demonstrations.

Used for "does this rollout look like how *this* user wants it done": the
distance to the own persona's references minus the distance to other personas'.
"""
import numpy as np

MAX_POINTS = 200


def resample(path, n=MAX_POINTS):
    """Resample a polyline by arc length so speed differences do not dominate shape."""
    path = np.asarray(path, dtype=float)
    if len(path) < 2:
        return np.repeat(path[:1], n, axis=0) if len(path) else np.zeros((n, 3))
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    if s[-1] < 1e-9:
        return np.repeat(path[:1], n, axis=0)
    targets = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(targets, s, path[:, k]) for k in range(path.shape[1])], axis=1)


def dtw(a, b):
    """Dynamic time warping distance, normalized by the warping path length."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    cost = np.linalg.norm(a[:, None] - b[None], axis=2)
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    steps = np.zeros((n + 1, m + 1))
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = (acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1])
            k = int(np.argmin(options))
            prev = ((i - 1, j - 1), (i - 1, j), (i, j - 1))[k]
            acc[i, j] = cost[i - 1, j - 1] + options[k]
            steps[i, j] = steps[prev] + 1
    return float(acc[n, m] / steps[n, m])


def discrete_frechet(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    cost = np.linalg.norm(a[:, None] - b[None], axis=2)
    n, m = cost.shape
    ca = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            if i == 0 and j == 0:
                ca[i, j] = cost[0, 0]
            elif i == 0:
                ca[i, j] = max(ca[0, j - 1], cost[0, j])
            elif j == 0:
                ca[i, j] = max(ca[i - 1, 0], cost[i, 0])
            else:
                ca[i, j] = max(min(ca[i - 1, j], ca[i - 1, j - 1], ca[i, j - 1]), cost[i, j])
    return float(ca[-1, -1])


def object_paths(episode, names, points=60):
    """Concatenated, arc-length-resampled paths of the moved objects, in a fixed name order."""
    parts = []
    for name in names:
        p, _ = episode.object_pose(name)
        parts.append(resample(p, points))
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, 3))


def speed_profile(episode, names, points=60):
    """Object speed over normalized time; compares pace independent of path shape."""
    t = episode.time
    profiles = []
    for name in names:
        p, _ = episode.object_pose(name)
        v = np.linalg.norm(np.gradient(p, t, axis=0), axis=1) if len(t) > 2 else np.zeros(len(t))
        profiles.append(np.interp(np.linspace(t[0], t[-1], points), t, v))
    return np.concatenate(profiles)[:, None] if profiles else np.zeros((0, 1))


def persona_distances(episode, references, names):
    """Mean DTW/Fréchet distance from an episode to each persona's reference episodes."""
    query, query_speed = object_paths(episode, names), speed_profile(episode, names)
    out = {}
    for persona, episodes in references.items():
        if not episodes:
            continue
        paths = [object_paths(e, names) for e in episodes]
        speeds = [speed_profile(e, names) for e in episodes]
        out[persona] = {"dtw_m": float(np.mean([dtw(query, r) for r in paths])),
                        "frechet_m": float(np.mean([discrete_frechet(query, r) for r in paths])),
                        "speed_dtw_mps": float(np.mean([dtw(query_speed, r) for r in speeds]))}
    return out


def identify_persona(distances, key="dtw_m"):
    """Nearest persona by reference distance; None if ambiguous."""
    if not distances:
        return None
    ranked = sorted(distances.items(), key=lambda kv: kv[1][key])
    if len(ranked) > 1 and abs(ranked[0][1][key] - ranked[1][1][key]) < 1e-9:
        return None
    return ranked[0][0]
