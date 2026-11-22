"""Is the signer of a packaged WLASL retarget predictable from the robot motion, and is that signal style or conditions?

Reads every cohort-packaged WLASL humanoid retarget (examples/real_human/signing_humanoid_*/samples/wlasl_*), the
released metadata beside it and the repository manifest for the source website, and runs
four leave-one-gloss-out classifications of the signer: from time-averaged motion statistics of the arms, from capture
and reconstruction conditions alone, from the motion statistics with the conditions regressed out, and within one
source website. Label permutations give the chance distribution. numpy/scipy only; deterministic.

usage (worktree root, Isaac venv python): python -I scripts/tools/signer_style_analysis.py --out reports/wlasl_sign_smoke/signer_style_analysis.json
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation

ROOT = Path.cwd()
LINKS = ('left_elbow_link', 'right_elbow_link', 'left_wrist_yaw_link', 'right_wrist_yaw_link')  # arms, in the pelvis frame
TORSO = 'torso_link'
ARM_JOINTS = tuple(f'{s}_{j}_joint' for s in ('left', 'right') for j in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw'))
UPPER = ('left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist')
LOWPASS_HZ, SHRINKAGE, PCA_VARIANCE, PCA_MAX, PERMUTATIONS, SEED = 6., .5, .95, 15, 300, 0


def site_of(sample_id, annotations):
    """Source website of a clip from its released source URL (SignSchool clips sit in a blob store under /signschool/)."""
    url = annotations[sample_id].lower()
    for site in ('signschool', 'startasl'):
        if site in url:
            return site
    return (url.split('/')[2] if '//' in url else '') or 'unknown'


def load_annotations():
    """sample_id -> released source URL, from the repository's WLASL manifest."""
    p = ROOT / 'manifests/wlasl.json'
    return {s['sample_id']: s['provenance'].get('source_url', '') for s in json.loads(p.read_text())['samples']}, p


def packages():
    """The cohort packages, whose metadata carries the capture and reconstruction conditions (the older standalone
    wlasl_07069_humanoid package records no offscreen counts or camera bounds and is left out)."""
    dirs = sorted(ROOT.glob('examples/real_human/signing_humanoid_*/samples/wlasl_*'))
    return [d for d in dirs if (d / 'sample.json').exists() and (d / 'robot_motion.npz').exists()]


def lowpass(x, fs):
    if len(x) < 16 or fs <= 2 * LOWPASS_HZ:
        return x
    b, a = butter(2, LOWPASS_HZ / (fs / 2))
    return filtfilt(b, a, x, axis=0)


def clip_features(folder, annotations):
    meta = json.loads((folder / 'sample.json').read_text())
    z = np.load(folder / 'robot_motion.npz')
    t = np.asarray(z['target_times_seconds'], float)
    fs = (len(t) - 1) / (t[-1] - t[0])
    root_p, root_q = np.asarray(z['root_position_m'], float), np.asarray(z['root_quaternion_wxyz'], float)
    rot = Rotation.from_quat(root_q[:, [1, 2, 3, 0]])  # wxyz -> xyzw
    names = z['g1_link_names'].tolist()
    pos = np.asarray(z['g1_positions_m'], float)
    rel = {n: lowpass(rot.inv().apply(pos[:, names.index(n)] - root_p), fs) for n in (*LINKS, TORSO)}
    joints = np.asarray(z['joint_positions_rad'], float)
    jnames = z['joint_names'].tolist()
    yaw = rot.as_euler('zyx')[:, 0]
    motion, posture_keys, torso_keys, names_out = [], [], [], []

    def add(name, value, posture=False, torso=False):
        names_out.append(name); motion.append(float(value))
        if posture:
            posture_keys.append(name)
        if torso:
            torso_keys.append(name)
    for n in (*LINKS, TORSO):
        p = rel[n]
        v = np.gradient(p, t, axis=0)
        a = np.gradient(v, t, axis=0)
        speed, acc = np.linalg.norm(v, axis=1), np.linalg.norm(a, axis=1)
        for k, ax in enumerate('xyz'):
            add(f'{n}.mean_{ax}', p[:, k].mean(), posture=True, torso=n == TORSO)
            add(f'{n}.std_{ax}', p[:, k].std(), posture=True, torso=n == TORSO)
        add(f'{n}.speed_mean', speed.mean(), torso=n == TORSO); add(f'{n}.speed_std', speed.std(), torso=n == TORSO)
        add(f'{n}.acc_mean', acc.mean(), torso=n == TORSO)
    for j in ARM_JOINTS + ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint'):
        q = lowpass(joints[:, jnames.index(j)], fs)
        add(f'{j}.mean', q.mean(), posture=True); add(f'{j}.std', q.std(), posture=True)
        add(f'{j}.rate_mean', np.abs(np.gradient(q, t)).mean())
    add('duration_s', t[-1] - t[0])
    off = meta['offscreen_upper_target_frame_counts']
    lo, hi = np.asarray(meta['camera']['whole_sequence_link_bounds_m'], float)
    conditions = {'fps': float(meta['fps']), 'frames': float(meta['frames']), 'duration_s': float(t[-1] - t[0]),
                  **{f'offscreen_{k}': off[k] / meta['frames'] for k in UPPER},
                  **{f'bounds_{ax}': float(hi[k] - lo[k]) for k, ax in enumerate('xyz')},
                  'status_partial': float(meta['overall_status'] == 'PARTIAL_MODEL_INFERRED_COMPLETION'),
                  'root_yaw_mean': float(np.unwrap(yaw).mean()), 'root_height_mean': float(root_p[:, 2].mean())}
    sha = hashlib.sha256((folder / 'robot_motion.npz').read_bytes()).hexdigest()
    return {'sample_id': meta['sample_id'], 'signer': str(meta['user_id']), 'gloss': meta['semantic_action'],
            'variation_id': meta['released_labels'].get('variation_id'), 'site': site_of(meta['sample_id'], annotations),
            'package': str(folder.relative_to(ROOT)), 'motion_sha256': sha, 'frames': int(meta['frames']),
            'motion': motion, 'conditions': conditions}, names_out, posture_keys, torso_keys


class ShrinkageLDA:
    """Standardise, PCA, then nearest class mean under the pooled within-class covariance shrunk toward its diagonal."""

    def fit(self, x, y):
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-9
        xs = (x - self.mu) / self.sd
        u, s, vt = np.linalg.svd(xs - xs.mean(0), full_matrices=False)
        var = np.cumsum(s ** 2) / max(float(np.sum(s ** 2)), 1e-12)
        k = int(min(PCA_MAX, np.searchsorted(var, PCA_VARIANCE) + 1, max(1, len(x) - 2)))
        self.basis = vt[:k].T
        p = xs @ self.basis
        self.classes = sorted(set(y))
        self.means = {c: p[[i for i, v in enumerate(y) if v == c]].mean(0) for c in self.classes}
        within = np.vstack([p[[i for i, v in enumerate(y) if v == c]] - self.means[c] for c in self.classes])
        cov = within.T @ within / max(len(within) - len(self.classes), 1)
        cov = (1 - SHRINKAGE) * cov + SHRINKAGE * np.diag(np.diag(cov)) + 1e-9 * np.eye(k)
        self.inv = np.linalg.inv(cov)
        return self

    def predict(self, x):
        p = ((x - self.mu) / self.sd) @ self.basis
        d = {c: np.einsum('ij,jk,ik->i', p - m, self.inv, p - m) for c, m in self.means.items()}
        return [min(d, key=lambda c: d[c][i]) for i in range(len(p))]


def residualise(x, cond, train):
    """Regress every column of x on the condition features (train rows), return residuals for all rows."""
    a = np.c_[np.ones(len(cond)), (cond - cond[train].mean(0)) / (cond[train].std(0) + 1e-9)]
    beta, *_ = np.linalg.lstsq(a[train], x[train], rcond=None)
    return x - a @ beta


def logo(x, y, glosses, cond=None):
    """Leave-one-gloss-out predictions; cond given: motion residualised on conditions within each fold."""
    pred = [None] * len(y)
    for g in sorted(set(glosses)):
        test = np.array([i for i, v in enumerate(glosses) if v == g])
        train = np.array([i for i, v in enumerate(glosses) if v != g])
        xx = residualise(x, cond, train) if cond is not None else x
        model = ShrinkageLDA().fit(xx[train], [y[i] for i in train])
        for i, p in zip(test, model.predict(xx[test])):
            pred[i] = p
    return pred


def balanced_accuracy(y, pred):
    classes = sorted(set(y))
    return float(np.mean([np.mean([p == c for v, p in zip(y, pred) if v == c]) for c in classes]))


def experiment(name, x, y, glosses, rng, cond=None):
    y = list(y)
    observed = balanced_accuracy(y, logo(x, y, glosses, cond))
    null = []
    for _ in range(PERMUTATIONS):
        shuffled = [y[i] for i in rng.permutation(len(y))]
        null.append(balanced_accuracy(shuffled, logo(x, shuffled, glosses, cond)))
    null = np.array(null)
    return {'name': name, 'clips': len(y), 'signers': len(set(y)), 'features': int(x.shape[1]), 'chance': 1 / len(set(y)),
            'balanced_accuracy': observed, 'permutation_mean': float(null.mean()), 'permutation_p95': float(np.percentile(null, 95)),
            'p_value': float((np.sum(null >= observed - 1e-12) + 1) / (PERMUTATIONS + 1))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    annotations, annotation_file = load_annotations()
    clips, names = [], None
    for folder in packages():
        row, names, posture_keys, torso_keys = clip_features(folder, annotations)
        clips.append(row)
    y = [c['signer'] for c in clips]
    glosses = [c['gloss'] for c in clips]
    x = np.array([c['motion'] for c in clips])
    cond_keys = sorted(clips[0]['conditions'])
    cond = np.array([[c['conditions'][k] for k in cond_keys] for c in clips])
    posture = np.array([[c['motion'][names.index(k)] for k in posture_keys] for c in clips])
    no_torso = np.array([[c['motion'][i] for i, n in enumerate(names) if n not in torso_keys] for c in clips])
    rng = np.random.default_rng(SEED)
    results = [experiment('motion, all signers', x, y, glosses, rng),
               experiment('conditions only, all signers', cond, y, glosses, rng),
               experiment('motion residualised on conditions, all signers', x, y, glosses, rng, cond=cond),
               experiment('posture statistics only, all signers', posture, y, glosses, rng),
               experiment('motion without torso features, all signers', no_torso, y, glosses, rng)]
    sites = Counter(c['site'] for c in clips)
    for site, n in sorted(sites.items()):
        idx = [i for i, c in enumerate(clips) if c['site'] == site]
        if len({y[i] for i in idx}) < 2 or n < 6:
            continue
        ys, gs = [y[i] for i in idx], [glosses[i] for i in idx]
        results += [experiment(f'motion, within {site}', x[idx], ys, gs, rng),
                    experiment(f'conditions only, within {site}', cond[idx], ys, gs, rng),
                    experiment(f'motion residualised on conditions, within {site}', x[idx], ys, gs, rng, cond=cond[idx])]
    torso_spread = {k: float(np.std([c['motion'][names.index(k)] for c in clips])) for k in torso_keys if k.endswith(('_x', '_y', '_z')) and '.mean_' in k}
    record = {
        'scope': ('Signer identity from packaged WLASL retargets: predictability, not a validated style measure. Leave-one-gloss-out, '
                  'balanced accuracy, label-permutation null.'),
        'method': {'links': LINKS, 'torso_link': TORSO, 'lowpass_hz': LOWPASS_HZ, 'pca_variance': PCA_VARIANCE, 'pca_max': PCA_MAX,
                   'shrinkage': SHRINKAGE, 'permutations': PERMUTATIONS, 'seed': SEED, 'motion_features': names, 'posture_features': posture_keys,
                   'torso_features': torso_keys, 'condition_features': cond_keys, 'annotation_file': str(annotation_file.relative_to(ROOT)),
                   'annotation_sha256': hashlib.sha256(annotation_file.read_bytes()).hexdigest(),
                   'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        'clips': [{k: c[k] for k in ('sample_id', 'signer', 'gloss', 'variation_id', 'site', 'package', 'frames', 'motion_sha256')} | {'conditions': c['conditions']} for c in clips],
        'signers': dict(Counter(y)), 'sites': dict(sites), 'signer_site': {s: dict(Counter(c['site'] for c in clips if c['signer'] == s)) for s in sorted(set(y))},
        'signer_fps': {s: dict(Counter(str(c['conditions']['fps']) for c in clips if c['signer'] == s)) for s in sorted(set(y))},
        'glosses': len(set(glosses)), 'glosses_with_two_or_more_signers': sum(1 for g in set(glosses) if len({y[i] for i, v in enumerate(glosses) if v == g}) >= 2),
        'torso_mean_position_spread_m': torso_spread,
        'results': results,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as f:
        json.dump(record, f, indent=1)
        f.write('\n')
    print(f"clips {len(clips)} signers {len(set(y))} glosses {len(set(glosses))} sites {dict(sites)}")
    for r in results:
        print(f"{r['name']:55s} acc {r['balanced_accuracy']:.3f} chance {r['chance']:.3f} perm mean {r['permutation_mean']:.3f} p95 {r['permutation_p95']:.3f} p {r['p_value']:.3f} (n={r['clips']}, {r['signers']} signers, {r['features']} features)")
    print('torso mean-position spread (m):', {k: round(v, 4) for k, v in torso_spread.items()})


if __name__ == '__main__':
    main()
