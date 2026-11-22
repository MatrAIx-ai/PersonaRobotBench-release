"""Source-only temporal six-wrist morphology inference; never edits source data.

Separates bounded per-frame reachability from sequential IK branch/rate lag.
Uses v75 neutral thumb2 calibration, full native clocks and hard 6 rad/s bounds.
Missing observations remain missing; any temporal completion is inferred only.
No objects, task goals, success scores or source observation gate changes.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize, LinearConstraint
from scipy.sparse import block_diag
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdPhysics

from fit_repair50_thumb_anchor_wrist_v75_cs01 import observed_frames
from fit_sports_initial_contact import source_for
from interaction_geometry import joint_graph
from inferred_wrist_adapter import load_adapter, NAMES, wrist_graphs


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def solve(number, asset, prior_path, output):
    output.mkdir(parents=True, exist_ok=False)
    code = Path(__file__).read_bytes()
    (output / 'fitter_snapshot.py').write_bytes(code)
    source, source_file, source_sha = source_for(number)
    prior_refs, prior_record = load_adapter(prior_path, source, source_sha, number)
    prior_sha = sha(prior_path)
    (output / 'prior_wrist_adapter.json').write_bytes(prior_path.read_bytes())
    times = source['target_times_seconds']
    count = len(times)
    clock_sha = hashlib.sha256(times.tobytes()).hexdigest()
    stage = Usd.Stage.Open(str(asset))
    model_sha = hashlib.sha256(stage.Flatten().ExportToString().encode()).hexdigest()
    _, graph = joint_graph(stage)
    chains = wrist_graphs(graph)
    joints = {p.GetName(): UsdPhysics.RevoluteJoint(p) for p in stage.Traverse()
              if p.IsA(UsdPhysics.RevoluteJoint)}
    values, reports = {}, {}
    for side, chain in chains.items():
        names = [n for n in NAMES if n.startswith(side)]
        low, high = np.deg2rad([[joints[n].GetLowerLimitAttr().Get(),
                                joints[n].GetUpperLimitAttr().Get()] for n in names]).T
        calibration = prior_record['semantic_robot_palm_calibration'][side]
        semantic = np.asarray(calibration['robot_semantic_frame_columns'])
        mount = np.asarray(calibration['neutral_wrist_to_palm_mount_rotation'])
        targets = np.repeat(np.eye(3)[None], count, axis=0)
        mask = np.zeros(count, dtype=bool)
        reasons = []
        elbow_id = list(source['g1_link_names']).index(side + '_elbow_link')
        for i, (human, why) in enumerate(observed_frames(source, side, True)):
            reasons.append(why)
            if human is None:
                continue
            elbow = Rotation.from_quat(source['g1_quaternions_wxyz'][i, elbow_id][[1, 2, 3, 0]]).as_matrix()
            targets[i] = elbow.T @ human @ semantic.T @ mount.T
            mask[i] = True
        ordered = []
        parent = f'/World/Robot/{side}_elbow_link'
        while len(ordered) < 3:
            j = next(j for j in chain if j[0] == parent)
            ordered.append(j)
            parent = j[1]
        axis = [np.eye(3)['XYZ'.index(j[5])] for j in ordered]
        offsets = [(j[3][:3, :3], j[4][:3, :3].T, names.index(j[2])) for j in ordered]

        def matrices(q):
            r = np.repeat(np.eye(3)[None], len(q), axis=0)
            for a, (r0, r1, k) in zip(axis, offsets):
                turn = Rotation.from_rotvec(q[:, k, None] * a).as_matrix()
                r = r @ r0 @ turn @ r1
            return r

        def errors(q):
            return Rotation.from_matrix(np.swapaxes(targets, 1, 2) @ matrices(q)).as_rotvec()

        def error_jac(q):
            error = errors(q)
            jac = np.empty((count, 3, 3))
            h = 1e-6
            for k in range(3):
                perturbed = q.copy()
                perturbed[:, k] += h
                jac[:, :, k] = (errors(perturbed) - error) / h
            return error, jac

        native_prior = np.array([[r[n] for n in names] for r in prior_refs])
        baseline = source['joint_positions_rad'][:, [list(source['joint_names']).index(n) for n in names]]
        # Independent static solves remove causal rate history, not joint limits.
        # Report them only as kinematic diagnostics, never executable motions.
        seeds = [native_prior, np.tile((low + high) / 2, (count, 1))]
        seeds += [np.tile(low + np.array(corner) * (high - low), (count, 1))
                  for corner in itertools.product((.1, .9), repeat=3)]
        best = native_prior.copy()
        best_error = np.linalg.norm(errors(best), axis=1)
        for seed in seeds:
            def static_residual(flat):
                return (errors(flat.reshape(count, 3)) * mask[:, None]).ravel()

            def static_jac(flat):
                _, jac = error_jac(flat.reshape(count, 3))
                return block_diag(jac * mask[:, None, None], format='csr')

            fit = least_squares(static_residual, np.clip(seed, low + 1e-9, high - 1e-9).ravel(),
                                jac=static_jac, bounds=(np.tile(low, count), np.tile(high, count)),
                                max_nfev=120, ftol=1e-9, xtol=1e-9, gtol=1e-8)
            q = fit.x.reshape(count, 3)
            e = np.linalg.norm(errors(q), axis=1)
            improve = mask & (e < best_error)
            best[improve] = q[improve]
            best_error[improve] = e[improve]
        linear = np.zeros(((count - 1) * 3, count * 3))
        for i in range(count - 1):
            linear[3*i:3*i+3, 3*i:3*i+3] = -np.eye(3)
            linear[3*i:3*i+3, 3*i+3:3*i+6] = np.eye(3)
        delta_limit = np.repeat(6 * np.diff(times), 3)
        constraint = LinearConstraint(linear, -delta_limit, delta_limit)
        bounds = list(zip(np.tile(low, count), np.tile(high, count)))
        # Tiny explicit tie-breakers stabilize unobserved/nullspace channels.
        # They do not introduce hand observations or depend on task outcomes.
        def objective_gradient(flat):
            q = flat.reshape(count, 3)
            err, jac = error_jac(q)
            err *= mask[:, None]
            delta = np.diff(q, axis=0)
            energy = .5*np.sum(err**2) + .5e-4*np.sum((q-baseline)**2) + .5e-3*np.sum(delta**2)
            grad = np.einsum('nij,ni->nj', jac, err) + 1e-4*(q-baseline)
            grad[:-1] -= 1e-3*delta
            grad[1:] += 1e-3*delta
            return float(energy), grad.ravel()

        attempts = []
        selected = native_prior.copy()
        best_objective = objective_gradient(selected.ravel())[0]
        for label, seed in [('sequential_prior', native_prior), ('projected_static_multistart', best)]:
            projected = minimize(lambda x: (.5*np.sum((x-seed.ravel())**2), x-seed.ravel()),
                                 seed.ravel(), jac=True, bounds=bounds, constraints=[constraint],
                                 method='SLSQP', options={'maxiter': 500, 'ftol': 1e-12})
            assert projected.success, projected.message
            fit = minimize(objective_gradient, projected.x, jac=True, bounds=bounds,
                           constraints=[constraint], method='SLSQP',
                           options={'maxiter': 400, 'ftol': 1e-10})
            q = fit.x.reshape(count, 3)
            feasible = bool(np.all(abs(linear @ fit.x) <= delta_limit + 1e-8)
                            and np.all(q >= low - 1e-9) and np.all(q <= high + 1e-9))
            attempts.append({'seed': label, 'optimizer_success': bool(fit.success),
                             'message': str(fit.message), 'iterations': int(fit.nit),
                             'hard_constraints_valid': feasible, 'objective': float(fit.fun)})
            if feasible and fit.fun < best_objective:
                selected, best_objective = q, float(fit.fun)
        actual_rate = float(np.max(abs(np.diff(selected, axis=0) / np.diff(times)[:, None])))
        assert actual_rate <= 6 + 1e-7
        assert np.all(selected >= low-1e-9) and np.all(selected <= high+1e-9)
        final_errors = np.rad2deg(np.linalg.norm(errors(selected), axis=1))
        prior_errors = np.rad2deg(np.linalg.norm(errors(native_prior), axis=1))
        static_errors = np.rad2deg(best_error)
        def summary(e):
            return {'median_deg': float(np.median(e[mask])), 'max_deg': float(np.max(e[mask]))}
        reports[side] = {'usable_frames': int(mask.sum()), 'prior': summary(prior_errors),
                         'static_bounded_multistart': summary(static_errors), 'temporal': summary(final_errors),
                         'maximum_native_rate_rad_s': actual_rate, 'attempts': attempts,
                         'frames': [{'frame': i, 'observed_frame_usable': bool(mask[i]),
                                     'reasons': reasons[i], 'prior_residual_deg': float(prior_errors[i]) if mask[i] else None,
                                     'static_bounded_residual_deg': float(static_errors[i]) if mask[i] else None,
                                     'temporal_residual_deg': float(final_errors[i]) if mask[i] else None}
                                    for i in range(count)]}
        for j, name in enumerate(names):
            values[name] = selected[:, j].tolist()
        print(json.dumps({'number': number, 'side': side, **{k:v for k,v in reports[side].items() if k not in ('frames','attempts')}}), flush=True)
    assert sha(source_file) == source_sha and sha(prior_path) == prior_sha
    record = dict(prior_record)
    record.update(wrist_positions_rad=values, temporal_source_orientation_audit=reports,
                  parent_wrist_adapter_sha256=prior_sha, code_sha256=hashlib.sha256(code).hexdigest(),
                  model_flattened_layer_sha256=model_sha,
                  missing_observations='Remain missing; whole-horizon inferred completion under limits and rate bounds; no observed categories created',
                  source_archive_modified=False, source_body_23_modified=False,
                  geometry_or_task_success='NOT_VALIDATED',
                  inference_objective={'observed_rotation_weight': 1, 'native_baseline_tiebreak_weight': 1e-4,
                                       'adjacent_inferred_angle_tiebreak_weight': 1e-3, 'hard_rate_rad_s': 6,
                                       'objects_or_task_outcomes_used': False})
    # v75 audit describes its parent only; never leave stale current residuals.
    record['parent_v75_audit'] = record.pop('audit')
    (output / 'wrist_adapter.json').write_text(json.dumps(record, indent=2))
    report = {'number': number, 'source_motion_sha256': source_sha, 'clock_sha256': clock_sha,
              'native_keys': count, 'unchanged_source_body_joint_count': 23, 'source_modified': False,
              'sides': reports, 'status': 'EXPERIMENTAL_SOURCE_ORIENTATION_FIT_NOT_PHYSICAL_ACCEPTANCE'}
    (output / 'report.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--numbers', type=int, nargs='+', required=True)
    p.add_argument('--asset', type=Path, required=True)
    p.add_argument('--prior-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    for n in a.numbers:
        solve(n, a.asset, a.prior_root / str(n) / 'wrist_adapter.json', a.output / str(n))
