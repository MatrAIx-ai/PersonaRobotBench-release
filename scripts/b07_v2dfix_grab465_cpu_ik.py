"""Prospective endpoint/path IK using retained root scenarios; no dynamics."""
import importlib.util
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdPhysics
import b07_v2dfix_grab465 as control

BUNDLE = control.FIX / 'controls/grab465_wrong_goal_01'
PLAN = BUNDLE / 'plan_v2.private.json'
p = control.read(PLAN)
runtime = Path(p['runtime'])
reference = Path(p['reference_episode']).parent
e = control.read(reference / 'episode.json')
with np.load(reference / 'measured_state.npz', allow_pickle=False) as z:
    trace = {k: z[k] for k in z.files}
spec = importlib.util.spec_from_file_location('frozen465geometry', runtime / 'scripts/interaction_geometry.py')
geo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(geo)
stage = Usd.Stage.Open(str(reference / 'asset_scene.usdc'))
graph = geo.joint_graph(stage)[1]
stage.SetEditTarget(stage.GetSessionLayer())
for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
    if prim.GetName() == 'left_shoulder_roll_joint':
        UsdPhysics.RevoluteJoint(prim).CreateLowerLimitAttr(2.)
    if prim.GetName() == 'right_shoulder_roll_joint':
        UsdPhysics.RevoluteJoint(prim).CreateUpperLimitAttr(-2.)

names = e['joint_names']
phases = {x['name']: x for x in e['phases']}
seed_index = int(np.searchsorted(trace['time_s'], phases['carry']['start_s'])) - 1
seed = dict(zip(names, trace['commanded_joint_position_rad'][seed_index]))
lo, hi = np.asarray(e['initial_base_world_bounds_m'])
center = (lo + hi) / 2
front = lo[1] - .025
closed = (hi[0] - lo[0]) / 2 + .018
orientation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


def palms(spread, dx, dz, yaw):
    r = Rotation.from_euler('z', yaw)
    return np.asarray([center + [dx, 0, dz] + r.apply([s * spread, front - center[1], 0])
                       for s in (-1, 1)])


def root_at(i):
    r = np.eye(4)
    r[:3, :3] = Rotation.from_quat(trace['root_quaternion_wxyz'][i][[1, 2, 3, 0]]).as_matrix()
    r[:3, 3] = trace['root_position_m'][i]
    return r


results = []
for scenario in ['retained_positive_root_history', 'held_actual_precarry_root']:
    q = dict(seed)
    previous = palms(closed, 0, .10, 0)
    yaw0 = 0
    rows = []
    for name, target, height, minimum in [('carry', closed, .10, 3.),
                                          ('place', closed, 0., 2.),
                                          ('release', .16, 0., 2.)]:
        goals = palms(target, .10, height, -.5)
        start, end = phases[name]['start_s'], phases[name]['end_s']
        index = min(int(np.searchsorted(trace['time_s'], start)), len(trace['time_s']) - 1)
        root = root_at(seed_index if scenario.startswith('held_') else index)
        endpoint = dict(q)
        endpoint['waist_yaw_joint'] = -.5
        for side, point in zip(('left', 'right'), goals):
            endpoint, error = geo.palm_ik(stage, endpoint, side, point,
                Rotation.from_euler('z', -.5).as_matrix() @ orientation, graph_data=(root, graph))
            rows.append(dict(phase=name, kind='endpoint', side=side, **error))
        # Carry/place use Cartesian interpolation; release uses joint interpolation
        # in the actual old controller, so here its sampled palm path is explicitly
        # only a conservative supplementary IK feasibility check, not that execution.
        seconds = max(minimum, max(abs(endpoint[n] - q[n]) / (1 if 'hand_' in n else .4) for n in names))
        steps = int(math.ceil(seconds / .05))
        r0 = Rotation.from_euler('z', yaw0) * Rotation.from_matrix(orientation)
        r1 = Rotation.from_euler('z', -.5) * Rotation.from_matrix(orientation)
        delta = (r0.inv() * r1).as_rotvec()
        a0, a1 = previous.mean(0), goals.mean(0)
        o0, o1 = r0.inv().apply(previous - a0), r1.inv().apply(goals - a1)
        for j in range(1, steps + 1):
            alpha = j / steps
            r = r0 * Rotation.from_rotvec(delta * alpha)
            points = a0 + (a1 - a0) * alpha + r.apply(o0 + (o1 - o0) * alpha)
            index = min(int(np.searchsorted(trace['time_s'], start + (end - start) * alpha)), len(trace['time_s']) - 1)
            root = root_at(seed_index if scenario.startswith('held_') else index)
            q['waist_yaw_joint'] = yaw0 + (-.5 - yaw0) * alpha
            for side, point in zip(('left', 'right'), points):
                q, error = geo.palm_ik(stage, q, side, point, r.as_matrix(), graph_data=(root, graph))
                rows.append(dict(phase=name, kind='supplementary_IK_substep', side=side, step=j, **error))
        previous, yaw0 = goals, -.5
    bad = [x for x in rows if x['position_m'] > .025]
    results.append(dict(scenario=scenario, checks=len(rows), failures=bad,
                        all_positions_within_original_25mm_gate=not bad,
                        max_position_error_m=max(x['position_m'] for x in rows), rows=rows))
report = dict(schema='b07_v2dfix_grab465_cpu_ik.v1', plan_sha256=control.sha(PLAN),
              source_geometry_sha256=control.sha(runtime / 'scripts/interaction_geometry.py'),
              reference_episode_sha256=control.sha(reference / 'episode.json'),
              reference_trace_sha256=control.sha(reference / 'measured_state.npz'),
              geometry_and_source_files_modified=False, results=results,
              scope='Fixed retained root scenarios and prescribed palm targets only. No dynamic root/object/contact prediction, no collision or Task/Physical qualification. Actual release remains original joint interpolation.',
              new_physics_steps=0, new_model_calls=0, SimulationApp_started=False)
control.save(BUNDLE / 'cpu_ik_review.private.json', report)
print(json.dumps([{k: v for k, v in x.items() if k not in ['rows', 'failures']} for x in results]))
