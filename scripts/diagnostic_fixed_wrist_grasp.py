#!/usr/bin/env python3
"""Bounded CPU component physics diagnostic, never a task-success certificate.

The object is initialized once and subsequently moves under MuJoCo dynamics.
Wrists are externally fixed. Source hold/open targets use effort-limited motors.
Only hash-bound, gated convex collision approximations may replace object meshes.
"""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time
import traceback
import xml.etree.ElementTree as ET
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '4')
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_motion_tracks import load_motion_tracks, sha256


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def verified(path, digest):
    path = Path(path).resolve(strict=True)
    if not path.is_file() or sha256(path) != digest:
        raise ValueError(f'Artifact SHA256 mismatch: {path}')
    return path


def validated_collision_report(path, replay_path, original_urdf):
    d = json.loads(Path(path).read_text())
    if d.get('status') != 'PASS_CONVEX_APPROXIMATION_DIAGNOSTIC':
        raise ValueError('Only passing convex-approximation geometry evidence is permitted')
    if verified(**{'path': d['original_urdf']['path'], 'digest': d['original_urdf']['sha256']}) != original_urdf.resolve():
        raise ValueError('Collision evidence targets a different URDF')
    if verified(d['accepted_replay']['path'], d['accepted_replay']['sha256']) != replay_path.resolve():
        raise ValueError('Collision evidence targets a different replay')
    tree = ET.parse(original_urdf).getroot()
    keys = {(l.get('name'), i) for l in tree.findall('link') for i, c in enumerate(l.findall('collision'))}
    seen = set()
    for part in d['parts']:
        key = (part['link'], part['collision_index'])
        if key in seen or key not in keys:
            raise ValueError('Duplicate or unknown collision entry')
        seen.add(key)
        node = tree.find(f"link[@name='{key[0]}']").findall('collision')[key[1]]
        mesh = node.find('geometry/mesh')
        source = (original_urdf.parent / mesh.get('filename')).resolve()
        if source != verified(part['source_mesh'], part['source_mesh_sha256']):
            raise ValueError('Wrong source mesh')
        origin = node.find('origin')
        origin_xml = EText(origin)
        if part['collision_origin_xml'] != origin_xml or not np.array_equal(np.fromstring(mesh.get('scale', '1 1 1'), sep=' '), part['source_scale']):
            raise ValueError('Collision scale/origin changed')
        if (part.get('geometry_gate') != 'PASS_APPROXIMATION_DIAGNOSTIC'
                or not .97 <= part['parts_volume_sum_to_original_ratio'] <= 1.08
                or not 0 <= part['max_sampled_added_surface_distance_m'] <= .003
                or not part['convex_parts']):
            raise ValueError('Convex geometry gate failed')
        for piece in part['convex_parts']:
            verified(piece['path'], piece['sha256'])
            if not 0 <= piece['max_sampled_added_surface_distance_m'] <= .003:
                raise ValueError('Convex part distance gate failed')
    if seen != keys:
        raise ValueError('Missing original collisions')
    return d


def EText(node):
    return ET.tostring(node, encoding='unicode') if node is not None else None


def prepare_urdf(path, collision_report=None, floating=False):
    """Only derived XML changes: mesh resolution, compiler settings, colliders/root."""
    tree = ET.parse(path).getroot()
    for ext in tree.findall('mujoco'):
        tree.remove(ext)
    for mesh in tree.findall('.//mesh'):
        filename = mesh.get('filename')
        if '://' in filename:
            raise ValueError('Package URIs must be resolved explicitly')
        mesh.set('filename', str((path.parent / filename).resolve(strict=True)))
    if collision_report:
        for part in collision_report['parts']:
            link = tree.find(f"link[@name='{part['link']}']")
            old = link.findall('collision')[part['collision_index']]
            insertion = list(link).index(old)
            link.remove(old)
            for i, piece in enumerate(part['convex_parts']):
                new = copy.deepcopy(old)
                new.set('name', f"{part['link']}_part_{i:03d}")
                mesh = new.find('geometry/mesh')
                mesh.set('filename', str(Path(piece['path']).resolve()))
                mesh.set('scale', '1 1 1')  # Source scale was baked into decomposition.
                link.insert(insertion+i, new)
    children = {j.find('child').get('link') for j in tree.findall('joint')}
    roots = [l.get('name') for l in tree.findall('link') if l.get('name') not in children]
    if len(roots) != 1:
        raise ValueError('Expected one URDF root')
    root = roots[0]
    if floating:
        ET.SubElement(tree, 'link', {'name': 'diagnostic_world'})
        joint = ET.SubElement(tree, 'joint', {'name': 'object_free', 'type': 'floating'})
        ET.SubElement(joint, 'parent', {'link': 'diagnostic_world'})
        ET.SubElement(joint, 'child', {'link': root})
    ext = ET.SubElement(tree, 'mujoco')
    ET.SubElement(ext, 'compiler', {'strippath': 'false', 'fusestatic': 'false', 'discardvisual': 'false'})
    return tree, root


def clipped_pd(q, v, target, kp, kd, efforts):
    return np.clip(kp*(target-q) - kd*v, -efforts, efforts)


def add_limited_pd(spec, name, kp, kd, effort, lower, upper):
    """Native affine PD lets implicitfast integrate the velocity derivative."""
    spec.add_actuator(name=f'motor_{name}', target=name,
        trntype=mujoco.mjtTrn.mjTRN_JOINT, gaintype=mujoco.mjtGain.mjGAIN_FIXED,
        gainprm=[kp]+[0.]*9, biastype=mujoco.mjtBias.mjBIAS_AFFINE,
        biasprm=[0., -kp, -kd]+[0.]*7, gear=[1.,0.,0.,0.,0.,0.],
        ctrllimited=1, ctrlrange=[lower, upper],
        forcelimited=1, forcerange=[-effort, effort])


def honor_urdf_inertial_frames(spec, tree):
    """Compose full URDF inertia with its origin rotation before diagonalizing.

    MuJoCo's imported fullinertia otherwise takes precedence over imported
    iquat, losing nonzero URDF inertial-origin rotations. No tensor is guessed.
    """
    for link in tree.findall('link'):
        node = link.find('inertial')
        if node is None:
            continue
        inertia = node.find('inertia'); origin = node.find('origin')
        attrs = {} if origin is None else origin.attrib
        I = np.array([[float(inertia.get(k)) for k in ks] for ks in (
            ('ixx','ixy','ixz'),('ixy','iyy','iyz'),('ixz','iyz','izz'))])
        R = Rotation.from_euler('xyz', np.fromstring(attrs.get('rpy','0 0 0'), sep=' ')).as_matrix()
        I = R @ I @ R.T
        body = spec.body(link.get('name'))
        body.fullinertia = [I[0,0], I[1,1], I[2,2], I[0,1], I[0,2], I[1,2]]
        body.iquat = [1.,0.,0.,0.]


def contact_forces(model, data, object_bodies, hand_bodies):
    """Only cross object/hand contacts; force norm avoids contact-frame sign claims."""
    counts = {'left': 0, 'right': 0}
    normal = {'left': 0., 'right': 0.}
    maximum = 0.
    penetration = 0.
    for i in range(data.ncon):
        c = data.contact[i]
        b1, b2 = (int(model.geom_bodyid[g]) for g in (c.geom1, c.geom2))
        for side, ids in hand_bodies.items():
            if not ((b1 in object_bodies and b2 in ids) or (b2 in object_bodies and b1 in ids)):
                continue
            # efc_address<0 denotes an inactive proximity contact with no constraint.
            if c.efc_address < 0:
                continue
            f = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, f)
            if not np.isfinite(f).all():
                raise ValueError('Non-finite contact force')
            counts[side] += 1
            normal[side] += max(0., float(f[0]))
            maximum = max(maximum, float(np.linalg.norm(f[:3])))
            penetration = max(penetration, max(0., -float(c.dist)))
    return counts, normal, maximum, penetration


def build_model(replay, tracks, row, collision, frame, with_hands, dt, kp=5., kd=.1):
    spec = mujoco.MjSpec()
    spec.modelname = 'fixed_wrist_component_diagnostic'
    spec.compiler.fusestatic = False
    spec.compiler.inertiafromgeom = 0
    spec.option.timestep = dt
    spec.option.gravity = [0., 0., -9.81]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.iterations = 100
    spec.option.tolerance = 1e-10
    objpath = Path(replay['urdfs']['object']['path']).resolve()
    tree, root = prepare_urdf(objpath, collision, floating=True)
    child = mujoco.MjSpec.from_string(ET.tostring(tree, encoding='unicode'))
    honor_urdf_inertial_frames(child, tree)
    for i, geom in enumerate(child.geoms):
        geom.name = f'object_geom_{i}'
        if geom.contype or geom.conaffinity:
            geom.contype = 2; geom.conaffinity = 1
            geom.friction = [1., .005, .0001]
    # URDF import retains its synthetic world link; attach the free root itself
    # so the free joint is top-level in the combined model.
    spec.worldbody.add_frame(name='object_identity').attach_body(child.body(root), prefix='')
    all_joints, qinitial, qopen, efforts = [], [], [], []
    if with_hands:
        for side in ('left', 'right'):
            path = Path(replay['urdfs'][side]['path']).resolve()
            hand, handroot = prepare_urdf(path)
            child = mujoco.MjSpec.from_string(ET.tostring(hand, encoding='unicode'))
            honor_urdf_inertial_frames(child, hand)
            # Some original left/right mesh basenames coincide. Only derived
            # mesh identifiers change; original link and joint names are kept.
            mesh_names = {mesh.name: f'{side}_mesh_{mesh.name}' for mesh in child.meshes}
            for geom in child.geoms:
                if geom.meshname:
                    geom.meshname = mesh_names[geom.meshname]
            for mesh in child.meshes:
                mesh.name = mesh_names[mesh.name]
            for i, geom in enumerate(child.geoms):
                geom.name = f'{side}_geom_{i}'
                if geom.contype or geom.conaffinity:
                    geom.contype = 1; geom.conaffinity = 2
                    geom.friction = [1., .005, .0001]
            actor = tracks.actors[side]
            index = actor.link_names.index(handroot)
            fixed = spec.worldbody.add_frame(name=f'{side}_fixed_wrist',
                    pos=actor.positions[frame, index], quat=actor.quaternions_wxyz[frame, index])
            spec.attach(child, prefix='', frame=fixed)
            names = row[f'{side}_robot_finger_joint_names']
            positions = np.asarray(row[f'robot_{side}_finger_joints'], float)[frame]
            movable = {j.get('name'): j for j in hand.findall('joint') if j.get('type') != 'fixed'}
            if set(names) != set(movable) or len(names) != len(set(names)):
                raise ValueError('Named source finger joints disagree with original URDF')
            for name, q in zip(names, positions):
                limit = movable[name].find('limit')
                lo, hi, effort = (float(limit.get(k)) for k in ('lower', 'upper', 'effort'))
                if not lo-1e-5 <= q <= hi+1e-5 or not effort > 0:
                    raise ValueError('Source joint outside original URDF limits or invalid effort')
                all_joints.append(name); qinitial.append(q); qopen.append(np.clip(0., lo, hi)); efforts.append(effort)
                add_limited_pd(spec, name, kp, kd, effort, lo, hi)
    model = spec.compile()
    if model.neq or model.nmocap:
        raise ValueError('No equality constraints, welds or mocap objects are permitted')
    data = mujoco.MjData(model)
    free = model.joint('object_free')
    if int(free.type[0]) != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError('Object must have six unactuated floating DOFs')
    obj = tracks.actors['object']; index = obj.link_names.index(root)
    adr = int(free.qposadr[0])
    data.qpos[adr:adr+3] = obj.positions[frame, index]
    data.qpos[adr+3:adr+7] = obj.quaternions_wxyz[frame, index]
    articulation = np.asarray(row['object_articulation'], float)
    data.qpos[model.joint('rotation').qposadr] = float(articulation[frame])
    qadr = np.array([int(model.joint(name).qposadr[0]) for name in all_joints], int)
    vadr = np.array([int(model.joint(name).dofadr[0]) for name in all_joints], int)
    data.qpos[qadr] = qinitial
    data.ctrl[:] = qinitial
    mujoco.mj_forward(model, data)
    verification = {}
    for actor_name in (['object', 'left', 'right'] if with_hands else ['object']):
        actor = tracks.actors[actor_name]
        errors = []; angles = []
        for i, name in enumerate(actor.link_names):
            body = model.body(name).id
            errors.append(np.linalg.norm(data.xpos[body] - actor.positions[frame, i]))
            angles.append((Rotation.from_quat(data.xquat[body], scalar_first=True).inv()
                           * Rotation.from_quat(actor.quaternions_wxyz[frame, i], scalar_first=True)).magnitude())
        verification[actor_name] = {'max_link_position_error_m': float(max(errors)),
            'max_link_rotation_error_rad': float(max(angles))}
        if max(errors) > 1e-5 or max(angles) > 1e-5:
            raise ValueError(f'MuJoCo initial FK disagrees with accepted replay: {actor_name} {verification[actor_name]}')
    masses = {}; inertias = {}
    input_urdfs = [objpath] + ([Path(replay['urdfs'][s]['path']) for s in ('left', 'right')] if with_hands else [])
    for link in [l for p in input_urdfs for l in ET.parse(p).getroot().findall('link')]:
        expected = float(link.find('inertial/mass').get('value'))
        actual = float(model.body_mass[model.body(link.get('name')).id])
        if not np.isclose(actual, expected, atol=1e-12, rtol=0):
            raise ValueError('Original asset mass changed during collision conversion')
        masses[link.get('name')] = actual
        node = link.find('inertial'); inertia = node.find('inertia')
        I = np.array([[float(inertia.get(k)) for k in ks] for ks in (
            ('ixx','ixy','ixz'),('ixy','iyy','iyz'),('ixz','iyz','izz'))])
        origin = node.find('origin'); attrs = {} if origin is None else origin.attrib
        R = Rotation.from_euler('xyz', np.fromstring(attrs.get('rpy','0 0 0'), sep=' ')).as_matrix()
        expected_I = R @ I @ R.T
        bid = model.body(link.get('name')).id
        actual_R = Rotation.from_quat(model.body_iquat[bid], scalar_first=True).as_matrix()
        actual_I = actual_R @ np.diag(model.body_inertia[bid]) @ actual_R.T
        error = float(np.abs(actual_I-expected_I).max())
        pos_error = float(np.abs(model.body_ipos[bid]-np.fromstring(attrs.get('xyz','0 0 0'),sep=' ')).max())
        # MuJoCo's small symmetric eigensolver is approximate, at ~1e-9 here.
        if error > 1e-8 or pos_error > 1e-10:
            raise ValueError(f'Original asset inertia or inertial origin changed: {link.get("name")} matrix_error={error} position_error={pos_error}')
        inertias[link.get('name')] = {'max_inertia_matrix_error_kg_m2': error,
                                     'inertial_origin_error_m': pos_error}
    meta = {'nq': model.nq, 'nv': model.nv, 'nu': model.nu, 'ngeom': model.ngeom,
        'object_free_joint': 'object_free', 'object_articulation_joint': 'rotation',
        'initial_fk_verification': verification, 'original_asset_masses_kg_preserved': masses,
        'original_asset_inertia_verification': inertias,
        'finger_joint_names': all_joints, 'source_joint_target_rad': qinitial,
        'open_joint_target_rad': qopen, 'effort_limits_Nm': efforts,
        'object_dofs_actuated': False, 'object_welded_or_mocap': False,
        'object_pose_updates_after_initialization': 0}
    if any(model.geom_contype[i] or model.geom_conaffinity[i] for i in range(model.ngeom) if model.geom_group[i] == 1):
        raise ValueError('Visual-only geometry must not collide')
    meta['visual_only_geoms_have_no_collision'] = True
    return spec, model, data, qadr, vadr, np.asarray(qinitial), np.asarray(qopen), np.asarray(efforts), meta


def run_condition(name, replay, tracks, row, collision, args):
    start = time.monotonic()
    spec, model, data, qa, va, source, opened, efforts, meta = build_model(
        replay, tracks, row, collision, args.source_frame, name != 'no_hands', args.dt, args.kp, args.kd)
    target = opened if name == 'open_fingers' else source
    spec.to_file(str(args.output / f'{name}.xml'))
    initial_qpos = data.qpos.copy()
    root = model.body('bottom').id
    objids = {model.body(n).id for n in tracks.actors['object'].link_names}
    handids = {s: {model.body(n).id for n in tracks.actors[s].link_names} if name != 'no_hands' else set() for s in ('left', 'right')}
    steps = round(args.duration / args.dt)
    rows = []; qrecords = []; vrecords = []; controls = []; torques = []
    total_contacts = {'left': 0, 'right': 0}; normal_impulse = {'left': 0., 'right': 0.}
    contact_steps = 0; bilateral_steps = 0; max_force = 0.; max_penetration = 0.; max_tracking = 0.
    max_actuator_fraction = 0.; saturated = 0
    mujoco.mj_forward(model, data)
    initial_counts, initial_normal, initial_force, initial_depth = contact_forces(model, data, objids, handids)
    initial_com = np.average(data.xipos[list(objids)], axis=0, weights=model.body_mass[list(objids)]).copy()
    for k in range(steps):
        if len(qa):
            data.ctrl[:] = target
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all() or abs(data.time - (k+1)*args.dt) > 1e-8:
            raise RuntimeError('Physics instability/reset detected')
        # Recompute contact forces consistently at current state, without state updates.
        mujoco.mj_forward(model, data)
        counts, normal, force, depth = contact_forces(model, data, objids, handids)
        for side in counts:
            total_contacts[side] += counts[side]
            normal_impulse[side] += normal[side]*args.dt
        contact_steps += int(sum(counts.values()) > 0)
        bilateral_steps += int(all(normal[s] > 1e-6 for s in ('left', 'right')))
        max_force = max(max_force, force); max_penetration = max(max_penetration, depth)
        if len(qa):
            saturated += int(np.any(np.abs(data.actuator_force) >= efforts*(1-1e-10)))
            max_tracking = max(max_tracking, float(np.abs(data.qpos[qa]-target).max()))
            max_actuator_fraction = max(max_actuator_fraction, float(np.max(np.abs(data.actuator_force)/efforts)))
            if max_actuator_fraction > 1+1e-8:
                raise RuntimeError('Original URDF actuator effort limit exceeded')
        com = np.average(data.xipos[list(objids)], axis=0, weights=model.body_mass[list(objids)])
        if k % args.record_every == 0 or k == steps-1:
            rows.append([data.time, *data.xpos[root], *com, counts['left'], counts['right'], normal['left'], normal['right'], force, depth])
            qrecords.append(data.qpos.copy()); vrecords.append(data.qvel.copy()); controls.append(data.ctrl.copy())
            torques.append(data.actuator_force.copy())
    warnings = {mujoco.mjtWarning(i).name: int(w.number) for i, w in enumerate(data.warning) if w.number}
    if warnings:
        raise RuntimeError(f'MuJoCo warnings: {warnings}')
    timeseries = args.output / f'{name}_trajectory.npz'
    np.savez_compressed(timeseries, records=np.asarray(rows), qpos=np.asarray(qrecords), qvel=np.asarray(vrecords),
                        control_target_rad=np.asarray(controls), actuator_torque_Nm=np.asarray(torques), initial_qpos=initial_qpos)
    delta = com-initial_com
    final_counts, final_normal, _, _ = contact_forces(model, data, objids, handids)
    return {'condition': name, 'status': 'COMPLETED_COMPONENT_DIAGNOSTIC', 'wall_seconds': time.monotonic()-start,
        'steps': steps, 'simulated_seconds': float(data.time), 'model': meta,
        'trajectory': {'path': str(timeseries.resolve()), 'sha256': sha256(timeseries),
            'record_columns': ['time_seconds', 'root_x', 'root_y', 'root_z', 'com_x', 'com_y', 'com_z',
                'left_contact_count', 'right_contact_count', 'left_normal_force_N', 'right_normal_force_N',
                'max_contact_force_N', 'max_contact_penetration_m']},
        'model_xml': {'path': str((args.output/f'{name}.xml').resolve()), 'sha256': sha256(args.output/f'{name}.xml')},
        'object_com_initial_m': initial_com.tolist(), 'object_com_final_m': com.tolist(),
        'object_com_displacement_m': delta.tolist(), 'object_com_downward_displacement_m': float(-delta[2]),
        'object_com_drift_norm_m': float(np.linalg.norm(delta)),
        'object_final_root_velocity': data.qvel[model.joint('object_free').dofadr[0]:model.joint('object_free').dofadr[0]+6].tolist(),
        'contact_steps': contact_steps, 'bilateral_positive_normal_force_steps': bilateral_steps,
        'initial_contact': {'counts': initial_counts, 'normal_forces_N': initial_normal,
            'maximum_force_N': initial_force, 'maximum_penetration_m': initial_depth},
        'summed_contact_instances': total_contacts, 'summed_normal_contact_impulse_Ns': normal_impulse,
        'maximum_contact_force_N': max_force, 'maximum_contact_penetration_m': max_penetration,
        'final_contact_count': final_counts, 'final_summed_normal_force_N': final_normal,
        'maximum_joint_target_error_rad': max_tracking if len(qa) else None,
        'final_joint_target_error_rms_rad': float(np.sqrt(np.mean((data.qpos[qa]-target)**2))) if len(qa) else None,
        'final_joint_source_error_rms_rad': float(np.sqrt(np.mean((data.qpos[qa]-source)**2))) if len(qa) else None,
        'max_actuator_effort_fraction': max_actuator_fraction, 'torque_saturated_steps': saturated,
        'warnings': warnings, 'dynamic_grasp_success': 'NOT_CERTIFIED',
        'personalized_goal_state_task_success': 'NOT_EVALUATED'}


def gravity_control_gate(condition, gravity, duration, dt):
    expected = -.5*float(gravity[2])*duration**2
    observed = condition['object_com_downward_displacement_m']
    tolerance = max(.005, abs(float(gravity[2]))*duration*dt*2)
    return {'status': 'PASS' if abs(observed-expected) <= tolerance and condition['contact_steps'] == 0 else 'FAIL',
        'expected_continuous_freefall_m': expected, 'observed_freefall_m': observed,
        'absolute_error_m': abs(observed-expected), 'tolerance_m': tolerance,
        'criterion_origin': 'analytic gravity-only COM acceleration; timestep integration tolerance'}


def controller_probe(replay, tracks, row, collision, args):
    """Separately check perturbed hands recover without contact or gravity loads."""
    spec, model, data, qa, va, source, opened, efforts, meta = build_model(
        replay, tracks, row, collision, args.source_frame, True, args.dt, args.kp, args.kd)
    model.opt.gravity[:] = 0
    object_ids = {model.body(n).id for n in tracks.actors['object'].link_names}
    for i in range(model.ngeom):
        if model.geom_bodyid[i] in object_ids:
            model.geom_contype[i] = 0; model.geom_conaffinity[i] = 0
    limits = np.array([model.jnt_range[model.joint(n).id] for n in meta['finger_joint_names']])
    data.qpos[qa] = np.clip(source+.02, limits[:,0], limits[:,1])
    data.ctrl[:] = source
    initial = float(np.sqrt(np.mean((data.qpos[qa]-source)**2)))
    maximum = initial; fraction = 0.; records = []
    for k in range(round(args.duration/args.dt)):
        mujoco.mj_step(model, data); mujoco.mj_forward(model, data)
        if data.ncon or not np.isfinite(data.qpos).all():
            raise ValueError('Isolated controller probe has contact or nonfinite state')
        error = float(np.sqrt(np.mean((data.qpos[qa]-source)**2)))
        maximum = max(maximum, error)
        fraction = max(fraction, float(np.max(np.abs(data.actuator_force)/efforts)))
        if k % args.record_every == 0:
            records.append([data.time, error, float(np.max(np.abs(data.actuator_force)/efforts))])
    final = float(np.sqrt(np.mean((data.qpos[qa]-source)**2)))
    if any(w.number for w in data.warning):
        raise ValueError('Controller probe generated MuJoCo warnings')
    path = args.output/'controller_probe.npz'; np.savez_compressed(path, records=np.asarray(records))
    return {'status': 'PASS' if final <= .002 and maximum <= initial*1.1 and fraction <= 1+1e-8 else 'FAIL',
        'description': 'Original hands and inertias; zero gravity, no object contact; +0.02rad initial perturbation clipped to limits.',
        'object_scope': 'Unrelated free object remains in compiled model but all its collision bits are zero; it cannot affect hands.',
        'controller': 'native affine PD with implicitfast velocity derivative and original URDF actuator force caps',
        'initial_rms_joint_error_rad': initial, 'maximum_rms_joint_error_rad': maximum,
        'final_rms_joint_error_rad': final, 'max_actuator_effort_fraction': fraction,
        'authored_stability_gate': 'final RMS<=0.002rad, max RMS<=1.1*initial, effort fraction<=1',
        'trajectory': {'path': str(path), 'sha256': sha256(path)}, 'no_contact': True,
        'task_success': 'NOT_EVALUATED'}


def plot_comparison(report, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for condition in report['conditions']:
        records = np.load(condition['trajectory']['path'])['records']
        t = np.r_[0., records[:,0]]
        fall = np.r_[0., condition['object_com_initial_m'][2]-records[:,6]]
        axes[0].plot(t, fall, label=condition['condition'].replace('_',' '))
        if condition['condition'] == 'source_finger_hold':
            axes[1].plot(t, fall*1000, color='tab:orange')
    axes[0].set(xlabel='Time (s)', ylabel='Object COM downward displacement (m)')
    axes[0].legend(); axes[1].set(xlabel='Time (s)', ylabel='Hold condition displacement (mm)')
    for ax in axes:
        ax.grid(alpha=.25)
    penetration = report['initial_collision_quality']['maximum_penetration_m']*1000
    fig.suptitle('Fixed-wrist CPU component diagnostic — NOT task success\n'
        f'Initial collision penetration {penetration:.1f} mm; authored gravity/friction; approximate convex parts', fontsize=11)
    path = output/'drop_comparison.png'; fig.savefig(path, dpi=160); plt.close(fig)
    return {'path': str(path), 'sha256': sha256(path)}


def run(args):
    start = time.monotonic()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'RUNNING', 'device': 'CPU', 'mujoco_version': mujoco.__version__,
        'script_sha256': sha256(__file__), 'personalized_goal_state_task_success': 'NOT_EVALUATED',
        'isaac_physics_success': 'NOT_EVALUATED', 'conditions': []}
    save(args.output/'diagnostic_evidence.json', report)
    try:
        replay_path = args.replay_evidence.resolve()
        tracks = load_motion_tracks(replay_path)
        if tracks.metadata['dataset'] != 'arctic' or tracks.metadata['sample_id'] != 's02/box_use_01':
            raise ValueError('This bounded pilot is restricted to the reviewed ARCTIC s02 box sample')
        if not 0 <= args.source_frame < tracks.frame_count:
            raise ValueError('Source frame outside accepted motion')
        replay = json.loads(replay_path.read_text())
        import pyarrow.parquet as pq
        source = next(Path(x['path']) for x in replay['source_files'] if x['sha256'] == tracks.metadata['source_motion_sha256'])
        row = pq.read_table(source).to_pylist()[0]
        objpath = verified(replay['urdfs']['object']['path'], replay['urdfs']['object']['sha256'])
        collision = validated_collision_report(args.collision_evidence, replay_path, objpath)
        asset_paths = {Path(u['path']).resolve() for u in replay['urdfs'].values()}
        for urdf in list(asset_paths):
            asset_paths.update((urdf.parent/m.get('filename')).resolve(strict=True)
                               for m in ET.parse(urdf).getroot().findall('.//mesh'))
        report['original_asset_hashes'] = [{'path': str(p), 'sha256': sha256(p)} for p in sorted(asset_paths)]
        report.update(dataset='arctic', sample_id=tracks.metadata['sample_id'], user_id=tracks.metadata['user_id'],
            source_frame=args.source_frame, source_sequence_frames=tracks.frame_count,
            selection='Deliberately selected from prior 60-frame proximity audit; not a random benchmark sample',
            accepted_replay={'path': str(replay_path), 'sha256': sha256(replay_path)},
            source_motion={'path': str(source.resolve()), 'sha256': sha256(source)},
            collision_evidence={'path': str(args.collision_evidence.resolve()), 'sha256': sha256(args.collision_evidence)},
            physics={'gravity_m_s2': [0,0,-9.81], 'gravity_provenance': 'authored world -Z; source world gravity calibration not verified',
                'duration_seconds': args.duration, 'timestep_seconds': args.dt, 'integrator': 'implicitfast',
                'kp_Nm_per_rad': args.kp, 'kd_Nm_s_per_rad': args.kd,
                'control_implementation': 'native MuJoCo affine PD; force capped by URDF effort; damping derivative integrated by implicitfast',
                'friction': [1.,.005,.0001], 'friction_provenance': 'authored MuJoCo default coefficients, not measured material values',
                'self_hand_collision': 'disabled via contact bitmasks; all hand-hand collisions disabled',
                'object_self_collision': 'disabled; no floor; only hand-object pairs enabled',
                'wrists': 'fixed externally at original source frame poses',
                'hand_collision_geometry': 'original URDF collision meshes, MuJoCo convex hulls; unmeasured hand collider fidelity',
                'object_collision_geometry': 'gated approximate CoACD parts; not ground truth',
                'object_mass_and_inertia': 'original authored asset parameters, not asserted as measured physical properties',
                'initial_state': 'identical object state; hand conditions both start at source joints, zero velocities',
                'open_target': 'zero joint position clipped to URDF limits, not a measured open-hand pose'},
            source_assets_modified=False, full_humanoid=False,
            limitations=['One deliberately chosen frame and one-second static-wrist component experiment.',
                'No source-object tracking or object actuation after initialization.',
                'Contact forces alone do not certify grasp, lift, manipulation, persona consistency or task success.',
                'No dynamic balance, arm controller, environment contacts or Isaac/PhysX validation.',
                'Friction, PD gains and gravity direction are authored assumptions; collisions and inertias are approximate.'])
        save(args.output/'diagnostic_evidence.json', report)
        report['controller_stability_probe'] = controller_probe(replay, tracks, row, collision, args)
        save(args.output/'diagnostic_evidence.json', report)
        if report['controller_stability_probe']['status'] != 'PASS':
            raise RuntimeError('Isolated hand controller stability probe failed')
        for condition in ('no_hands', 'source_finger_hold', 'open_fingers'):
            print(f'Running {condition}', flush=True)
            value = run_condition(condition, replay, tracks, row, collision, args)
            report['conditions'].append(value)
            save(args.output/'diagnostic_evidence.json', report)
            print(json.dumps({'condition': condition, 'fall_m': value['object_com_downward_displacement_m'],
                              'contact_steps': value['contact_steps'], 'wall_seconds': value['wall_seconds']}), flush=True)
        report['gravity_control'] = gravity_control_gate(report['conditions'][0], [0,0,-9.81], args.duration, args.dt)
        if report['gravity_control']['status'] != 'PASS':
            raise RuntimeError('No-hands gravity control failed')
        hold, opened = report['conditions'][1:]
        report['comparison'] = {'hold_fall_m': hold['object_com_downward_displacement_m'],
            'open_fall_m': opened['object_com_downward_displacement_m'],
            'open_minus_hold_fall_m': opened['object_com_downward_displacement_m']-hold['object_com_downward_displacement_m'],
            'causal_scope': 'difference under authored static-wrist PD conditions only; no benchmark success decision'}
        report['initial_collision_quality'] = {'status': 'PENETRATING_INITIAL_STATE',
            'maximum_penetration_m': hold['initial_contact']['maximum_penetration_m'],
            'consequence': 'Observed retention cannot certify a collision-free grasp; final support may be unilateral.'}
        for item in report['original_asset_hashes']:
            verified(item['path'], item['sha256'])
        report['original_assets_verified_unchanged_after_simulation'] = True
        report['comparison_plot'] = plot_comparison(report, args.output)
        report['status'] = 'COMPLETED_COMPONENT_DIAGNOSTIC'
    except Exception as exc:
        report.update(status='FAIL', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        raise
    finally:
        report['wall_seconds'] = time.monotonic()-start
        save(args.output/'diagnostic_evidence.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay-evidence', type=Path, required=True)
    p.add_argument('--collision-evidence', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--source-frame', type=int, default=346)
    p.add_argument('--duration', type=float, default=1.)
    p.add_argument('--dt', type=float, default=.0005)
    p.add_argument('--kp', type=float, default=5.)
    p.add_argument('--kd', type=float, default=.1)
    p.add_argument('--record-every', type=int, default=10)
    args = p.parse_args()
    if (not all(np.isfinite(x) for x in (args.duration,args.dt,args.kp,args.kd))
            or not 0 < args.duration <= 2 or not 0 < args.dt <= .001
            or not 0 < args.kp <= 20 or not 0 <= args.kd <= 2
            or args.record_every < 1 or round(args.duration/args.dt) > 20000
            or not np.isclose(args.duration/args.dt, round(args.duration/args.dt), rtol=0, atol=1e-8)):
        p.error('Require bounded finite parameters and integer simulation steps')
    result = run(args)
    print(json.dumps({'status': result['status'], 'evidence': str(args.output/'diagnostic_evidence.json')}))


if __name__ == '__main__':
    main()
