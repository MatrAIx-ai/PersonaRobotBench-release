"""Measured coarse food manipulation with an actuated Cartesian tool robot.

Reuses repository-authored coarse food meshes and breakable material bonds. The fixture and
four-axis tool stage are authored adaptations, NOT recovered human grasping or
continuum cutting. Only robot joint drives receive commands during simulation.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE_BYTES = Path(__file__).read_bytes()
SCOPE = "AUTHORED_CARTESIAN_TOOL_ROBOT_COARSE_BREAKABLE_MATERIAL"
ROBOT_HOME = np.array([0., -.15, .15, 0.], dtype=np.float32)
NATIVE_G1 = False
ADDITIONAL_RUNTIME_SOURCES = []


FOOD_GROUPS = {104: 'slice_potato', 113: 'peel_potato', 121: 'peel_cucumber', 122: 'slice_cucumber', 123: 'peel_potato', 126: 'peel_cucumber', 127: 'slice_cucumber', 128: 'peel_potato', 130: 'slice_bread', 131: 'peel_cucumber', 133: 'peel_potato', 135: 'slice_bread', 161: 'peel_cucumber', 164: 'slice_potato', 165: 'slice_bread', 168: 'peel_potato', 169: 'slice_potato', 170: 'slice_bread', 171: 'peel_cucumber', 173: 'peel_potato', 175: 'slice_bread', 181: 'peel_cucumber', 183: 'peel_potato'}
SLICING_CLIPS = tuple(n for n, group in FOOD_GROUPS.items() if group.startswith('slice_'))
PEELING_CLIPS = tuple(n for n, group in FOOD_GROUPS.items() if group.startswith('peel_'))
MEASURED_SLICING_CLIPS = tuple(n for n in SLICING_CLIPS if n != 127)
TERMINAL_CLIPS = tuple(n for n in FOOD_GROUPS if n not in (113, 127))
STRICT_MOUNTED_CLIPS = tuple(n for n in TERMINAL_CLIPS if n not in (104, 121))

MOUNTED_PARAMETER_CONTRACT = ('This mounted tool has no adjustable grasp. grip_scale is fixed at 1.0; '
    'it does not change force or contact. speed_scale changes motion duration. duration_s controls '
    'hold and observe only; motion primitives follow their measured geometry and nominal duration.')


def food_response_schema(clip, skills, targets):
    from v2d_autonomous_policy import schema
    result=schema(skills,['food'],targets)
    if clip in STRICT_MOUNTED_CLIPS:
        action=result['properties']['steps']['items']['properties']['action']
        action['properties']['grip_scale']={'type':'number','enum':[1.0]}
    return result


def peel_geometry(clip):
    if FOOD_GROUPS.get(clip) == 'peel_potato':
        return dict(core_radius=.03572, half_length=.0425, strip_radius=.0375,
                    count=16, blade_width=.010, source_center_z=.864)
    if FOOD_GROUPS.get(clip) == 'peel_cucumber':
        return dict(core_radius=.0235, half_length=.090, strip_radius=.0245,
                    count=16, blade_width=.006, source_center_z=.851)
    raise ValueError('Not a supported peeling clip')


def peel_path(clip):
    geometry=peel_geometry(clip);half=geometry['half_length']
    return dict(retract_y=-half-.1075, start_y=-half-.0575, end_y=half+.0725,
                contact_seconds=1.5*(2*half+.13)/.215)


def slice_geometry(clip):
    # Dimensions from the unchanged source USD Food cylinders (local Y axis).
    if FOOD_GROUPS.get(clip) == 'slice_potato':
        return dict(radius=.038, half_thickness=.00475, count=8, center_z=.864,
                    rail_offset=.048, blade_width=.080, cut_z=-.021,
                    slot_start=-.28, slot_spacing=.100)
    if clip in (122, 127):
        return dict(radius=.025, half_thickness=.00725, count=12, center_z=.851,
                    rail_offset=.035, blade_width=.040, cut_z=-.008,
                    slot_start=-.34, slot_spacing=.075)
    if FOOD_GROUPS.get(clip) == 'slice_bread':
        return dict(half_extents=[.0475,.01475,.045], half_thickness=.01475, count=6,
                    center_z=.871, rail_offset=.060, blade_width=.100, cut_z=-.028,
                    slot_start=-.23, slot_spacing=.120)
    raise ValueError('Not a supported slicing clip')


def ordered_slice_names(objects):
    names = sorted(objects, key=lambda name: (objects[name]['position'][1], name))
    # Nearly coincident Y positions occur when thin slices stack. Tiny solver
    # jitter must not send the lower slice outward through the upper one.
    # Assign the higher slice the outward slot on its side of the board.
    groups = []
    for name in names:
        if not groups or objects[name]['position'][1]-objects[groups[-1][0]]['position'][1] > .002:
            groups.append([name])
        else:
            groups[-1].append(name)
    ordered = []
    for group in groups:
        high_side = np.mean([objects[n]['position'][1] for n in group]) >= .07
        ordered.extend(sorted(group, key=lambda n: (
            objects[n]['position'][2] if high_side else -objects[n]['position'][2], n)))
    return ordered


def slice_tool_profile(clip, thin=False):
    """Declared mounted-tool geometry; food geometry and task rules stay fixed."""
    if thin and clip!=122:raise ValueError('Thin-blade experiment is scoped to clip 122')
    return dict(width_m=slice_geometry(clip)['blade_width'],height_m=.035,
                thickness_m=.0002 if thin else .004,
                push_offset_m=.00025 if thin else .003,
                scope='Authored blade collider and approach offset; physical cutting and separation require validation')


def slice_separation_tool_profile(clip, *, thin=False, dual=False):
    if dual and (clip != 122 or thin):
        raise ValueError('Dual tool requires clip 122 with the original cutting blade')
    profile = slice_tool_profile(clip, thin or dual)
    return dict(profile, wrist_offset_m=[.09 if dual else 0., 0., 0.],
                collider='separator' if dual else 'blade')


def slice_tool_target(point, center, profile):
    """Translate a desired tool-center position into the existing wrist frame."""
    return np.asarray(point, float)-np.asarray(center, float)-np.asarray(profile['wrist_offset_m'], float)


def slice_destination(clip, target, objects):
    geometry = slice_geometry(clip)
    index = (ordered_slice_names(objects).index(target) if clip in MEASURED_SLICING_CLIPS
             else int(target.rsplit('_', 1)[1]))
    return geometry['slot_start'] + index*geometry['slot_spacing']


def separation_order(clip, objects=None):
    n = slice_geometry(clip)['count']
    if clip in MEASURED_SLICING_CLIPS and objects is not None:
        names = ordered_slice_names(objects)
        return names[:n//2] + names[n//2:][::-1]
    return [f'food_segment_{i:02d}' for i in [*range(n//2), *range(n-1, n//2-1, -1)]]


def slice_slot_obstacles(clip, objects):
    """Report observed obstacles to a slot, without predicting contact dynamics.

    A target with a passing gap can still block another target's destination.
    The model must therefore see all pieces, not only the failing gap IDs.
    Missing measured orientations are not replaced with an assumed pose.
    """
    from scipy.spatial.transform import Rotation
    if not objects or any('quaternion_wxyz' not in obj for obj in objects.values()):
        return dict(available=False, reason='Measured piece orientation unavailable')
    bounds={}
    for name,obj in objects.items():
        quat=obj['quaternion_wxyz'];rot=Rotation.from_quat([*quat[1:],quat[0]]).as_matrix()
        bounds[name]=(np.asarray(obj['position']),slice_world_extents(clip,rot))
    slots={}
    for name,(pos,extent) in bounds.items():
        destination=pos.copy();destination[1]=slice_destination(clip,name,objects)
        conflicts={}
        for other,(other_pos,other_extent) in bounds.items():
            if other==name:continue
            gap=np.abs(destination-other_pos)-extent-other_extent
            if float(np.max(gap))<.003:conflicts[other]=float(np.max(gap))
        slots[name]=dict(destination_y_m=float(destination[1]),measured_center_y_m=float(pos[1]),
                         current_world_half_extents_m=extent.tolist(),
                         destination_conflicts=conflicts)
    return dict(available=True,version='measured_static_aabb_slot_obstacles_v1',
                planning_clearance_m=.003,slots=slots,
                limitation='Static AABB estimate using current poses; not a success or physical reachability check')


def episode_seconds(clip):
    return 140 if clip in PEELING_CLIPS else 240 if FOOD_GROUPS[clip] == 'slice_cucumber' else 180


@contextmanager
def push_effort_limit(robot, limit_n):
    """Limit only the robot's Y drive during a push; never apply food forces.

    The caller retracts the blade before the previous limit is restored. A
    failed runtime readback aborts the trial instead of claiming force control.
    """
    if limit_n is None:
        yield None
        return
    limit=float(limit_n)
    if not np.isfinite(limit) or not .1<=limit<=20.:
        raise ValueError('Push drive force limit must be in [0.1, 20] N')
    names=['drive_y']
    old=np.asarray(robot.get_max_efforts(joint_names=names),dtype=np.float32).copy()
    if old.shape!=(1,1) or not np.isfinite(old).all() or old[0,0]<=0:
        raise RuntimeError('Invalid measured drive force limit')
    requested=np.minimum(old,np.float32(limit))
    try:
        robot.set_max_efforts(requested,joint_names=names)
        measured=np.asarray(robot.get_max_efforts(joint_names=names),dtype=float)
        if measured.shape!=(1,1) or not np.isfinite(measured).all() or not np.allclose(measured,requested,rtol=1e-6,atol=1e-7):
            raise RuntimeError('Push drive limit readback mismatch')
        yield dict(joint='drive_y',previous_limit_n=float(old[0,0]),applied_limit_n=float(measured[0,0]),
                   scope='Actuator force limit; not a bound on all contact impulses')
    finally:
        robot.set_max_efforts(old,joint_names=names)


def separation_action_history(events, names):
    """Summarize actual actions across the episode, beyond the last-12 window.

    A previously successful push can be disturbed by a later contact. This
    history never replaces current measured gaps or recommends a next target.
    """
    rows={name:dict(attempts=0,successful_returns=0,last_status=None,last_event_index=None)
          for name in names}
    unavailable=0
    for index,event in enumerate(events):
        action=event.get('action')
        if not isinstance(action,dict):
            unavailable+=1
            continue
        if action.get('skill')!='separate_slice':continue
        target=action.get('target')
        if target not in rows:raise ValueError('Recorded separation target is not in measured scene')
        row=rows[target];status=event.get('result',{}).get('status')
        row['attempts']+=1;row['successful_returns']+=int(status=='success')
        row.update(last_status=status,last_event_index=event.get('index',index))
    return dict(pieces=rows,unavailable_legacy_events=unavailable,
        scope='Recorded action returns only; current measured geometry determines task success. No reference sequence.')


def slice_separation_preflight(clip, target, objects, *, thin_blade=False):
    """Conservative measured path check; never changes objects or task scores.

    Reject a straight push through a piece in front. Blade insertion contacts
    are reported separately: the existing wedge primitive intentionally makes
    contact there. Neither estimate predicts rolling or certifies execution.
    """
    from scipy.spatial.transform import Rotation
    if target not in objects or not objects:
        return dict(available=False, allowed=False, reason='Missing measured target')
    bounds={}
    for name,obj in objects.items():
        p=np.asarray(obj.get('position',[]),float);q=np.asarray(obj.get('quaternion_wxyz',[]),float)
        if p.shape!=(3,) or q.shape!=(4,) or not np.isfinite(np.r_[p,q]).all() or abs(np.linalg.norm(q)-1)>.001:
            return dict(available=False,allowed=False,reason='Missing or invalid measured piece pose')
        rot=Rotation.from_quat(np.r_[q[1:],q[0]]).as_matrix()
        bounds[name]=(p,slice_world_extents(clip,rot))
    pos,extent=bounds[target];desired=float(slice_destination(clip,target,objects))
    sign=1 if desired>pos[1] else -1
    end=pos.copy();end[1]=desired
    low=np.minimum(pos,end)-extent;high=np.maximum(pos,end)+extent
    push_conflicts=[];insert_conflicts=[]
    geometry=slice_tool_profile(clip,thin_blade)
    blade=np.array([pos[0],pos[1]-sign*(extent[1]+geometry['push_offset_m']),
                    max(.8245,float(pos[2]-extent[2]+.001))+.0175])
    if FOOD_GROUPS[clip] in ('slice_potato','slice_bread'):blade[0]=.7
    blade_extent=np.array([geometry['width_m']/2,geometry['thickness_m']/2,.0175])
    for name,(other,other_extent) in bounds.items():
        if name==target:continue
        # Objects behind a departing target are not in its forward push path.
        forward=sign*(other[1]-pos[1])>0
        overlap=np.minimum(high,other+other_extent)-np.maximum(low,other-other_extent)
        if forward and np.all(overlap>1e-5):push_conflicts.append(name)
        overlap=np.minimum(blade+blade_extent,other+other_extent)-np.maximum(blade-blade_extent,other-other_extent)
        if np.all(overlap>1e-5):insert_conflicts.append(name)
    # Existing authored board bounds; this is a motion gate, not a weaker
    # replacement for the original material-retention or separation checks.
    supported=bool(.52<pos[0]<.88 and -.38<pos[1]<.52 and .79<pos[2]<.98)
    return dict(available=True,allowed=bool(supported and not push_conflicts),
        target=target,destination_y_m=desired,target_in_work_area=supported,
        push_conflicts=push_conflicts,insertion_conflicts=insert_conflicts,
        scope='Measured forward push gate; insertion contacts diagnostic only. No rolling prediction or task success claim')


def slice_insertion_preflight(clip, target, objects, *, thin_blade=False):
    """Reject insertion through a higher neighboring piece, using measured poses.

    Same-height wedge contacts remain available. This geometric estimate does
    not prove support relations, predict rolling, or select a model action.
    """
    base=slice_separation_preflight(clip,target,objects,thin_blade=thin_blade)
    if not base['available']:return dict(available=False,allowed=False,reason=base['reason'])
    dz=.005
    raised=[name for name in base['insertion_conflicts']
            if objects[name]['position'][2]-objects[target]['position'][2]>dz]
    return dict(available=True,allowed=bool(base['target_in_work_area'] and not raised),
        target=target,target_in_work_area=base['target_in_work_area'],
        elevated_insertion_conflicts=raised,height_difference_margin_m=dz,
        scope='Measured insertion risk only; no task-score changes or automatic alternative action')


def reference_separation_with_insertion_checks(env, max_passes=4):
    """Bounded physical reference controller; never called by the model loop."""
    executed=0;reason='pass_limit'
    for round_index in range(max_passes):
        pending=set(env.names)
        while pending:
            if env.check()['outcome']=='PASS':
                return dict(executed_actions=executed,rounds=round_index+1,stop_reason='measured_task_pass')
            if len(env.events)>=65 or env.time+6.1>episode_seconds(env.args.clip):
                return dict(executed_actions=executed,rounds=round_index+1,stop_reason='action_or_time_budget')
            objects=env.trace[-1]['objects']
            candidates=[name for name in separation_order(env.args.clip,objects)
                        if name in pending and (round_index==0 or name in env.remaining())]
            if not candidates:break
            thin=getattr(env.args,'slice_thin_blade',False)
            clear=[name for name in candidates if slice_insertion_preflight(env.args.clip,name,objects,thin_blade=thin)['allowed']]
            if not clear:
                return dict(executed_actions=executed,rounds=round_index+1,stop_reason='no_clear_insertion',
                    blockers={n:slice_insertion_preflight(env.args.clip,n,objects,thin_blade=thin) for n in candidates})
            target=clear[0];pending.remove(target);start=env.time
            action=dict(skill='separate_slice',target=target,speed_scale=1.)
            result=env.execute(action);executed+=1
            env.events.append(dict(index=len(env.events),start_s=start,end_s=env.time,action=action,result=result))
            print('FOOD_SEPARATE',target,json.dumps(result),flush=True)
        if env.check()['outcome']=='PASS':
            return dict(executed_actions=executed,rounds=round_index+1,stop_reason='measured_task_pass')
    return dict(executed_actions=executed,rounds=max_passes,stop_reason=reason)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def cylinder_world_extents(rotation, radius=.025, half_thickness=.00725):
    """Exact support bounds of the source cylinder (axis local Y)."""
    r=np.asarray(rotation)
    return radius*np.sqrt(r[:,0]**2+r[:,2]**2)+half_thickness*np.abs(r[:,1])


def slice_world_extents(clip, rotation):
    """Conservative exact AABB support of this clip's source collider."""
    geometry=slice_geometry(clip)
    if FOOD_GROUPS[clip] == 'slice_bread':
        return np.abs(np.asarray(rotation)) @ np.asarray(geometry['half_extents'])
    return cylinder_world_extents(rotation, geometry['radius'], geometry['half_thickness'])


def build_scene(stage, clip, out, *, thin_blade=False, dual_tool=False):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    group = FOOD_GROUPS[clip]
    source = ROOT / "motion_player/task_models/groups" / group
    spec = json.loads((source / "scene.json").read_text())
    stage.GetRootLayer().subLayerPaths = [str(source / "initial.usda")]
    stage.OverridePrim("/World/Robot").SetActive(False)
    stage.OverridePrim("/World/Objects/knife").SetActive(False)
    UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath("/World/Objects/cutting_board")).GetKinematicEnabledAttr().Set(True)

    def body(path, position, size=None, color=(.15, .4, .65), mass=.3):
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        x = UsdGeom.Xformable(prim)
        x.AddTranslateOp().Set(Gf.Vec3d(*position))
        x.AddOrientOp().Set(Gf.Quatf(1))
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
        if size:
            shape = UsdGeom.Cube.Define(stage, path + "/shape")
            shape.CreateSizeAttr(1.)
            shape.AddScaleOp().Set(Gf.Vec3f(*size))
            shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        return prim

    geometry = slice_geometry(clip) if clip in SLICING_CLIPS else None
    tool_profile = slice_tool_profile(clip,thin_blade) if geometry is not None else None
    separation_profile = slice_separation_tool_profile(clip,thin=thin_blade,dual=dual_tool) if geometry is not None else None
    if dual_tool and geometry is None:raise ValueError('Dual tool requires clip 122')
    peeling = peel_geometry(clip) if clip in PEELING_CLIPS else None
    if geometry is not None:
        names = [n for n in spec['objects'] if n.startswith('food_segment_')]
        if len(names) != geometry['count']: raise ValueError('Unexpected source slice count')
        for name in names:
            if FOOD_GROUPS[clip] == 'slice_bread':
                food=UsdGeom.Cube(stage.GetPrimAtPath(spec['objects'][name]['path']+'/Crust'))
                size=np.asarray(food.GetPrim().GetAttribute('xformOp:scale').Get())*food.GetSizeAttr().Get()
                if not np.allclose(size,2*np.asarray(geometry['half_extents'])):
                    raise ValueError('Source bread box geometry differs from measured adapter')
            else:
                food = UsdGeom.Cylinder(stage.GetPrimAtPath(spec['objects'][name]['path']+'/Food'))
                if not (np.isclose(food.GetRadiusAttr().Get(), geometry['radius']) and
                        np.isclose(food.GetHeightAttr().Get(), 2*geometry['half_thickness'])):
                    raise ValueError('Source cylinder geometry differs from measured adapter')
    center = np.array([.7, .07, 1.05 if clip in PEELING_CLIPS else geometry['center_z']])
    if clip in PEELING_CLIPS:
        core=UsdGeom.Cylinder(stage.GetPrimAtPath('/World/Objects/food_core/Core'))
        if not (np.isclose(core.GetRadiusAttr().Get(),peeling['core_radius']) and
                np.isclose(core.GetHeightAttr().Get(),2*peeling['half_length'])):
            raise ValueError('Source core geometry differs from peeling adapter')
        strips=[n for n in spec['objects'] if n.startswith('peel_strip_')]
        if len(strips)!=peeling['count']:raise ValueError('Unexpected source peel count')
        source_center=np.array(spec['objects']['food_core']['initial_position'])
        for name in strips:
            delta=np.array(spec['objects'][name]['initial_position'])-source_center
            if not np.isclose(np.linalg.norm(delta[[0,2]]),peeling['strip_radius']):
                raise ValueError('Source peel radius differs from adapter')
        dz = center[2] - source_center[2]
        for name, obj in spec["objects"].items():
            if name == "food_core" or name.startswith("peel_strip_"):
                pos = np.array(obj["initial_position"]) + [0, 0, dz]
                stage.GetPrimAtPath(obj["path"]).GetAttribute("xformOp:translate").Set(Gf.Vec3d(*pos))
                obj["initial_position"] = pos.tolist()
        fixed = UsdPhysics.FixedJoint.Define(stage, "/World/Workholding/core_clamp")
        fixed.CreateBody1Rel().SetTargets(["/World/Objects/food_core"])
        fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(*center))
        # Visible fixed clamp supports the food at its unscored end face.
        clamp = body("/World/Workholding/clamp", center + [0, peeling['half_length']+.0475, -.06], [.06, .035, .16], (.35, .4, .45))
        UsdPhysics.RigidBodyAPI(clamp).CreateKinematicEnabledAttr(True)
    else:
        # PhysX joint pairs otherwise remain collision-filtered after fracture.
        # The bonded slices start with a real 0.5 mm gap, so explicitly keep
        # neighboring bodies collidable throughout the entire episode.
        for bond in spec['material_bonds']:
            UsdPhysics.Joint(stage.GetPrimAtPath(bond['path'])).CreateCollisionEnabledAttr(True)
        # Authored long sorting board gives the detached rigid slices room to
        # separate even when they topple flat. This is declared fixture geometry,
        # not a change to the original food-material thresholds.
        stage.GetPrimAtPath('/World/Objects/cutting_board/Board').GetAttribute('xformOp:scale').Set(Gf.Vec3f(.36,.90,.024))
        # A narrow fixed channel prevents rolling while retaining food dynamics.
        for i, x in enumerate([.7 - geometry['rail_offset'], .7 + geometry['rail_offset']]):
            rail = body(f"/World/Workholding/rail{i}", [x, .07, .835], [.012, .86, .022], (.3, .32, .35))
            UsdPhysics.RigidBodyAPI(rail).CreateKinematicEnabledAttr(True)
        if clip in MEASURED_SLICING_CLIPS:
            # The round potato pieces can roll beyond a commanded push after
            # contact ends. Fixed, visible end stops keep the sorting board
            # bounded without commanding food poses, velocities or material.
            for i, y in enumerate([-.374, .514]):
                stop = body(f'/World/Workholding/end_stop{i}', [.7, y, .864], [.36, .012, .080], (.3, .32, .35))
                UsdPhysics.RigidBodyAPI(stop).CreateKinematicEnabledAttr(True)

    robot_center = center + ROBOT_HOME[:3]
    base = body("/World/ToolRobot/base", robot_center, None)
    UsdPhysics.ArticulationRootAPI.Apply(base)
    fixed = UsdPhysics.FixedJoint.Define(stage, "/World/ToolRobot/base_fixed")
    fixed.CreateBody1Rel().SetTargets([base.GetPath()])
    fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(*robot_center))
    last = base
    for name, axis in [("x", "X"), ("y", "Y"), ("z", "Z"), ("wrist", "Y")]:
        current = body("/World/ToolRobot/" + name, robot_center, None)
        joint_type = UsdPhysics.RevoluteJoint if name == "wrist" else UsdPhysics.PrismaticJoint
        joint = joint_type.Define(stage, "/World/ToolRobot/drive_" + name)
        joint.CreateBody0Rel().SetTargets([last.GetPath()])
        joint.CreateBody1Rel().SetTargets([current.GetPath()])
        joint.CreateAxisAttr(axis)
        joint.CreateLowerLimitAttr(-181 if name == "wrist" else -.6)
        joint.CreateUpperLimitAttr(181 if name == "wrist" else .6)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular" if name == "wrist" else "linear")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(10000. if name == "wrist" else (200000. if clip in PEELING_CLIPS else 20000.))
        drive.CreateDampingAttr(400. if name == "wrist" else (1800. if clip in PEELING_CLIPS else 250.))
        drive.CreateMaxForceAttr(200. if clip in PEELING_CLIPS or name=="wrist" else 20.)
        last = current
    # Tool is rigidly installed in the wrist, as on a Cartesian food machine.
    # No acquisition success is claimed for this deliberately scoped fixture.
    blade = UsdGeom.Cube.Define(stage, "/World/ToolRobot/wrist/blade")
    blade.CreateSizeAttr(1.)
    blade.AddScaleOp().Set(Gf.Vec3f(*([peeling['blade_width'], .004, .0015] if clip in PEELING_CLIPS else [tool_profile['width_m'],tool_profile['thickness_m'],tool_profile['height_m']])))
    blade.CreateDisplayColorAttr([Gf.Vec3f(.7, .76, .81)])
    UsdPhysics.CollisionAPI.Apply(blade.GetPrim())
    if dual_tool:
        # Both colliders remain physically present for the entire episode.
        # The wrist translates to align the chosen tool; no geometry switches.
        separator = UsdGeom.Cube.Define(stage, '/World/ToolRobot/wrist/separator')
        separator.CreateSizeAttr(1.)
        separator.AddTranslateOp().Set(Gf.Vec3d(*separation_profile['wrist_offset_m']))
        separator.AddScaleOp().Set(Gf.Vec3f(separation_profile['width_m'],separation_profile['thickness_m'],separation_profile['height_m']))
        separator.CreateDisplayColorAttr([Gf.Vec3f(.7,.76,.81)])
        UsdPhysics.CollisionAPI.Apply(separator.GetPrim())
        bar=UsdGeom.Cube.Define(stage,'/World/ToolRobot/wrist/tool_bar')
        bar.CreateSizeAttr(1.)
        bar.AddTranslateOp().Set(Gf.Vec3d(.045,0.,.035))
        bar.AddScaleOp().Set(Gf.Vec3f(.13,.018,.012))
        bar.CreateDisplayColorAttr([Gf.Vec3f(.1,.18,.22)])
    handle = UsdGeom.Cube.Define(stage, "/World/ToolRobot/wrist/handle")
    handle.CreateSizeAttr(1.)
    handle.AddTranslateOp().Set(Gf.Vec3d(-.06, 0, .025))
    handle.AddScaleOp().Set(Gf.Vec3f(.09, .018, .022))
    handle.CreateDisplayColorAttr([Gf.Vec3f(.10, .18, .22)])
    # Handle is visual-only: the explicit blade is the sole tool collider.
    for path,offset,size,color in [
        ('/World/ToolRobot/base/mount',[.18,0,.04],[.055,.12,.22],[.20,.25,.31]),
        ('/World/ToolRobot/x/carriage',[.10,0,.10],[.20,.025,.025],[.45,.50,.55]),
        ('/World/ToolRobot/y/carriage',[.07,0,.07],[.025,.30,.025],[.45,.50,.55]),
        ('/World/ToolRobot/z/carriage',[.07,0,.04],[.025,.025,.16],[.45,.50,.55]),
        ('/World/ToolRobot/wrist/motor',[-.10,0,.025],[.045,.045,.045],[.13,.32,.48])]:
        shape=UsdGeom.Cube.Define(stage,path);shape.CreateSizeAttr(1.)
        shape.AddTranslateOp().Set(Gf.Vec3d(*offset));shape.AddScaleOp().Set(Gf.Vec3f(*size));shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(32)
            prim.CreateAttribute("physxRigidBody:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(8)
            if clip in SLICING_CLIPS:
                prim.CreateAttribute("physxRigidBody:enableSpeculativeCCD", Sdf.ValueTypeNames.Bool).Set(True)
            if clip in SLICING_CLIPS and str(prim.GetPath()).startswith("/World/Objects/food_segment_"):
                # Bound solver depenetration correction for 12 g pieces; no body
                # pose/velocity commands are applied during execution.
                prim.CreateAttribute("physxRigidBody:maxDepenetrationVelocity", Sdf.ValueTypeNames.Float).Set(.5)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.0003 if FOOD_GROUPS[clip] == 'peel_potato' else .0001)
            prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
    stage.GetRootLayer().Save()
    stage.Flatten().Export(str(out / "initial_flattened.usda"))
    sample = next(s for s in json.loads((ROOT / "motion_player/index.json").read_text())["samples"] if s["number"] == clip)
    spec.update(slice_geometry=geometry, tool_profile=tool_profile, separation_tool_profile=separation_profile, peel_geometry=peeling, number=clip, source_sample=sample, task_group=group, checker="food_peeling" if clip in PEELING_CLIPS else "food_slicing", goals={},
                source_scene=str(source.relative_to(ROOT)), scope=SCOPE, robot_embodiment="four_axis_actuated_cartesian_tool_stage",
                tool_attachment="rigidly installed wrist blade; no human grasp/acquisition claim", fixture="fixed core clamp" if clip in PEELING_CLIPS else ("authored 0.90 m sorting board, side channel and fixed end stops" if clip in MEASURED_SLICING_CLIPS else "authored 0.90 m sorting board and anti-roll channel"))
    if dual_tool:spec['tool_attachment']='Two fixed wrist colliders: original 4 mm cutting blade and 0.2 mm separator 90 mm to its right; no geometry switching or tool acquisition claim'
    write_json(out / "scene.json", spec)
    return spec, center


class FoodEnvironment:
    def __init__(self, args, app, stage, spec, center, telemetry=None):
        import omni.physx
        from omni.physx.bindings._physx import SimulationEvent
        from pxr import PhysicsSchemaTools
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation, RigidPrim

        self.args, self.app, self.stage, self.spec, self.center = args, app, stage, spec, center
        self.telemetry = telemetry
        self.dt = 1 / 480
        self.time, self.counter = 0., 0
        self.trace, self.frames, self.events, self.break_events = [], [], [], []
        self.broken = set()
        self.label = "reset"
        self.persona_hold_s = 0.
        self.stationary_hold_run_s = 0.
        self.last_measured_joints = None
        self.peak_tool_contact_N = 0.
        self.first_contact_time = None
        self.actions_processed = []
        self.world = World(physics_dt=self.dt, rendering_dt=self.dt, physics_prim_path="/World/Physics", device="cpu")
        self.robot = self.world.scene.add(Articulation("/World/ToolRobot", name="tool_robot"))
        self.names = [n for n in spec["objects"] if n not in ("knife", "cutting_board")]
        self.body = self.world.scene.add(RigidPrim([spec["objects"][n]["path"] for n in self.names], name="food", reset_xform_properties=False,
                            track_contact_forces=True, contact_filter_prim_paths_expr=[["/World/ToolRobot/wrist"] for _ in self.names], max_contact_count=16384))

        def on_event(event):
            if event.type == int(SimulationEvent.JOINT_BREAK):
                path = str(PhysicsSchemaTools.decodeSdfPath(*event.payload["jointPath"]))
                self.broken.add(path)
                entry=dict(t=self.time,path=path,phase=self.label,source='PhysX_JOINT_BREAK_event')
                if hasattr(self,'joint_names'):
                    entry['measured_tool_position_m']=(self.center+ROBOT_HOME[:3]+self.robot.get_joint_positions()[0][:3]).tolist()
                self.break_events.append(entry)
                if self.telemetry is not None:
                    self.telemetry.write(dict(kind='joint_break', event=entry))
                if self.first_contact_time is None:self.first_contact_time=self.time

        self.subscription = omni.physx.get_physx_interface().get_simulation_event_stream_v2().create_subscription_to_pop(on_event)
        self.world.reset()
        self.joint_names = list(self.robot.dof_names)
        self.command = ROBOT_HOME.copy()
        # Initialization only; every post-reset action uses physical joint drives.
        self.robot.set_joint_positions((self.command-ROBOT_HOME)[None])
        self.robot.set_joint_velocities(np.zeros((1, 4), np.float32))
        self.robot.set_joint_position_targets((self.command-ROBOT_HOME)[None])
        self.sim = omni.physx.get_physx_simulation_interface()
        self.move(self.command, .8, "initial_settle")
        self.initial = copy.deepcopy(self.frames[-1])
        self.initial_broken = list(self.broken)

    def advance(self, q):
        self.robot.set_joint_position_targets((np.asarray(q, np.float32)-ROBOT_HOME)[None])
        self.sim.simulate(self.dt, self.time)
        self.sim.fetch_results()
        self.time += self.dt
        self.counter += 1
        force=np.linalg.norm(np.asarray(self.body.get_contact_force_matrix(dt=self.dt)),axis=-1)
        peak=float(force.max())
        self.peak_tool_contact_N=max(self.peak_tool_contact_N,peak)
        if peak>.01 and self.label!="initial_settle" and self.first_contact_time is None:self.first_contact_time=self.time
        measured=self.robot.get_joint_positions()[0]
        if self.telemetry is not None:
            self.telemetry.write(dict(kind='step', step=self.counter, t=self.time,
                phase=self.label, joints=measured.tolist(), joint_dtype=str(measured.dtype),
                contact_peak_N=peak))
        stable=self.last_measured_joints is not None and np.max(np.abs(measured[:3]-self.last_measured_joints[:3]))/self.dt<.001 and abs(measured[3]-self.last_measured_joints[3])/self.dt<.01
        if self.label=="hold" and self.first_contact_time is None and stable:
            self.stationary_hold_run_s+=self.dt
            self.persona_hold_s=max(self.persona_hold_s,self.stationary_hold_run_s)
        else:self.stationary_hold_run_s=0.
        self.last_measured_joints=measured.copy()
        if self.counter % 8 == 0:
            # Fetch event stream without advancing physics a second time.
            self.sim.get_simulation_event_stream_v2().pump() if hasattr(self.sim, "get_simulation_event_stream_v2") else None
            self.sample()

    def sample(self):
        from scipy.spatial.transform import Rotation
        from task_material_metrics import slice_components
        from interaction_scoring import signal

        positions, quaternions = self.body.get_world_poses()
        velocities = self.body.get_velocities()
        contact = np.linalg.norm(np.asarray(self.body.get_contact_force_matrix(dt=self.dt)), axis=-1).sum(axis=1)
        assert np.isfinite(np.r_[positions.ravel(), quaternions.ravel(), velocities.ravel(), contact]).all()
        objects = {n: dict(position=np.asarray(p).tolist(), quaternion_wxyz=np.asarray(q).tolist(), velocity=np.asarray(v).tolist(), tool_contact_N=float(f))
                   for n, p, q, v, f in zip(self.names, positions, quaternions, velocities, contact)}
        if self.telemetry is not None:
            self.telemetry.write(dict(kind='sample_contact', t=self.time, phase=self.label,
                contact_peak_N=float(max(contact, default=0))))
        if max(contact, default=0) > .01 and self.label != "initial_settle" and self.first_contact_time is None:
            self.first_contact_time = self.time
        if self.args.clip in PEELING_CLIPS:
            core = np.array(objects["food_core"]["position"])
            eligible = []
            for bond in self.spec["material_bonds"]:
                n = bond["objects"][1]
                initial = np.array(self.spec["objects"][n]["initial_position"]) - self.center
                measured = np.array(objects[n]["position"]) - core
                # Both physical bond break and actual geometric displacement are required.
                if bond["path"] in self.broken and np.linalg.norm(measured-initial) >= .01:
                    eligible.append(n)
            peeled = len(eligible)/peel_geometry(self.args.clip)['count']
            core_in_fixture = np.linalg.norm(core-self.center) < .01
            retained = float(core_in_fixture)
            measurements = {"peeled_fraction": signal(peeled, "1"), "retained_fraction": signal(retained, "1")}
            material = dict(peeled_fraction=peeled, detached_skin_ids=eligible, retained_fraction=retained)
        else:
            topology = slice_components(self.spec, self.broken)
            # Conservative world-axis separation of bounding boxes containing
            # measured oriented source colliders. Positive gap certifies separation;
            # overlap is never treated as proof of separation.
            boxes = {}
            for n in self.names:
                q = objects[n]["quaternion_wxyz"]
                r = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
                boxes[n] = (np.array(objects[n]["position"]), r)
            centers=np.array([boxes[n][0] for n in self.names])
            geometry=slice_geometry(self.args.clip)
            extents=np.array([slice_world_extents(self.args.clip,boxes[n][1]) for n in self.names])
            pair_gaps=np.maximum(0.,(np.abs(centers[:,None]-centers[None,:])-extents[:,None]-extents[None,:]).max(axis=2))
            indexes={n:i for i,n in enumerate(self.names)}
            def box_gap(a,b):return float(pair_gaps[indexes[a],indexes[b]])
            components = {}
            for component in topology["components"]:
                others = [n for n in self.names if n not in component]
                gap = min([box_gap(a,b) for a in component for b in others], default=0.)
                components["+".join(sorted(component))] = dict(thickness_m=2*geometry['half_thickness']*len(component), gap_m=gap)
            retained = sum(.52 < objects[n]["position"][0] < .88 and -.38 < objects[n]["position"][1] < .52 and .79 < objects[n]["position"][2] < .98 for n in self.names)/len(self.names)
            material = dict(components=components, uncut_fraction=topology["uncut_fraction"], retained_fraction=retained)
            measurements = {"cut_state": signal(material, "1")}
        row = dict(t=self.time, phase=self.label, joint_positions_rad=self.robot.get_joint_positions()[0].tolist(), objects=objects,
                   broken_joint_paths=sorted(self.broken), material=material, contact_max_N=float(max(contact, default=0.)))
        self.trace.append(row)
        self.frames.append(dict(t=self.time, measurements=measurements))
        return row

    def move(self, q, seconds, label):
        self.label = label
        start = self.command.copy()
        target = np.asarray(q, dtype=np.float32)
        for i in range(max(1, round(seconds/self.dt))):
            w=min(1., (i+1)*self.dt/seconds);w=w*w*(3-2*w)
            self.advance(start*(1-w)+target*w)
        self.command=target.copy()

    def observe(self):
        r=self.trace[-1]
        decisions_used=len(self.planner.decisions) if hasattr(self,'planner') else 0
        observation = dict(time_s=self.time, clip_id=self.args.clip, task=self.spec["task_group"], scope=SCOPE,
                    episode_sim_budget_s=episode_seconds(self.args.clip),remaining_sim_seconds=max(0.,episode_seconds(self.args.clip)-self.time),
                    remaining_model_decisions=self.args.max_decisions-decisions_used,remaining_actions=65-len(self.events),
                    primitive_nominal_cost_seconds={"peel_strip":(1.9+peel_path(self.args.clip)["contact_seconds"] if self.args.clip in PEELING_CLIPS else 3.4),"cut_seam":dict(no_wedge=2.7,with_wedge=3.6),"separate_slice":6.1,"hold_or_observe":"requested duration_s"},
                    motion_speed_contract="Motion skill time equals nominal cost / speed_scale; hold and observe use duration_s.",
                    material=r["material"], broken_joint_count=len(self.broken), remaining_targets=self.remaining(),
                    robot_joint_positions=r["joint_positions_rad"], qualifying_persona_hold_s=self.persona_hold_s,
                    first_tool_contact_time_s=self.first_contact_time, executed_target_order=self.actions_processed,
                    preferred_separation_order=separation_order(self.args.clip,r['objects']) if self.args.clip in MEASURED_SLICING_CLIPS else [f'food_segment_{i:02d}' for i in [*range(6),*range(11,5,-1)]] if self.args.clip==127 else [],
                    last_tool_contact_N=r["contact_max_N"], finished_task_checker=self.check()["outcome"],
                    persona=dict(id=self.args.persona, source="designed_explicit_preference_not_source_identity",
                                 instruction=("Pause at least 2 seconds before the first food contact; process peel strips in increasing index order, or cut the food from low Y to high Y." if self.args.persona=="A" else
                                 "Do not deliberately pause before first food contact; process peel strips in decreasing index order, or cut the food from high Y to low Y.")))
        if self.args.clip in MEASURED_SLICING_CLIPS:
            observation['piece_positions_m']={name:obj['position'] for name,obj in r['objects'].items()}
            observation['separation_action_history']=separation_action_history(self.events,r['objects'])
            observation['slot_obstacles']=slice_slot_obstacles(self.args.clip,r['objects'])
            if getattr(self.args,'slice_path_guard',False):
                observation['separation_path_checks']={n:slice_separation_preflight(self.args.clip,n,r['objects'],thin_blade=getattr(self.args,'slice_thin_blade',False)) for n in self.names}
            if getattr(self.args,'slice_insertion_guard',False):
                observation['insertion_checks']={n:slice_insertion_preflight(self.args.clip,n,r['objects'],thin_blade=getattr(self.args,'slice_thin_blade',False)) for n in self.names}
            observation['tool_profile']=slice_tool_profile(self.args.clip,getattr(self.args,'slice_thin_blade',False))
            observation['separation_tool_profile']=slice_separation_tool_profile(self.args.clip,thin=getattr(self.args,'slice_thin_blade',False),dual=getattr(self.args,'slice_dual_tool',False))
            if getattr(self.args,'slice_push_force_limit_n',None) is not None:
                observation['push_actuator']={'joint':'drive_y','maximum_effort_n':self.args.slice_push_force_limit_n,
                    'phase':'separation contact and retraction','scope':'Robot actuator limit, not a guarantee about all contact forces'}
            observation['remaining_seam_y_m']={
                f'seam_{i:02d}':float(np.mean([r['objects'][name]['position'][1] for name in bond['objects']]))
                for i,bond in enumerate(self.spec.get('material_bonds',[])) if bond['path'] not in self.broken}
        if self.args.clip in STRICT_MOUNTED_CLIPS:
            observation['action_parameter_contract']=MOUNTED_PARAMETER_CONTRACT
        return observation

    def remaining(self):
        if self.args.clip in PEELING_CLIPS:
            detached=set(self.trace[-1]["material"]["detached_skin_ids"])
            return [n for n in self.names if n.startswith("peel_strip_") and n not in detached]
        seams=[f"seam_{i:02d}" for i,b in enumerate(self.spec["material_bonds"]) if b["path"] not in self.broken]
        if seams:return seams
        return [name for name,piece in self.trace[-1]['material']['components'].items() if '+' not in name and piece['gap_m']<.001]

    def check(self):
        from interaction_scoring import score
        config=json.loads((ROOT / "success_check/configs/task_configs/actionsense" / (self.spec["source_sample"]["sample_id"]+".json")).read_text())
        result, bound, data=score(self.spec, config, self.initial if hasattr(self,"initial") else self.frames[0], self.frames)
        return result

    def terminal_evidence(self):
        """The original measured goal and persona gates, without a new action."""
        task = self.check()
        if task['outcome'] != 'PASS':return None
        persona = self.persona_check()
        if persona['outcome'] != 'PASS':return None
        max_speed=max(float(np.linalg.norm(o['velocity'][:3])) for row in self.trace for o in row['objects'].values())
        max_distance=max(float(np.linalg.norm(np.asarray(o['position'])-self.center)) for row in self.trace for o in row['objects'].values())
        if max_speed>20. or max_distance>5.:return None
        return dict(contract='measured_task_and_designed_persona_v1',
            task_checker=task,persona_checker=persona,
            physics_health=dict(max_food_linear_speed_m_s=max_speed,max_food_distance_from_initial_center_m=max_distance,runaway_dynamics=False),
            source_persona='NOT VALIDATED',model_done_implied=False)

    def execute(self, action):
        if self.args.clip in STRICT_MOUNTED_CLIPS and action.get('grip_scale',1.)!=1.:
            return dict(status='failed',reason='Mounted tool has no adjustable grasp; grip_scale must be 1.0')
        skill=action["skill"]
        if skill=="done":return dict(status="success",finished=True,task_checker=self.check())
        if skill in ("observe","hold"):
            duration=float(action["duration_s"])
            self.move(self.command,duration,skill)
            return dict(status="success",qualifying_persona_hold_s=self.persona_hold_s)
        target=action["target"]
        valid_spread=self.args.clip in SLICING_CLIPS and skill=="separate_slice" and len(self.broken)==len(self.spec["material_bonds"]) and target in self.names
        if target not in self.remaining() and not valid_spread:return dict(status="failed",reason="Target absent or already processed; inspect remaining_targets")
        if skill not in ("peel_strip","cut_seam","separate_slice"):return dict(status="failed",reason="Unknown tool skill")
        speed=float(action["speed_scale"])
        before=len(self.broken)
        if self.args.clip in PEELING_CLIPS and skill=="peel_strip":
            index=int(target.rsplit("_",1)[1]);geometry=peel_geometry(self.args.clip);path=peel_path(self.args.clip);angle=index*2*math.pi/geometry["count"]
            wrist=(angle+math.pi)%(2*math.pi)-math.pi
            radial=np.array([math.sin(angle),0,math.cos(angle)])
            # Travel away from food before wrist/index changes.
            q=self.command.copy();q[1]=path["retract_y"]
            self.move(q,.5/speed,"peel_retract")
            q=np.r_[radial*geometry["strip_radius"],wrist];q[1]=path["start_y"]
            self.move(q,.7/speed,"peel_align_"+target)
            q[1]=path["end_y"]
            self.move(q,path["contact_seconds"]/speed,"peel_contact_"+target)
            q[1]=path["retract_y"]
            self.move(q,.7/speed,"peel_retract")
        elif self.args.clip in SLICING_CLIPS and skill=="cut_seam":
            index=int(target.rsplit("_",1)[1])
            bond=self.spec['material_bonds'][index]
            points=[np.array(self.trace[-1]['objects'][name]['position']) for name in bond['objects']]
            middle=(points[0]+points[1])/2-self.center
            q=self.command.copy();q[2]=.10
            self.move(q,.4/speed,"cut_retract")
            q=np.array([middle[0],middle[1],.10,0.]);self.move(q,.4/speed,"cut_align_"+target)
            q[2]=slice_geometry(self.args.clip)['cut_z'];self.move(q,1.4/speed,"cut_contact_"+target)
            if bond["path"] not in self.broken:
                # A force-limited blunt blade can press two rigid slices equally;
                # a short physical lateral wedge stroke creates differential load.
                q[1]+=.003;self.move(q,.45/speed,"cut_contact_"+target)
                q[1]-=.006;self.move(q,.45/speed,"cut_contact_"+target)
            q[2]=.10;self.move(q,.5/speed,"cut_retract")
        elif self.args.clip in SLICING_CLIPS and skill=="separate_slice":
            if getattr(self.args,'slice_insertion_guard',False):
                insertion=slice_insertion_preflight(self.args.clip,target,self.trace[-1]['objects'],thin_blade=getattr(self.args,'slice_thin_blade',False))
                if not insertion['allowed']:
                    return dict(status='failed',reason='Blade insertion intersects a higher piece, or target is unavailable; no tool motion executed',
                        insertion_check=insertion,feedback='Reobserve the measured insertion conflicts and choose another executable action.')
            if getattr(self.args,'slice_path_guard',False):
                gate=slice_separation_preflight(self.args.clip,target,self.trace[-1]['objects'],thin_blade=getattr(self.args,'slice_thin_blade',False))
                if not gate['allowed']:
                    return dict(status='failed',reason='Measured separation path is obstructed or unavailable; no tool motion executed',
                                preflight=gate,feedback='Reobserve current piece poses and choose a physically clear action.')
            from scipy.spatial.transform import Rotation
            index=int(target.rsplit('_',1)[1]);obj=self.trace[-1]['objects'][target]
            pos=np.array(obj['position']);quat=obj['quaternion_wxyz']
            rot=Rotation.from_quat([*quat[1:],quat[0]]).as_matrix()
            geometry=slice_geometry(self.args.clip)
            separation_profile=slice_separation_tool_profile(self.args.clip,thin=getattr(self.args,'slice_thin_blade',False),dual=getattr(self.args,'slice_dual_tool',False))
            tool_offset=separation_profile['push_offset_m']
            extent=float(slice_world_extents(self.args.clip,rot)[1])
            desired=slice_destination(self.args.clip,target,self.trace[-1]['objects'])
            sign=1 if desired>pos[1] else -1
            q=self.command.copy();q[2]=.12;self.move(q,.4/speed,'spread_retract')
            tool_point=np.array([pos[0],pos[1]-sign*(extent+tool_offset),self.center[2]+.12])
            q=np.r_[slice_tool_target(tool_point,self.center,separation_profile),0.]
            # Potato segments may touch a rail after toppling. Following their
            # lateral center would place the wider blade on top of that rail,
            # preventing insertion. Keep the blade in the authored clear lane.
            if FOOD_GROUPS[self.args.clip] in ('slice_potato','slice_bread'):q[0]=0.
            self.move(q,.5/speed,'spread_align_'+target)
            # Start above this particular piece's measured bottom. For a
            # stacked upper slice this avoids pushing the lower slice too.
            bottom=max(.8245,float(pos[2]-slice_world_extents(self.args.clip,rot)[2]+.001))
            q[2]=bottom+.0175-self.center[2]
            self.move(q,.7/speed,'spread_insert_'+target)
            limit=getattr(self.args,'slice_push_force_limit_n',None)
            with push_effort_limit(self.robot,limit) as force_receipt:
                start=q.copy();seconds=4./speed;self.label='spread_contact_'+target
                for step in range(round(seconds/self.dt)):
                    live=self.trace[-1]['objects'][target];quat=live['quaternion_wxyz']
                    live_rot=Rotation.from_quat([*quat[1:],quat[0]]).as_matrix()
                    live_extent=slice_world_extents(self.args.clip,live_rot)
                    w=min(1.,(step+1)*self.dt/seconds);w=w*w*(3-2*w)
                    goal=start.copy()
                    goal[1]=start[1]+w*(desired-self.center[1]-sign*(live_extent[1]+tool_offset)-start[1])
                    goal[2]=max(.8245,float(live['position'][2]-live_extent[2]+.001))+.0175-self.center[2]
                    # Physical position targets follow measured geometry with a
                    # bounded tool velocity; food receives no state commands.
                    q+=np.clip(goal-q,-.18*self.dt,.18*self.dt)
                    self.advance(q)
                self.command=q.copy()
                q[2]=.12;self.move(q,.5/speed,'spread_retract')
            gap=self.trace[-1]['material']['components'].get(target,{}).get('gap_m',0.)
            result=dict(status='success' if gap>=.001 else 'failed',measured_gap_m=gap,remaining_targets=self.remaining())
            if force_receipt is not None:result['push_actuator']=force_receipt
            return result
        else:return dict(status="failed",reason="Skill does not apply to this task")
        if len(self.broken)>before:self.actions_processed.append(target)
        return dict(status="success" if len(self.broken)>before else "failed", newly_broken_joints=len(self.broken)-before, remaining_targets=self.remaining(), material=self.trace[-1]["material"])

    def record(self, events):
        self.events=events
        write_json(self.args.out/"execution_events.json",events)

    def persona_check(self):
        # Order is derived solely from actual physical bond-break events.
        groups={}
        for event in self.break_events:
            if '/MaterialBonds/' not in event['path']:continue
            name=event['path'].rsplit('/',1)[1]
            index=int(name.rsplit('_',1)[1]) if self.args.clip in PEELING_CLIPS else int(name.split('__')[0].rsplit('_',1)[1])
            groups.setdefault(event['t'],[]).append(index)
        unique=[]
        for _,ids in sorted(groups.items()):unique.extend(sorted(ids,reverse=self.args.persona=='B'))
        order=unique==sorted(unique,reverse=self.args.persona=="B")
        cut_positions=[]
        if self.args.clip in SLICING_CLIPS:
            # A cut may propagate into a neighboring material bond. Score the
            # measured location of actual irreversible cutting strokes, not the
            # order in which PhysX delivers adjacent fracture callbacks.
            strokes={}
            for event in self.break_events:
                if event['phase'].startswith('cut_contact_') and event.get('measured_tool_position_m'):
                    strokes.setdefault(event['phase'],[]).append(event['measured_tool_position_m'][1])
            cut_positions=[float(np.mean(v)) for v in strokes.values()]
            delta=np.diff(cut_positions)
            order=bool(len(cut_positions)>0 and (np.all(delta>=-.001) if self.args.persona=='A' else np.all(delta<=.001)))
        hold=self.persona_hold_s>=1.98 if self.args.persona=="A" else self.persona_hold_s<.25
        passed=self.check()["outcome"]=="PASS" and order and hold and len(unique)>0
        return dict(outcome="PASS" if passed else "FAIL", source="designed_explicit_preference_not_source_identity", hold_s=self.persona_hold_s, order=unique, measured_cut_stroke_y_m=cut_positions,
                    order_evidence='Skin: PhysX joint-break indices. Slicing: measured blade Y at irreversible fracture strokes; adjacent fracture propagation is not a separate commanded cut.',order_pass=order,hold_pass=hold)


def runtime_extra_args():
    values=json.loads(os.environ.get('PRB_ISAAC_EXTRA_ARGS_JSON', '[]'))
    if not isinstance(values,list) or any(not isinstance(v,str) for v in values):
        raise ValueError('PRB_ISAAC_EXTRA_ARGS_JSON must contain a JSON string array')
    return values


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--clip",type=int,choices=sorted(FOOD_GROUPS),required=True)
    parser.add_argument("--mode",choices=["reference","no-action","wrong-action","wrong-persona","astra"],required=True)
    parser.add_argument("--persona",choices=["A","B"],default="A")
    parser.add_argument("--planner-spool",type=Path)
    parser.add_argument("--max-decisions",type=int,default=15)
    parser.add_argument('--slice-path-guard',action='store_true',help='Reject forward push paths obstructed by another slice; original task scoring is unchanged')
    parser.add_argument('--slice-insertion-guard',action='store_true',help='Reject blade insertion through higher neighboring pieces')
    parser.add_argument('--slice-push-force-limit-n',type=float,help='Optional Y-drive force limit during separation contact and retraction; task thresholds unchanged')
    parser.add_argument('--slice-thin-blade',action='store_true',help='Clip 122 experiment: 0.2 mm blade with matching measured-pose insertion offset')
    parser.add_argument('--slice-dual-tool',action='store_true',help='Clip 122 experiment: original cutter plus fixed thin separator; both retain physical collision')
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.slice_thin_blade and args.clip!=122:parser.error('--slice-thin-blade is scoped to clip 122')
    if args.slice_dual_tool and (args.clip!=122 or args.slice_thin_blade or args.slice_path_guard or args.slice_insertion_guard):
        parser.error('--slice-dual-tool requires clip 122; separate blade guards have not been validated for two colliders')
    if args.slice_push_force_limit_n is not None:
        if args.clip not in SLICING_CLIPS or not math.isfinite(args.slice_push_force_limit_n) or not .1<=args.slice_push_force_limit_n<=20.:
            parser.error('--slice-push-force-limit-n requires slicing and a limit in [0.1, 20] N')
    from component_source_context import load_context, attach_context
    source_context = load_context(ROOT,args.clip) if args.mode=='astra' else None
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"driver_snapshot.py").write_bytes(SOURCE_BYTES)
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=int(os.getenv("ISAAC_GPU_INDEX","1")),physics_gpu=int(os.getenv("ISAAC_PHYSICS_GPU_INDEX",os.getenv("ISAAC_GPU_INDEX","1"))),limit_cpu_threads=8,create_new_stage=False,
                           extra_args=["--/app/vulkan=true","--/renderer/multiGpu/enabled=false","--/renderer/asyncInit=false"]+runtime_extra_args()))
    report=dict(parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},scope=SCOPE,
                status="FAIL",object_pose_updates_after_reset=0,manual_joint_breaks=0,food_external_forces=0,
                source_code_sha256=hashlib.sha256(SOURCE_BYTES).hexdigest(),
                runtime=dict(active_gpu=int(os.getenv('ISAAC_GPU_INDEX','1')),physics_gpu=int(os.getenv('ISAAC_PHYSICS_GPU_INDEX',os.getenv('ISAAC_GPU_INDEX','1'))),extra_args=runtime_extra_args()))
    env=None;planner=None;telemetry=None
    try:
        import omni.usd
        from pxr import Usd
        path=args.out/"initial.usda"
        stage=Usd.Stage.CreateNew(str(path));spec,center=build_scene(stage,args.clip,args.out,thin_blade=args.slice_thin_blade,dual_tool=args.slice_dual_tool)
        ctx=omni.usd.get_context();ctx.open_stage(str(path));stage=ctx.get_stage()
        for _ in range(8):app.update()
        from food_fullrate_trace import FullRateTrace
        telemetry=FullRateTrace(args.out/'fullrate_observation.jsonl.gz', args.clip,
                               **({'native_g1': True} if NATIVE_G1 else {}))
        env=FoodEnvironment(args,app,stage,spec,center,telemetry=telemetry)
        report["initial_broken_joints"]=env.initial_broken
        if env.initial_broken:raise RuntimeError("Food broke during initial settling; invalid episode")
        if args.mode=="astra":
            from v2d_autonomous_policy import AutonomousPlanner,run_loop
            if not args.planner_spool:raise ValueError("--planner-spool required")
            skills=["observe","hold","done","peel_strip"] if args.clip in PEELING_CLIPS else ['observe','hold','done','cut_seam','separate_slice']
            targets=env.remaining()+([] if args.clip in PEELING_CLIPS else list(env.names))
            task=dict(key=f'v2d_clip{args.clip}_food_components',clip_id=args.clip,instruction=spec["source_sample"]["action"],scope=SCOPE,robot_embodiment=spec["robot_embodiment"],
                      persona=env.observe()["persona"],skill_contract="Select individual remaining strip/seam targets. After all cucumber bonds are cut, use separate_slice on remaining food_segment targets to achieve the physical gap. Process all twelve slice targets once in observation preferred_separation_order, including temporarily separated pieces; then retry remaining_targets if needed. This avoids disturbing an already sorted neighbor; subsequent spreading order is not the persona material-processing order. Tool moves use joint drives and physical contact. Check measured outcomes; retry/replan if failed. hold before processing implements the persona pause. done ends the episode.",
                      success_criteria=json.loads((ROOT/"success_check/configs/task_group_configs/actionsense"/(spec["task_group"]+".json")).read_text()))
            if FOOD_GROUPS[args.clip] == 'slice_potato':
                task['skill_contract'] = ('Choose individual remaining seam targets and inspect the measured result. '
                    'After all material bonds break, separate_slice physically moves an observed piece toward its '
                    'board slot assigned by its current measured position order along Y. Neighboring pieces '
                    'may be disturbed; reobserve and retry as needed. '
                    'Only physical tool contact changes food state. hold before contact implements the explicit '
                    'persona pause. An observe action yields for replanning and discards later actions in that batch; '
                    'a failed action also yields. Batch actions only when safe. '
                    'The environment stops automatically once the original task and designed-persona checkers '
                    'both pass their measured stable window and the existing runaway check passes. '
                    'This is recorded as goal_reached, separately from a model-issued done. '
                    'done may end the episode earlier, but does not imply success.')
                task['termination_contract']='measured_task_and_designed_persona_v1'
            if FOOD_GROUPS[args.clip] == 'peel_cucumber':
                task['skill_contract']=('Select remaining peel_strip targets from measured state. '
                    'The mounted peeler follows the cucumber strip radius and full source length; '
                    'only physical contact detaches skin. Observe yields for replanning; failed '
                    'actions discard the rest of the batch. Follow the explicit persona order '
                    'and precontact pause. Task AND designed-persona success over the original '
                    'stable window, with the existing runaway gate, ends the episode as goal_reached; '
                    'a model-issued done ends earlier but does not imply success.')
                task['termination_contract']='measured_task_and_designed_persona_v1'
            if args.clip in MEASURED_SLICING_CLIPS and FOOD_GROUPS[args.clip] != 'slice_potato':
                task['skill_contract']=('Choose remaining cut seams in the explicit persona direction. '
                    'After cutting, separate_slice moves a piece toward a slot assigned by its current '
                    'measured Y position, not its original numeric ID. Use the observed preferred_separation_order '
                    'and reobserve when neighboring pieces change position. Only physical tool contact '
                    'changes food state; hold before contact implements the explicit persona pause.')
                task['skill_contract'] += (' Observe yields for replanning and discards later actions in the batch; '
                    'a failed action also yields. The environment stops as goal_reached when the original task '
                    'AND designed-persona checkers pass their measured stable window and the existing runaway '
                    'gate passes. This terminal condition is separate from a model-issued done.')
                task['termination_contract']='measured_task_and_designed_persona_v1'
            if FOOD_GROUPS[args.clip] == 'peel_potato' and args.clip != 113:
                task['skill_contract']=('Select remaining peel_strip targets from measured state. '
                    'The mounted peeler follows the potato strip radius and full source length; '
                    'only physical contact detaches skin. Observe yields for replanning; failed '
                    'actions discard the rest of the batch. Follow the explicit persona order '
                    'and precontact pause. Task AND designed-persona success over the original '
                    'stable window, with the existing runaway gate, ends the episode as goal_reached; '
                    'a model-issued done ends earlier but does not imply success.')
                task['termination_contract']='measured_task_and_designed_persona_v1'
            if args.clip in STRICT_MOUNTED_CLIPS:task['action_parameter_contract']=MOUNTED_PARAMETER_CONTRACT
            if args.clip in MEASURED_SLICING_CLIPS:
                task['skill_contract'] += (
                    ' remaining_seam_y_m gives current measured seam locations: numeric seam IDs can cease '
                    'to follow spatial order after contact. slot_obstacles reports current oriented-piece '
                    'bounds and static conflicts at each assigned destination. A piece with a passing gap '
                    'may still block another destination, and separate_slice accepts any piece after all '
                    'bonds break. Use current measurements to decide the next action; these estimates do '
                    'not predict rolling or certify success.')
                task['skill_contract'] += (' separation_action_history summarizes each piece\'s actual push attempts '
                    'over the whole episode, beyond the recent execution_history window. A successful earlier '
                    'push can be disturbed by later contact; always assess current gaps and obstacles.')
                if args.slice_path_guard:
                    task['skill_contract'] += (' separation_path_checks gives static measured forward push conflicts and '
                        'diagnostic insertion contacts. Forward-obstructed separate_slice actions are rejected before tool motion. This gate does not '
                        'choose another action, move another piece, or certify task completion.')
                if args.slice_insertion_guard:
                    task['skill_contract'] += (' insertion_checks reports higher pieces intersecting the blade insertion '
                        'volume. An obstructed action is rejected without tool motion. The model must choose its '
                        'next action from measured state; no reference controller is run as a fallback.')
            task=attach_context(task,source_context)
            planner=AutonomousPlanner(args.planner_spool,task,food_response_schema(args.clip,skills,targets),max_decisions=args.max_decisions)
            env.planner=planner
            report["loop"]=run_loop(env,planner,max_actions=65,max_sim_seconds=episode_seconds(args.clip),
                terminal_check=env.terminal_evidence if args.clip in TERMINAL_CLIPS else None)
            report['termination_reason']=report['loop']['status']
            report["astra_decisions"]=planner.decisions
        elif args.mode in ("reference","wrong-persona"):
            execution_persona=args.persona if args.mode=='reference' else ('B' if args.persona=='A' else 'A')
            if execution_persona=="A":env.execute(dict(skill="hold",duration_s=2.1))
            targets=env.remaining()
            if globals().get('NATIVE_G1', False):
                targets=env.auxiliary_control_targets(targets)
            if execution_persona=="B":targets=targets[::-1]
            for target in targets:
                result=env.execute(dict(skill="peel_strip" if args.clip in PEELING_CLIPS else "cut_seam",target=target,speed_scale=1.))
                env.events.append(dict(action=target,result=result));print("FOOD_ACTION",target,json.dumps(result),flush=True)
            if args.clip in SLICING_CLIPS and args.slice_insertion_guard:
                report['reference_separation']=reference_separation_with_insertion_checks(env)
            elif args.clip in SLICING_CLIPS:
                spread_order=separation_order(args.clip)
                for pass_index in range(2):
                    if args.clip in MEASURED_SLICING_CLIPS:
                        spread_order=separation_order(args.clip,env.trace[-1]['objects'])
                    for target in spread_order:
                        if len(env.broken)==len(spec['material_bonds']) and (pass_index==0 or target in env.remaining()):
                            result=env.execute(dict(skill='separate_slice',target=target,speed_scale=1.))
                            env.events.append(dict(action=target,result=result));print('FOOD_SEPARATE',target,json.dumps(result),flush=True)
        elif args.mode=="wrong-action":
            # Same-length physical motion away from food. No material commands.
            for _ in range(4):
                env.move([.20,-.13,.15,0.],.5,"wrong_action_air_sweep")
                env.move([.22,.13,.15,0.],.5,"wrong_action_air_sweep")
        if not (args.mode=='astra' and args.clip in TERMINAL_CLIPS):
            env.move(env.command,1.,"completion_window")
        max_speed=max(float(np.linalg.norm(o["velocity"][:3])) for row in env.trace for o in row["objects"].values())
        max_distance=max(float(np.linalg.norm(np.asarray(o["position"])-env.center)) for row in env.trace for o in row["objects"].values())
        physics_health=dict(max_food_linear_speed_m_s=max_speed,max_food_distance_from_initial_center_m=max_distance,runaway_dynamics=max_speed>20. or max_distance>5.)
        report.update(status="EXECUTED",physics_validation="FAIL_RUNAWAY_DYNAMICS" if physics_health["runaway_dynamics"] else "PASS",physics_health=physics_health,task_checker=env.check(),persona_checker=env.persona_check(),
                      final_material=env.trace[-1]["material"],joint_break_count=len(env.broken),
                      max_tool_contact_N=env.peak_tool_contact_N,joint_names=env.joint_names,joint_units=['rad']*len(env.joint_names) if NATIVE_G1 else ["m","m","m","rad"],
                      source_sample=spec["source_sample"],robot_embodiment=spec["robot_embodiment"],fixture=spec["fixture"],
                      final_sim_seconds=env.time)
    except Exception as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc());print(report["traceback"],flush=True)
        if isinstance(exc,RuntimeError) and str(exc)=='Astra decision budget exhausted; no scripted fallback':
            report.update(status='EXECUTED',termination_reason='decision_limit',loop=dict(status='decision_limit',events=env.events))
    finally:
        if planner is not None:
            report['astra_decisions']=planner.decisions
            planner.close("failed" if report.get("error") else "completed")
        if env is not None:
            for name,data in [("trace.json",env.trace),("measurements.json",env.frames),("joint_break_events.json",env.break_events),("execution_events.json",env.events)]:write_json(args.out/name,data)
            # A model decision cap is an executed trial, not missing evidence.
            # Save the actual terminal state even when run_loop raises; do not
            # move the robot or add a completion window after that exception.
            if 'task_checker' not in report and env.trace:
                try:
                    max_speed=max(float(np.linalg.norm(o['velocity'][:3])) for row in env.trace for o in row['objects'].values())
                    max_distance=max(float(np.linalg.norm(np.asarray(o['position'])-env.center)) for row in env.trace for o in row['objects'].values())
                    runaway=max_speed>20. or max_distance>5.
                    report.update(physics_validation='FAIL_RUNAWAY_DYNAMICS' if runaway else 'PASS',
                        physics_health=dict(max_food_linear_speed_m_s=max_speed,max_food_distance_from_initial_center_m=max_distance,runaway_dynamics=runaway),
                        task_checker=env.check(),persona_checker=env.persona_check(),final_material=env.trace[-1]['material'],
                        joint_break_count=len(env.broken),max_tool_contact_N=env.peak_tool_contact_N,
                        joint_names=env.joint_names,joint_units=['rad']*len(env.joint_names) if NATIVE_G1 else ['m','m','m','rad'],source_sample=env.spec['source_sample'],
                        robot_embodiment=env.spec['robot_embodiment'],fixture=env.spec['fixture'],final_sim_seconds=env.time)
                except Exception as scoring_exc:
                    report['terminal_scoring_error']=repr(scoring_exc)
        if telemetry is not None:
            report['fullrate_observation']=telemetry.close(
                env is not None and report.get('status')=='EXECUTED' and not report.get('error')
                and not report.get('terminal_scoring_error'))
        if env is not None:
            report.update(physics_steps=env.counter,first_tool_contact_time_s=env.first_contact_time)
            if NATIVE_G1:
                report['native_g1_control'] = dict(paths=env.g1_paths,
                    measured_joints=len(env.joint_names), tool_pose_commands_after_reset=0,
                    robot_obstacle_peak_N=env.unintended_contact_peak_N,
                    robot_obstacle_peak_pair=env.unintended_contact_peak_pair,
                    raw_physx_contact_pairs=list(env.raw_contact_pairs.values()),
                    raw_physx_contact_report_error=env.contact_report_error,
                    body_readbacks='Actual native robot rigid-body poses, stored in trace.json',
                    mount_scope='Fixed native left palm attachment; no grasp acquisition claim')
        if ADDITIONAL_RUNTIME_SOURCES:
            report['additional_runtime_sources'] = {}
            for path in ADDITIONAL_RUNTIME_SOURCES:
                target=args.out/('runtime_'+path.name)
                target.write_bytes(path.read_bytes())
                report['additional_runtime_sources'][path.name] = hashlib.sha256(target.read_bytes()).hexdigest()
        write_json(args.out/"verification.json",report)
        print("FOOD_RESULT",json.dumps(report),flush=True)
        app.close()
    return 1 if report.get("error") else 0


if __name__=="__main__":raise SystemExit(main())
