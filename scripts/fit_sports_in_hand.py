"""Object-only initial hand contact candidates, not a grasp/success certificate.

Native spheres are checked against robot convex collision hull surfaces directly.
No stands, launch velocities, finger edits, attachment joints or source edits.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from pxr import Usd, UsdGeom, UsdPhysics, Gf
from fit_sports_initial_contact import source_for, robot_solids
from fit_racket_scene_objects import fingerprint, matrix_pose
from audit_initial_prop_overlaps import solid_points


def surface(shape):
    mesh = ConvexHull(shape['points'])
    return mesh.equations, shape['points'][mesh.simplices]


def distance(point, geometry):
    """Exact distance to convex solid via triangles and their finite edges."""
    planes, triangles = geometry
    if np.max(planes[:, :3] @ point + planes[:, 3]) <= 0:
        return 0.
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac = b-a, c-a
    normals = np.cross(ab, ac)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    signed = np.sum((point-a)*normals, axis=1)
    projection = point-signed[:, None]*normals
    v = projection-a
    d00, d01, d11 = np.sum(ab*ab, 1), np.sum(ab*ac, 1), np.sum(ac*ac, 1)
    d20, d21 = np.sum(v*ab, 1), np.sum(v*ac, 1)
    denominator = d00*d11-d01*d01
    u = (d11*d20-d01*d21)/denominator
    w = (d00*d21-d01*d20)/denominator
    inside = (u >= -1e-10) & (w >= -1e-10) & (u+w <= 1+1e-10)
    result = float(np.min(np.abs(signed[inside]))) if inside.any() else float('inf')
    for start, end in [(a, b), (b, c), (c, a)]:
        edge = end-start
        t = np.clip(np.sum((point-start)*edge, 1)/np.sum(edge*edge, 1), 0, 1)
        result = min(result, float(np.linalg.norm(point-start-t[:, None]*edge, axis=1).min()))
    return result


def fit(file, output, contact_side='upper', selected_hand='both', variants_root=None, max_candidates=1):
    number = int(file.parent.name)
    source, source_file, sha = source_for(number)
    stage = Usd.Stage.Open(Usd.Stage.Open(str(file)).Flatten())
    before = fingerprint(stage)
    cache = UsdGeom.XformCache()
    robot, _, _ = robot_solids(stage, source)
    for shape in robot:
        shape['surface'] = surface(shape)
    hands = [s for s in robot if s['hand'] and
             (selected_hand == 'both' or '/'+selected_hand+'_hand/' in s['path'])]
    palms=[s for s in hands if '_hand_palm_link/' in s['path']]
    hand_midpoint=np.mean([(s['lo']+s['hi'])/2 for s in palms or hands],axis=0)
    floor_top = float(solid_points(stage.GetPrimAtPath('/World/Floor'), cache)[:, 2].max())
    support = stage.GetPrimAtPath('/World/Supports/equipment_stand')
    if support:
        support.SetActive(False)
    objects = [p for p in stage.GetPrimAtPath('/World/Objects').GetChildren()
               if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    records, chosen = [], []
    for obj in objects:
        sphere = next(p for p in Usd.PrimRange(obj) if p.IsA(UsdGeom.Sphere)
                      and p.HasAPI(UsdPhysics.CollisionAPI))
        radius = float(UsdGeom.Sphere(sphere).GetRadiusAttr().Get())
        candidates = []
        for hand in hands:
            planes, triangles = hand['surface']
            # Face-interior tangent positions with an upward supporting normal.
            direction = 1 if contact_side == 'upper' else -1
            eligible = np.arange(len(planes)) if contact_side=='any' else np.flatnonzero(direction*planes[:, 2] >= .15)
            # Dense hand meshes contain thousands of almost coplanar facets.
            # Bound the search; a search miss is never proof of impossibility.
            if len(eligible) > 64:
                areas = np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0],
                                                triangles[:, 2]-triangles[:, 0]), axis=1)
                facing=planes[:,:3]@(hand_midpoint-np.mean(hand['points'],axis=0)) if contact_side=='any' else direction*planes[:,2]
                eligible = np.unique(np.r_[eligible[np.linspace(0, len(eligible)-1, 32).astype(int)],
                                            eligible[np.argsort(areas[eligible])[-16:]],
                                            eligible[np.argsort(facing[eligible])[-16:]]])
            for index in eligible:
                normal, triangle = planes[index, :3], triangles[index]
                for weights in [(1/3, 1/3, 1/3), (.6, .2, .2), (.2, .6, .2), (.2, .2, .6)]:
                    center = np.array(weights) @ triangle + normal*(radius+.0001)
                    if center[2]-radius < floor_top+.001:
                        continue
                    if any(np.linalg.norm(center-c) < radius+r+.0002 for c, r in chosen):
                        continue
                    clearances = []
                    contact_sides=set()
                    valid = True
                    for shape in robot:
                        box_distance = np.linalg.norm(np.maximum(np.maximum(shape['lo']-center, center-shape['hi']), 0))
                        if box_distance > radius+.003:
                            continue
                        gap = distance(center, shape['surface'])-radius
                        if gap < -1e-7:
                            valid = False
                            break
                        if shape['hand']:
                            clearances.append(gap)
                            if gap<=.003:
                                contact_sides.add('left' if '/left_hand/' in shape['path'] else 'right')
                    if not valid:
                        continue
                    # Rank support direction, not a future collision or success.
                    priority=float(direction*normal[2])
                    if contact_side=='any':
                        priority=100*len(contact_sides)-float(np.linalg.norm(center-hand_midpoint))/radius+.05*float(normal[2])
                    candidates.append((priority, center, hand['path'], min(clearances), normal))
        candidates.sort(key=lambda row: -row[0])
        if not candidates:
            records.append(dict(object=obj.GetName(), status='NO_CLEAR_UPWARD_HAND_CONTACT_FOUND', radius_m=radius))
            continue
        up, center, hand_path, gap, normal = candidates[0]
        matrix = np.asarray(cache.GetLocalToWorldTransform(obj)).T
        matrix[:3, 3] = center
        matrix_pose(obj, matrix)
        UsdPhysics.RigidBodyAPI(obj).CreateVelocityAttr(Gf.Vec3f(0))
        UsdPhysics.RigidBodyAPI(obj).CreateAngularVelocityAttr(Gf.Vec3f(0))
        chosen.append((center, radius))
        records.append(dict(object=obj.GetName(), status='INITIAL_CONTACT_CANDIDATE_ONLY',
                            radius_m=radius, position_m=center.tolist(), hand_collider=hand_path,
                            clearance_m=gap, contact_direction_component=up, contact_side=contact_side,
                            normal=normal.tolist(), candidate_count=len(candidates)))
    assert fingerprint(stage) == before
    assert hashlib.sha256(source_file.read_bytes()).hexdigest() == sha
    output.mkdir(parents=True, exist_ok=True)
    complete = len(chosen) == len(objects)
    if complete:
        stage.GetRootLayer().Export(str(output/'initial.usdc'))
        shutil.copy2(file.parent/'private_scoring_config.json', output/'private_scoring_config.json')
    result = dict(number=number, status='UNVALIDATED_INITIAL_HAND_CONTACT' if complete else 'NO_COMPLETE_INITIAL_STATE',
                  source_motion_sha256=sha, source_motion_and_timestamps_edited=False,
                  robot_prims_unchanged=True, fingers_changed=False, collision_shapes_disabled=False,
                  original_timestamp_sha256=hashlib.sha256(source['target_times_seconds'].tobytes()).hexdigest(),
                  geometry_method='Native sphere vs robot convex solid triangle-surface distance',
                  contact_side=contact_side, selected_hand=selected_hand,
                  candidate_ranking=('Hand-side surface proximity count and distance to palm midpoint; no future task scores' if contact_side=='any' else 'Vertical tangent normal'),
                  search_scope='Up to 64 eligible convex facets per hand collider, four barycentric contacts per facet; misses are not infeasibility proofs',
                  objects=records, contact_physically_validated=False,
                  stable_grasp_validated=False, initial_velocity_m_s=[0, 0, 0])
    (output/'fit.json').write_text(json.dumps(result, indent=2)+'\n')
    if complete and variants_root is not None and max_candidates > 1:
        assert len(objects) == 1, 'Diverse sphere candidates currently support one ball only'
        diverse=[]
        # Include each hand when available, then spatially separated contacts.
        # No future task scores or threshold values enter this geometric search.
        for side in ('left','right'):
            candidate=next((c for c in candidates if '/'+side+'_hand/' in c[2]),None)
            if candidate is not None:diverse.append(candidate)
        for candidate in candidates:
            if all(np.linalg.norm(candidate[1]-old[1])>.015 for old in diverse):
                diverse.append(candidate)
            if len(diverse)>=max_candidates:break
        result['candidate_variants']=[]
        for i,(up,center,hand_path,gap,normal) in enumerate(diverse[:max_candidates]):
            destination=variants_root/f'candidate_{i:02d}'/str(number)
            destination.mkdir(parents=True,exist_ok=False)
            candidate_stage=Usd.Stage.Open(stage.Flatten())
            prim=candidate_stage.GetPrimAtPath(objects[0].GetPath())
            transform=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T
            transform[:3,3]=center;matrix_pose(prim,transform)
            assert fingerprint(candidate_stage)==before
            candidate_stage.GetRootLayer().Export(str(destination/'initial.usdc'))
            shutil.copy2(file.parent/'private_scoring_config.json',destination/'private_scoring_config.json')
            record=json.loads(json.dumps(result))
            record.pop('candidate_variants',None)
            record['objects'][0].update(position_m=center.tolist(),hand_collider=hand_path,clearance_m=gap,
                contact_direction_component=up,normal=normal.tolist())
            record['candidate_rank']=i;record['candidate_selection']='Geometry-only, separate-hand coverage and 15mm spatial separation; no task-success selection'
            (destination/'fit.json').write_text(json.dumps(record,indent=2)+'\n')
            result['candidate_variants'].append(str(destination))
        (output/'fit.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--numbers', type=int, nargs='+', required=True)
    parser.add_argument('--contact-side', choices=['upper', 'lower','any'], default='upper')
    parser.add_argument('--hand', choices=['left', 'right', 'both'], default='both')
    parser.add_argument('--variants-root',type=Path)
    parser.add_argument('--max-candidates',type=int,default=1)
    args = parser.parse_args()
    assert 1<=args.max_candidates<=16
    for number in args.numbers:
        print(json.dumps(fit(args.input/f'{number:03d}'/'private_initial_scene.usdc',
                             args.output/f'{number:03d}', args.contact_side, args.hand,
                             args.variants_root,args.max_candidates)), flush=True)
