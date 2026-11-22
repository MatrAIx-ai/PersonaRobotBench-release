"""Validate reported convex-contact peaks using minimum separating translation.

FCL contact-point depth is retained separately; it is not assumed to equal a
minimum translation distance. This reads selected peak frames only and cannot
establish all-frame physical acceptance or change frozen checker thresholds.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from audit_b07_astra_evidence import read, sha


def unit_axes(vectors):
    vectors = np.asarray(vectors, float).reshape(-1,3)
    lengths = np.linalg.norm(vectors,axis=1)
    axes = vectors[lengths>1e-12]/lengths[lengths>1e-12,None]
    # Rounding selects duplicate keys only; preserve the unrounded query axes.
    for row in axes:
        k = np.flatnonzero(abs(row)>1e-12)
        if len(k) and row[k[0]]<0:row *= -1
    _, indices = np.unique(np.round(axes,12),axis=0,return_index=True)
    return axes[indices]


def hull_data(points):
    points = np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('Finite3D convex vertices required')
    hull = ConvexHull(points)
    edges = {(min(a,b),max(a,b)) for face in hull.simplices
             for a,b in itertools.combinations(map(int,face),2)}
    return hull,unit_axes([points[b]-points[a] for a,b in edges])


def separating_translation(a,b):
    """Convex polyhedra SAT:face normals and all edge-cross-edge axes."""
    a,b = np.asarray(a,float),np.asarray(b,float)
    ha,ea = hull_data(a)
    hb,eb = hull_data(b)
    cross = np.cross(ea[:,None,:],eb[None,:,:]).reshape(-1,3)
    axes = unit_axes(np.vstack([ha.equations[:,:3],hb.equations[:,:3],cross]))
    pa,pb = a@axes.T,b@axes.T
    negative = pa.max(0)-pb.min(0)
    positive = pb.max(0)-pa.min(0)
    distances = np.minimum(negative,positive)
    k = int(np.argmin(distances))
    if distances[k]<=0:
        return dict(overlap=False,minimum_translation_m=0.,direction_to_move_first=[0.,0.,0.],axes=len(axes))
    direction = -axes[k] if negative[k]<=positive[k] else axes[k]
    return dict(overlap=True,minimum_translation_m=float(distances[k]),
                direction_to_move_first=direction.tolist(),axes=len(axes))


def fcl_boolean(a,b,translation=(0.,0.,0.)):
    import fcl
    import trimesh
    from trimesh.collision import mesh_to_convex
    objects=[]
    for points,offset in [(a,np.asarray(translation)),(b,np.zeros(3))]:
        points=np.asarray(points)+offset
        hull=ConvexHull(points)
        faces=hull.simplices.copy()
        normals=np.cross(points[faces[:,1]]-points[faces[:,0]],points[faces[:,2]]-points[faces[:,0]])
        flip=(normals*hull.equations[:,:3]).sum(1)<0
        faces[flip]=faces[flip][:,[0,2,1]]
        mesh=trimesh.Trimesh(points,faces,process=False)
        if not mesh.is_watertight or not mesh.is_winding_consistent:raise ValueError('Invalid closed convex topology')
        objects.append(fcl.CollisionObject(mesh_to_convex(mesh)))
    return bool(fcl.collide(*objects,fcl.CollisionRequest(),fcl.CollisionResult()))


def audit(root,cooked,world_report):
    from pxr import Usd,UsdGeom
    e=read(root/'episode.json');w=read(world_report);c=read(cooked/'report.json')
    if (sha(root/'measured_state.npz')!=e['trace_sha256'] or sha(root/'asset_scene.usdc')!=e['asset_scene_sha256']
        or c['scene_sha256']!=e['asset_scene_sha256'] or c['episode_sha256']!=sha(root/'episode.json')
        or c['trace_sha256']!=e['trace_sha256'] or w['trace_sha256']!=e['trace_sha256']
        or sha(cooked/'cooked_vertices.private.npz')!=c['private_vertices_sha256']):
        raise ValueError('Bound episode/recipe/trace differs')
    stage=Usd.Stage.Open(str(root/'asset_scene.usdc'));cache=UsdGeom.XformCache()
    shapes={x['path']:x for x in c['shapes']}
    with np.load(root/'measured_state.npz',allow_pickle=False) as z:
        times=z['time_s'];paths=z['body_paths'].tolist();positions=z['body_position_m'];quats=z['body_quaternion_wxyz']
        sdk={k:z[k] for k in ['loaded_hand_penetration_m','loaded_object_environment_penetration_m','loaded_robot_environment_penetration_m'] if k in z}
    arrays=np.load(cooked/'cooked_vertices.private.npz',allow_pickle=False)
    def vertices(path,frame):
        row=shapes[path];prim=stage.GetPrimAtPath(path);owner=stage.GetPrimAtPath(row['owner'])
        m=np.asarray(cache.ComputeRelativeTransform(prim,owner)[0])
        if row.get('status')=='SAME_SDK_COOKED_RECIPE_READ':
            prefix=row['private_array_prefix']
            if row['cooked_components']!=1 or not np.array_equal(arrays[prefix+'_source_to_body'],m):
                raise ValueError('Shape owner/recipe differs')
            v=arrays[prefix+'_cooked_0']
        elif prim.IsA(UsdGeom.Cube):
            size=float(UsdGeom.Cube(prim).GetSizeAttr().Get())
            v=np.array(list(itertools.product([-size/2,size/2],repeat=3)))
        else:raise ValueError('Unsupported selected peak shape:'+path)
        v=v@m[:3,:3]+m[3,:3]
        if row['owner'] in paths:
            i=paths.index(row['owner']);rotation=Rotation.from_quat(quats[frame,i][[1,2,3,0]]).as_matrix()
            return v@rotation.T+positions[frame,i]
        m=np.asarray(cache.GetLocalToWorldTransform(owner))
        return v@m[:3,:3]+m[3,:3]
    rows=[]
    for peak in w['pairs_above_tolerance']:
        i=peak['frame_index'];a,b=[vertices(path,i) for path in peak['colliders']]
        sat=separating_translation(a,b)
        coordinate_bounds=np.minimum(a.max(0)-b.min(0),b.max(0)-a.min(0))
        if sat['minimum_translation_m']>max(0.,float(coordinate_bounds.min()))+1e-8:
            raise ValueError('SAT depth exceeds a known separating-axis bound')
        independent=None
        if sat['overlap'] and sat['minimum_translation_m']>2e-5:
            direction=np.asarray(sat['direction_to_move_first']);distance=sat['minimum_translation_m'];epsilon=1e-5
            independent=dict(original_overlap=fcl_boolean(a,b),below_depth_overlap=fcl_boolean(a,b,direction*(distance-epsilon)),
                             above_depth_overlap=fcl_boolean(a,b,direction*(distance+epsilon)),epsilon_m=epsilon)
            if not independent['original_overlap'] or not independent['below_depth_overlap'] or independent['above_depth_overlap']:
                raise ValueError('Independent boolean translation bracket failed')
        rows.append(dict(colliders=peak['colliders'],frame_index=i,time_s=float(times[i]),
            reported_fcl_contact_depth_m=peak['penetration_m'],sat=sat,
            coordinate_axis_separation_bounds_m=coordinate_bounds.tolist(),boolean_validation=independent,
            recorded_sdk_loaded_depths_m={k:float(v[i]) for k,v in sdk.items()}))
    return dict(schema='b07_convex_peak_minimum_translation.v1',id=e['id'],
        scope='Only previously reported peak frames/pairs;not an all-frame SAT audit',rows=rows,
        trace_sha256=e['trace_sha256'],episode_sha256=sha(root/'episode.json'),cooked_report_sha256=sha(cooked/'report.json'),
        frozen_thresholds_modified=False,raw_measurements_modified=False,new_model_calls=0,new_physics_steps=0,
        interpretation='FCL contact-point depth and minimum separating translation are distinct quantities;do not equate them.',
        auditor_sha256=sha(Path(__file__)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['episode','cooked','world-report','output']:
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();result=audit(a.episode,a.cooked,a.world_report)
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result))


if __name__=='__main__':main()
