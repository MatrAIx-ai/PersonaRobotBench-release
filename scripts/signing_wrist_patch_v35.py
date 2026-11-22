"""Geometry-defined proximal palmar patches for authored wrist-contact tasks.

Uses a fixed, independently measured flat-hand calibration to identify the
palmar direction. The point is the radial midpoint and proximal10% of the
released palm-core extent, projected onto its convex palmar surface. This is
an explicit robot wrist-role patch, not a human wrist landmark or force sensor.
"""
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from signing_measured_v2 import rotation,unit

VERSION='PROXIMAL-PALMAR-CONVEX-PATCH-35.0'

def palmar_boundary(points,radial,distal,palmar):
    points=np.asarray(points,float);basis=np.stack([radial,distal,palmar])
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all() or not np.isfinite(basis).all() or not np.allclose(basis@basis.T,np.eye(3),atol=1e-6):
        raise ValueError('finite vertices and orthonormal calibrated basis required')
    local=points@basis.T;lo=local.min(0);hi=local.max(0)
    if min(hi-lo)<1e-6:raise ValueError('degenerate palm geometry')
    target=np.array([(lo[0]+hi[0])/2,lo[1]+.1*(hi[1]-lo[1]),0.])
    planes=ConvexHull(local).equations;n=planes[:,:3];d=planes[:,3];mask=n[:,2]>1e-10
    if not mask.any():raise ValueError('palmar boundary absent')
    target[2]=np.min((-d[mask]-n[mask,:2]@target[:2])/n[mask,2])
    if np.max(n@target+d)>1e-9:raise ValueError('proximal patch ray misses actual convex core')
    return dict(point_in_body_m=(basis.T@target).tolist(),point_in_palm_axes_m=target.tolist(),extent_in_palm_axes_m=[lo.tolist(),hi.tolist()],selection='Radial midpoint, proximal10% geometry station, outward palmar convex boundary; engineering patch definition, no motion fitting.')

def calibrate(frame,v,hand_mapping):
    names=[Path(x).name for x in v['link_paths']];pos=np.asarray(frame['link_positions_m'],float);q=np.asarray(frame['link_quaternions_wxyz'],float)
    if len(names)!=len(set(names)) or pos.shape!=(len(names),3) or q.shape!=(len(names),4) or not np.isfinite(pos).all() or not np.isfinite(q).all() or np.any(abs(np.linalg.norm(q,axis=1)-1)>1e-3):raise ValueError('invalid actual calibration state')
    p=dict(zip(names,pos));rot=dict(zip(names,map(rotation,q)));out={}
    for side in ['left','right']:
        body=side+'_hand_C_MC';radial=unit(p[side+'_index_PP']-p[side+'_pinky_PP']);distal=p[side+'_middle_PP']-p[body];distal=unit(distal-radial*(radial@distal));palmar=unit(np.cross(radial,distal))*(-1 if side=='left' else 1)
        matches=[m for m in hand_mapping['meshes'] if m['body']==body]
        if len(matches)!=1:raise ValueError('unique released palm core required')
        axes=[rot[body].T@a for a in [radial,distal,palmar]]
        out[side]=dict(rigid_body=body,palmar_axis_in_body=axes[2].tolist(),**palmar_boundary(matches[0]['points_local_m'],*axes))
    return dict(version=VERSION,regions=out,physical_contact_validation='PENDING',scope=__doc__)


def observe_patches(frame,v,patch_mapping):
    """Transform fixed calibrated patches using actual current rigid poses."""
    if patch_mapping.get('version')!=VERSION or set(patch_mapping['regions'])!={'left','right'}:
        raise ValueError('matching bilateral patch calibration required')
    names=[Path(x).name for x in v['link_paths']]
    pos=np.asarray(frame['link_positions_m'],float);q=np.asarray(frame['link_quaternions_wxyz'],float)
    if len(names)!=len(set(names)) or pos.shape!=(len(names),3) or q.shape!=(len(names),4) or not np.isfinite(pos).all() or not np.isfinite(q).all() or np.any(abs(np.linalg.norm(q,axis=1)-1)>1e-3):
        raise ValueError('finite unique actual rigid poses required')
    points={};normals={}
    for side in ['left','right']:
        m=patch_mapping['regions'][side]
        if m['rigid_body']!=side+'_hand_C_MC' or m['rigid_body'] not in names:
            raise ValueError('wrong or missing calibrated side')
        i=names.index(m['rigid_body']);R=rotation(q[i]);point=np.asarray(m['point_in_body_m'],float);axis=np.asarray(m['palmar_axis_in_body'],float)
        if point.shape!=(3,) or axis.shape!=(3,) or not np.isfinite(point).all() or not np.isfinite(axis).all() or abs(np.linalg.norm(axis)-1)>1e-6:
            raise ValueError('invalid calibrated patch')
        points[side]=pos[i]+R@point;normals[side]=R@axis
    delta=points['right']-points['left'];distance=float(np.linalg.norm(delta))
    facing=None if distance<1e-9 else dict(left=float(normals['left']@(delta/distance)),right=float(normals['right']@(-delta/distance)))
    return dict(patch_points_world_m={k:x.tolist() for k,x in points.items()},patch_normals_world={k:x.tolist() for k,x in normals.items()},patch_distance_m=distance,palmar_facing_other_dot=facing,scope='Fixed authored patch distance and orientation only. Separate actual convex nonpenetration and physical contact calibration required; no semantic success.')
