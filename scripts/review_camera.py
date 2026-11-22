"""Fit a static review camera to an entire measured trajectory, including falls."""
from itertools import product
import numpy as np


def review_direction(spec, robot_rotation):
    storage=spec.get('storage')
    if not storage:
        return np.asarray(robot_rotation)@np.array([.95,-.75,.55])
    # Look into the authored cupboard opening. The default exterior angle
    # looks through the opaque back/roof and hides the final placement.
    from scipy.spatial.transform import Rotation
    axis=storage['front_axis_local']
    fronts={'-X':[-1.,0.,0.],'+X':[1.,0.,0.],'-Y':[0.,-1.,0.],'+Y':[0.,1.,0.]}
    front=np.asarray(fronts[axis]);side=np.cross([0.,0.,1.],front)
    support=next(s for s in spec['supports'].values() if s['path']==storage['shelf_path'])
    q=support['quaternion_wxyz']
    rotation=Rotation.from_quat([*q[1:],q[0]])
    return rotation.apply(front+3.*side+[0.,0.,.2])


def fit_review_camera(points, direction, focal_length=28., aperture=(36.,27.), padding=.16, image_margin=.85):
    points=np.asarray(points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.all(np.isfinite(points)):
        raise ValueError('Expected finite measured 3D positions')
    lower=points.min(axis=0)-padding
    upper=points.max(axis=0)+padding
    center=(lower+upper)/2
    toward_eye=np.asarray(direction,dtype=float)
    toward_eye=toward_eye/np.linalg.norm(toward_eye)
    right=np.cross(-toward_eye,[0.,0.,1.]);right/=np.linalg.norm(right)
    up=np.cross(right,-toward_eye)
    corners=np.array(list(product(*zip(lower,upper))))
    relative=corners-center
    tangent=np.asarray(aperture)/(2*focal_length)*image_margin
    distance=max(.8,float(np.max(relative@toward_eye+np.maximum(np.abs(relative@right)/tangent[0],np.abs(relative@up)/tangent[1]))))
    eye=center+toward_eye*distance
    return dict(eye=eye.tolist(),center=center.tolist(),focal_length_mm=focal_length,
                aperture_mm=list(aperture),bounds_min=lower.tolist(),bounds_max=upper.tolist(),
                image_margin=image_margin,method='trajectory_aabb_frustum_fit_v1')
