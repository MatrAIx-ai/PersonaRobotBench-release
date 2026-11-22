"""Read original source410 support geometry without a historical-family shim.

This exact primary-source adapter verifies the frozen source/URDF/checker and
returns the original candidate spec unchanged. It authors no scene or pose.
"""
import json
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import prepare_arctic_g1_candidate as base

PRODUCER=Path('/home/haichao/code/PersonaRobotBench-arctic410-primary-immutable-producer-20261114')
SCOPE='PRIMARY_RELEASED_OBJECT_INITIAL_STATE_AUTHORED_G1'
CLOSURE_SHA='bce116e18f349cd7d2e1fdf0f57dae2463ab0c82da1af97792282dabbf1894cc'


def primary_binding(spec):
    if (spec.get('number')!=410 or spec.get('source_validation_scope')!=SCOPE or
            spec.get('historical_robot_trajectory_reconstructed') is not False):
        raise ValueError('Support adapter is only for exact new primary410 scope')
    path=PRODUCER/'scripts/arctic_persona20_primary410_closure.py'
    data=path.read_bytes()
    import hashlib
    if hashlib.sha256(data).hexdigest()!=CLOSURE_SHA:
        raise ValueError('Frozen primary410 verifier changed')
    # Execute the authenticated standalone verifier bytes, avoiding import-cache
    # selection and without changing any native module or its globals.
    module=ModuleType('_arctic410_support_source_closure');module.__file__=str(path)
    exec(compile(data,str(path),'exec'),module.__dict__)
    proof=module.exact_primary_source(spec,PRODUCER)
    checker=json.loads(Path(spec['original_checker']['path']).read_text())
    if checker['task_rules']['require_lift'] is not False or set(checker['target_rules'])!={'_unassigned'}:
        raise ValueError('Unchanged original table-supported grab checker required')
    return proof


def inspect(candidate):
    from pxr import Usd,UsdGeom,UsdPhysics
    folder=Path(candidate).resolve(strict=True)
    original=json.loads((folder/'g1_candidate.json').read_text())
    # Check exact scope before any general geometry/legacy-family handling.
    proof=primary_binding(original)
    if base.digest(base.__file__)!=base.digest(PRODUCER/'scripts/prepare_arctic_g1_candidate.py'):
        raise ValueError('CPU candidate preflight differs from frozen410 producer')
    spec=base.preflight(folder)
    if spec!=original:raise ValueError('Candidate preflight changed original metadata')
    stage=Usd.Stage.Open(str(folder/spec['scene']));cache=UsdGeom.XformCache()
    poses={};masses=[]
    for name in spec['object_bodies']:
        prim=stage.GetPrimAtPath(name)
        transform=np.asarray(cache.GetLocalToWorldTransform(prim),float).T
        poses[name]=transform.tolist()
        mass_api=UsdPhysics.MassAPI(prim);mass=float(mass_api.GetMassAttr().Get())
        com=np.asarray(mass_api.GetCenterOfMassAttr().Get(),float)
        if not math.isfinite(mass) or mass<=0 or com.shape!=(3,) or not np.isfinite(com).all():
            raise ValueError('Native mass/COM missing')
        masses.append((mass,transform[:3,:3]@com+transform[:3,3]))
    table=UsdGeom.Cube(stage.GetPrimAtPath(spec['support_body']))
    if not table or UsdPhysics.RigidBodyAPI(table.GetPrim()).GetKinematicEnabledAttr().Get() is not True:
        raise ValueError('Require original authored static native support cube')
    transform=np.asarray(cache.GetLocalToWorldTransform(table.GetPrim()),float).T
    if np.max(abs(transform[:3,:3]-np.diag(np.diag(transform[:3,:3]))))>1e-8:
        raise ValueError('Support must be axis aligned')
    corners=np.array([[x,y,z]for x in(-.5,.5)for y in(-.5,.5)for z in(-.5,.5)])*table.GetSizeAttr().Get()
    corners=corners@transform[:3,:3].T+transform[:3,3]
    return spec,{'object_world_transforms':poses,
        'combined_com_m':(sum(m*p for m,p in masses)/sum(m for m,_ in masses)).tolist(),
        'table_low_m':corners.min(0).tolist(),'table_high_m':corners.max(0).tolist(),
        'primary_source_validation':proof,
        'original_candidate_metadata_unchanged':True,
        'historical_family_or_trajectory_fields_injected':False}
