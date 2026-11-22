"""Export SDK-cooked robot convex recipes without stepping physics.

Uses the installed omni.physx synchronous collision-representation API. This
does not recover hidden historical runtime data or certify task/actuator quality.
Licensed vertices stay in a private NPZ; public results contain scalar evidence.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def containment(source, cooked, source_to_body):
    """Compare in rigid-owner coordinates; report excess, never waive it."""
    import numpy as np
    from scipy.spatial import ConvexHull
    source = np.asarray(source, float); transform = np.asarray(source_to_body, float)
    if source.ndim != 2 or source.shape[1] != 3 or len(source) < 4 or transform.shape != (4, 4):
        raise ValueError('Complete source points and USD row-vector transform required')
    if not np.isfinite(source).all() or not np.isfinite(transform).all() or not np.allclose(transform[:, 3], [0, 0, 0, 1], atol=1e-12, rtol=0):
        raise ValueError('Finite affine row-vector transform required')
    if not cooked:
        raise ValueError('No cooked convex representation; cannot infer containment')
    source = source @ transform[:3, :3] + transform[3, :3]
    hull = ConvexHull(source); excess = []; sizes = []
    for points in cooked:
        points = np.asarray(points, float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or not np.isfinite(points).all():
            raise ValueError('Finite cooked hull vertices required')
        body = points @ transform[:3, :3] + transform[3, :3]
        cooked_hull = ConvexHull(body)
        if cooked_hull.volume <= 0:
            raise ValueError('Degenerate cooked hull')
        excess.append(float((body @ hull.equations[:, :3].T + hull.equations[:, 3]).max()))
        sizes.append(len(points))
    maximum = max(excess)
    return {'source_vertices': len(source), 'cooked_components': len(cooked), 'cooked_vertices_per_component': sizes,
            'maximum_signed_outside_reference_m': maximum, 'outside_distance_bound_m': max(0., maximum),
            'numerically_contained_1e_minus7_m': maximum <= 1e-7,
            'scope': 'Same-SDK cooked recipe containment within reference convex hull; 1e-7m is numerical reporting tolerance, not a task/penetration threshold.'}


def collision_scope(stage,scope):
    """Explicit read-only inventory;world scope includes static environment."""
    from pxr import Usd,UsdPhysics
    if scope not in ('robot','world'):raise ValueError('Unknown collision scope')
    root=stage.GetPrimAtPath('/World/Robot' if scope=='robot' else '/World')
    if not root:raise ValueError('Missing collision scope root')
    for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:continue
        owner=prim
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
        if not owner:
            if scope!='world':raise ValueError('Robot collision shape lacks rigid owner: '+str(prim.GetPath()))
            owner=stage.GetPrimAtPath('/World')
        yield prim,owner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--shared-lock', type=Path, required=True); p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--scope',choices=('robot','world'),default='robot',help='Explicit world recook includes static environment and dynamic objects;does not advance physics or certify contacts')
    a = p.parse_args()
    if os.name != 'posix':
        p.error('Run with CS01 Isaac Python')
    import fcntl
    import subprocess
    import traceback
    import numpy as np
    root = a.input.resolve(strict=True); out = a.output.resolve()
    e = json.loads((root / 'episode.json').read_text()); scene = root / 'asset_scene.usdc'
    sha = lambda file: hashlib.sha256(Path(file).read_bytes()).hexdigest()
    if sha(scene) != e['asset_scene_sha256']:
        raise ValueError('Executed scene fingerprint changed')
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = dict(schema='b07_same_sdk_cooked_collision.v1', id=e['id'], owner_pid=os.getpid(), status='QUEUED',
                  scene_sha256=sha(scene), episode_sha256=sha(root/'episode.json'), trace_sha256=e['trace_sha256'],
                  exporter_sha256=sha(__file__), model_calls=0, physics_steps=0, original_motion_modified=False,
                  scope=__doc__, collision_scope=a.scope, shapes=[], unsupported=[], missing_cooked=[], failures=[])
    def save():
        temporary = out / 'report.tmp'; temporary.write_text(json.dumps(report, indent=2)+'\n'); temporary.replace(out/'report.json')
    save(); (out/'exporter_snapshot.py').write_bytes(Path(__file__).read_bytes())
    with a.shared_lock.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        free = int(subprocess.check_output(['nvidia-smi', '-i', str(a.gpu), '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
        if free < 20000:
            raise RuntimeError('GPU busy; no concurrent startup')
        from isaacsim import SimulationApp
        app = SimulationApp(dict(headless=True, renderer='RaytracedLighting', multi_gpu=False, active_gpu=a.gpu,
                                 physics_gpu=a.gpu, create_new_stage=False, limit_cpu_threads=6))
        try:
            from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils, PhysicsSchemaTools
            from omni.physx import get_physx_cooking_interface
            from omni.physx.bindings._physx import PhysxCollisionRepresentationResult
            stage = Usd.Stage.Open(str(scene)); cache = UsdGeom.XformCache()
            if UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != 'Z':
                raise ValueError('Meters/Z-up required')
            stage_cache = UsdUtils.StageCache.Get(); stage_id = stage_cache.Insert(stage)
            cooking = get_physx_cooking_interface(); arrays = {}; report['status'] = 'COOKING_WITHOUT_SIMULATION'; save()
            for prim,owner in collision_scope(stage,a.scope):
                name = str(prim.GetPath())
                row = {'path': name, 'owner': str(owner.GetPath()), 'type': prim.GetTypeName(), 'instance_proxy': prim.IsInstanceProxy()}
                if a.scope=='world':row['body_motion']='dynamic_or_kinematic' if owner.HasAPI(UsdPhysics.RigidBodyAPI) else 'static_world'
                if not prim.IsA(UsdGeom.Mesh):
                    row['status'] = 'ANALYTIC_USD_PRIMITIVE_NOT_MESH_COOKING'; report['shapes'].append(row); continue
                approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get(); row['approximation'] = approximation
                if approximation != 'convexHull':
                    report['unsupported'].append({**row, 'reason': 'Reference self auditor supports convexHull only'}); continue
                received = []
                def complete(result, convexes):
                    received.append((result, [np.asarray([[v.x, v.y, v.z] for v in hull.vertices], dtype=np.float64) for hull in convexes]))
                cooking.request_convex_collision_representation(stage_id=stage_id.ToLongInt(), collision_prim_id=PhysicsSchemaTools.sdfPathToInt(name),
                                                               run_asynchronously=False, on_result=complete)
                if len(received) != 1 or received[0][0] != PhysxCollisionRepresentationResult.RESULT_VALID or not received[0][1]:
                    report['missing_cooked'].append({**row, 'callback_count': len(received), 'result': str(received[0][0]) if received else None}); continue
                points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
                transform = np.asarray(cache.ComputeRelativeTransform(prim, owner)[0]); hulls = received[0][1]
                values = containment(points, hulls, transform)
                key = 'shape_'+str(len(report['shapes'])); arrays[key+'_source_to_body'] = transform
                for k, vertices in enumerate(hulls):
                    arrays[key+'_cooked_'+str(k)] = vertices
                row.update(status='SAME_SDK_COOKED_RECIPE_READ', private_array_prefix=key, **values); report['shapes'].append(row); save()
            np.savez_compressed(out/'cooked_vertices.private.npz', **arrays)
            report['private_vertices_sha256'] = sha(out/'cooked_vertices.private.npz')
            mesh = [r for r in report['shapes'] if r['type'] == 'Mesh']
            inventory=report['shapes']+report['unsupported']+report['missing_cooked']
            robot_row=lambda r:r['path'].startswith('/World/Robot/')
            report.update(status='COOKED_RECIPE_AUDIT_COMPLETE', robot_shapes=sum(robot_row(r) for r in inventory),scoped_shapes=len(inventory),
                          mesh_shapes_with_cooked_data=len(mesh), all_robot_meshes_cooked=bool(mesh) and not report['missing_cooked'] and not report['unsupported'],
                          all_scoped_meshes_cooked=bool(mesh) and not report['missing_cooked'] and not report['unsupported'],
                          all_cooked_recipes_numerically_contained=bool(mesh) and all(r['numerically_contained_1e_minus7_m'] for r in mesh),
                          maximum_outside_reference_bound_m=max([r['outside_distance_bound_m'] for r in mesh] or [0.]),
                          historical_runtime_hulls_recovered=False, task_or_physical_quality_acceptance=False)
            stage_cache.Erase(stage_id)
        except BaseException:
            report.update(status='COOKING_AUDIT_FAILED_NO_ACCEPTANCE', error=traceback.format_exc()); raise
        finally:
            report['source_scene_unchanged'] = sha(scene) == e['asset_scene_sha256']; save(); app.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
