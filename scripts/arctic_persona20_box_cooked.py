"""Read source406 original native cooked shapes, with no timeline play or physics step."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path('/home/haichao/code/PersonaRobotBench-arctic416-immutable-producer-20261113')
sys.path.insert(0, str(ROOT / 'scripts'))
import arctic_grasp_physx as native
import prepare_arctic_g1_candidate as base


def save_report(output, report):
    temporary = output/'cooked_geometry.tmp'
    temporary.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    temporary.replace(output/'cooked_geometry.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--manifest-sha256', required=True)
    args = parser.parse_args()
    import arctic_frozen_control_launcher as frozen
    manifest = frozen.read_manifest(args.manifest, args.manifest_sha256)
    if Path(manifest['producer_root']) != ROOT:
        raise ValueError('Readback producer differs from original native406')
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__,args.out/'probe_snapshot.py')
    spec = base.preflight(args.candidate)
    if spec['number'] != 406:
        raise ValueError('Readback scope is exact original406 only')
    report = dict(status='COOKING_READBACK_STARTED', candidate=base.artifact(args.candidate/'g1_candidate.json'),
        scene=base.artifact(args.candidate/spec['scene']), diagnostic_source=base.artifact(__file__),
        source_arrays_changed=False, native_colliders_changed=False, model_calls=0,
        simulation_played=False, task_outcome='NOT_EVALUATED', source_persona_outcome='NOT_VALIDATED', colliders=[])
    report['producer_manifest'] = base.artifact(args.manifest)
    report['readback_module_origins'] = [base.artifact(p) for p in (native.__file__, base.__file__, frozen.__file__)]
    save_report(args.out,report)
    app = None
    exit_code = 1
    try:
        from isaacsim import SimulationApp
        gpu = int(os.environ.get('PRB_GPU_INDEX', '0'))
        app = native.create_sdk_app(SimulationApp, {'headless':True,'multi_gpu':False,
            'active_gpu':gpu,'physics_gpu':gpu,'limit_cpu_threads':4,'create_new_stage':False,
            'fast_shutdown':True,'extra_args':['--/renderer/multiGpu/enabled=false','--/app/renderer/enabled=false','--/app/fastShutdown=true']},
            experience=str(base.DEFAULT_EXPERIENCE))
        from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils, PhysicsSchemaTools
        import omni.usd
        from omni.physx import get_physx_cooking_interface, get_physx_interface
        import omni.timeline
        physics_steps = [0]
        def on_physics_step(dt): physics_steps[0] += 1
        subscription = get_physx_interface().subscribe_physics_step_events(on_physics_step)
        from omni.physx.bindings._physx import PhysxCollisionRepresentationResult
        report['phase']='before_stage_open';save_report(args.out,report)
        context = omni.usd.get_context()
        context.open_stage(str(args.candidate/spec['scene']))
        report['phase']='after_stage_open';save_report(args.out,report)
        for _ in range(5): app.update()
        report['phase']='after_stage_updates';save_report(args.out,report)
        stage = context.get_stage()
        cache = UsdGeom.XformCache()
        bodies = set(spec['object_bodies']) | {spec['hand_links']['right'][name]
            for name in ('right_middle_elastomer','right_middle_DP','right_thumb_elastomer')}
        cooking = get_physx_cooking_interface()
        stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        report['phase']='before_collider_iteration';save_report(args.out,report)
        for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                continue
            owner = prim
            while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI): owner = owner.GetParent()
            if not owner or str(owner.GetPath()) not in bodies: continue
            entry = dict(path=str(prim.GetPath()), body=str(owner.GetPath()),
                approximation=str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()),
                mesh_to_body_row_matrix=[list(row) for row in (cache.GetLocalToWorldTransform(prim)*cache.GetLocalToWorldTransform(owner).GetInverse())],
                usd_vertex_count=len(UsdGeom.Mesh(prim).GetPointsAttr().Get()), convexes=[])
            def received(result, convexes):
                entry['result'] = str(result)
                entry['valid'] = result == PhysxCollisionRepresentationResult.RESULT_VALID
                for convex in convexes:
                    entry['convexes'].append(dict(vertices_mesh_m=[[float(v.x),float(v.y),float(v.z)] for v in convex.vertices],
                        indices=list(convex.indices), polygons=[dict(index_base=p.index_base,num_vertices=p.num_vertices) for p in convex.polygons]))
            report.update(phase='before_cooking_request',active_collider=entry['path']);save_report(args.out,report)
            cooking.request_convex_collision_representation(stage_id=stage_id,
                collision_prim_id=PhysicsSchemaTools.sdfPathToInt(str(prim.GetPath())),
                run_asynchronously=False,on_result=received)
            report['colliders'].append(entry)
            save_report(args.out,report)
            if not entry.get('valid') or not entry['convexes']: raise RuntimeError('Native cooking readback unavailable for '+entry['path'])
        if {row['body'] for row in report['colliders']} != bodies: raise RuntimeError('Native selected-body cooking coverage differs')
        if base.artifact(args.candidate/spec['scene']) != report['scene']: raise RuntimeError('Source scene bytes changed')
        if omni.timeline.get_timeline_interface().is_playing() or physics_steps[0] != 0:
            raise RuntimeError('Read-only cooking unexpectedly advanced physics')
        report.update(status='COOKED_GEOMETRY_READBACK_COMPLETED',app_running=bool(app.is_running()),
            app_constructions=1, simulation_played=False, physics_steps=physics_steps[0],
            qualification_receipt=False, task_outcome='NOT_EVALUATED')
        save_report(args.out,report)
        exit_code = 0
    except BaseException as exc:
        report.update(status='COOKED_GEOMETRY_READBACK_ERROR', error=type(exc).__name__+': '+str(exc))
        save_report(args.out,report)
        print(report['error'],flush=True)
        raise
    finally:
        if app is not None: base.finish_candidate_worker(app,args.out,exit_code=exit_code,release_callback=lambda:None)


if __name__ == '__main__': main()
