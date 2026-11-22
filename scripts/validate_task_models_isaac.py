"""CS01 RTX and real PhysX no-action stability for the 12 shared scenes.

This verifies modeled resources, not successful task execution. Never moves
objects, applies forces, or creates hand/object holding constraints.
"""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np
import osqp

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('--groups',nargs='*')
p.add_argument('--steps',type=int,default=720)
p.add_argument('--material-variant',action='store_true')
p.add_argument('--output',type=Path,help='New output directory; preserve historical reports')
a=p.parse_args()
assert a.steps>=240
OUT=a.output or ROOT/'outputs/task_models62';OUT.mkdir(parents=True,exist_ok=True)
from isaacsim import SimulationApp
gpu=int(os.environ.get('ISAAC_GPU_INDEX','1'))
app=SimulationApp(dict(headless=True,width=960,height=720,renderer='RaytracedLighting',
                      multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,limit_cpu_threads=8,
                      create_new_stage=False,extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']))
report=dict(status='FAIL',host=platform.node(),gpu=gpu,scope='Static RTX and PhysX no-action prop stability; not policy/task success',
            validator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),groups=[])
try:
    import omni.usd
    import omni.physx
    import carb
    from pxr import UsdGeom
    import omni.replicator.core as rep
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation,RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager
    from PIL import Image
    SimulationManager.enable_usd_notice_handler(True)
    from omni.physx.bindings import _physx
    carb.settings.get_settings().set_bool(_physx.SETTING_UPDATE_PARTICLES_TO_USD,True)
    carb.settings.get_settings().set_bool(_physx.SETTING_UPDATE_TO_USD,True)
    context=omni.usd.get_context()
    groups=json.loads((ROOT/'motion_player/task_models/index.json').read_text())['groups']
    for item in groups:
        group=item['task_group']
        if a.groups and group not in a.groups:continue
        folder=ROOT/item['scene']
        usd_file=folder/('material_initial.usda' if a.material_variant else 'initial.usda')
        spec=json.loads((folder/('material_scene.json' if a.material_variant else 'scene.json')).read_text())
        particle_enabled=spec['material_model'].get('kind')=='PhysX_PBD_particles'
        entry=dict(task_group=group,numbers=item['numbers'],status='FAIL',task_outcome='NOT_EVALUABLE',
                   scene_sha256=hashlib.sha256(usd_file.read_bytes()).hexdigest(),
                   object_pose_updates=0,external_object_forces=0,hand_object_constraints=0)
        report['groups'].append(entry)
        print('MODEL_PHYSICS_START',group,flush=True)
        world=None;rgb=None;product=None
        try:
            World.clear_instance()
            context.open_stage(str(usd_file))
            for _ in range(12):app.update()
            stage=context.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
            if particle_enabled:
                authored_particles=np.asarray(UsdGeom.Points(stage.GetPrimAtPath('/World/MaterialParticles')).GetPointsAttr().Get()).copy()
            world=World(physics_dt=1/240,rendering_dt=1/60,physics_prim_path='/World/Physics',device='cpu')
            if particle_enabled:
                # World(device='cpu') otherwise overrides the authored GPU
                # scene flag; particles then appear but never simulate.
                world.get_physics_context().enable_gpu_dynamics(True)
                world.get_physics_context().set_broadphase_type('GPU')
            robot=world.scene.add(Articulation('/World/Robot',name='robot'))
            names=list(spec['objects']);paths=[spec['objects'][n]['path'] for n in names]
            filters=['/World/Floor']+[s['path'] for s in spec['supports'].values()]
            objects=world.scene.add(RigidPrim(paths,name='task_props',reset_xform_properties=False,track_contact_forces=True,
                                            contact_filter_prim_paths_expr=[filters for _ in paths],max_contact_count=32768))
            world.reset()
            target=np.asarray([[spec['initial_joint_positions_rad'].get(n,0.) for n in robot.dof_names]],np.float32)
            robot.set_joint_positions(target);robot.set_joint_velocities(np.zeros_like(target));robot.set_joint_position_targets(target)
            by_path={o['path']:n for n,o in spec['objects'].items()}
            names=[by_path[path] for path in objects.prim_paths]
            for _ in range(8):app.update()
            product=rep.create.render_product('/World/Camera',(960,720))
            rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
            capture_dir=OUT/(('material_'+group) if a.material_variant else group);capture_dir.mkdir(exist_ok=True)

            def capture(name):
                for _ in range(3):rep.orchestrator.step(rt_subframes=4,delta_time=0.0)
                array=np.asarray(rgb.get_data(),dtype=np.uint8)[:,:,:3]
                assert array.shape==(720,960,3) and float(array.std())>8,'Blank or invalid RGB'
                dest=capture_dir/(name+'.png');Image.fromarray(array).save(dest)
                return dict(path=str(dest.relative_to(ROOT)),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),std=float(array.std()))

            entry['initial_image']=capture('initial')
            # Capture warming can already settle a freely resting object.
            # Compare against authored poses, not against a potentially settled
            # screenshot moment, to test actual gravity response reliably.
            initial=np.asarray([spec['objects'][n]['initial_position'] for n in names],float)
            entry['initial_pose_reference']='Authored initial USD positions'
            if particle_enabled:
                particle_prim=UsdGeom.Points(stage.GetPrimAtPath('/World/MaterialParticles'))
                initial_particles=authored_particles
            sim=omni.physx.get_physx_simulation_interface()
            sample=[]
            for step in range(a.steps):
                # Replicator's zero-delta capture pauses the timeline. A
                # World.step call can then silently do nothing. Explicitly
                # advance PhysX and require a measured gravity/contact response.
                sim.simulate(1/240,step/240);sim.fetch_results()
                if step%60==0:app.update()
                if step>=a.steps-120 and step%8==0:
                    position,quat=objects.get_world_poses()
                    sample.append(dict(position=np.asarray(position).copy(),velocity=np.asarray(objects.get_velocities()).copy(),
                                       force=np.asarray(objects.get_net_contact_forces(dt=1/240)).copy()))
            entry['final_image']=capture('settled')
            final=np.asarray(objects.get_world_poses()[0])
            last=np.asarray([x['velocity'] for x in sample])
            linear=np.linalg.norm(last[:,:,:3],axis=2).max(axis=0)
            angular=np.linalg.norm(last[:,:,3:],axis=2).max(axis=0)
            drift=np.linalg.norm(final-initial,axis=1)
            values={n:dict(final_position_m=final[i].tolist(),drift_m=float(drift[i]),
                           max_final_linear_speed_m_s=float(linear[i]),max_final_angular_speed_rad_s=float(angular[i]),
                           final_contact_force_N=float(np.linalg.norm(sample[-1]['force'][i]))) for i,n in enumerate(names)}
            entry.update(objects=values,physics_steps=a.steps,physics_dt_s=1/240,
                         criteria=dict(max_drift_m=.035,max_final_linear_speed_m_s=.05,max_final_angular_speed_rad_s=.35),
                         criteria_scope='Resource stability checks, not benchmark success thresholds')
            assert np.isfinite(final).all() and np.isfinite(last).all(),'Nonfinite PhysX state'
            assert np.max(drift)>1e-5,'No measured gravity response; physics may not have advanced'
            assert np.linalg.norm(sample[-1]['force'],axis=-1).max()>1e-4,'No measured support contact'
            assert np.max(drift)<.035,('Unstable initial placement',values)
            assert np.max(linear)<.05 and np.max(angular)<.35,('Props not at rest',values)
            if particle_enabled:
                final_particles=np.asarray(particle_prim.GetPointsAttr().Get())
                assert final_particles.shape==initial_particles.shape and np.isfinite(final_particles).all()
                movement=float(np.linalg.norm(final_particles-initial_particles,axis=1).max())
                container='pitcher' if group=='pour_water' else 'spread_jar'
                position,quat=objects.get_world_poses()
                from scipy.spatial.transform import Rotation
                ci=names.index(container);q=quat[ci]
                local=Rotation.from_quat([*q[1:],q[0]]).inv().apply(final_particles-position[ci])
                radius=.072 if container=='pitcher' else .044
                height=.21 if container=='pitcher' else .09
                contained=(np.linalg.norm(local[:,:2],axis=1)<radius)&(local[:,2]>0)&(local[:,2]<height)
                entry['particles']=dict(count=len(final_particles),max_motion_m=movement,
                                        containment_fraction=float(contained.mean()),
                                        min_local_z_m=float(local[:,2].min()),max_local_z_m=float(local[:,2].max()),
                                        max_local_radius_m=float(np.linalg.norm(local[:,:2],axis=1).max()),
                                        below_container_count=int((local[:,2]<=0).sum()),
                                        outside_radius_count=int((np.linalg.norm(local[:,:2],axis=1)>=radius).sum()),
                                        declared_particle_volume_ml=spec['material_model']['particle_volume_ml'])
                np.savez_compressed(capture_dir/'particle_evidence.npz',positions=final_particles,
                                    initial_positions=initial_particles,container_position=position[ci],container_quaternion_wxyz=q)
                assert movement>1e-5,'No particle dynamics/readback observed'
                assert contained.mean()>.98,('Initial material leaks',entry['particles'])
            entry['status']='PASS'
            print('MODEL_PHYSICS_PASS',group,len(names),float(np.max(drift)),flush=True)
        except Exception:
            import traceback
            entry['error']=traceback.format_exc();print(entry['error'],flush=True)
        finally:
            if rgb is not None and product is not None:
                rgb.detach([product.path]);product.destroy()
            if world is not None:world.stop()
            World.clear_instance();context.close_stage()
            (OUT/('material_validation.json' if a.material_variant else 'isaac_validation.json')).write_text(json.dumps(report,indent=2)+'\n')
    report['status']='PASS' if report['groups'] and all(r['status']=='PASS' for r in report['groups']) else 'FAIL'
finally:
    (OUT/('material_validation.json' if a.material_variant else 'isaac_validation.json')).write_text(json.dumps(report,indent=2)+'\n')
    app.close()
