"""Author optional real PhysX PBD liquid/viscous-material scene variants.

Particle parameters are explicit coarse approximations, not calibrated food
rheology. Never promotes the variant or changes benchmark thresholds.
"""
import json
import os
from pathlib import Path
import numpy as np
import osqp
from isaacsim import SimulationApp

ROOT=Path(__file__).resolve().parents[1]
gpu=int(os.environ.get('ISAAC_GPU_INDEX','3'))
app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,limit_cpu_threads=4,
                      create_new_stage=False,extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false']))
try:
    from pxr import Gf,Sdf,Usd,UsdGeom,UsdShade,PhysxSchema
    from omni.physx.scripts import particleUtils,physicsUtils
    for group in ['pour_water','spread_almond_butter','spread_jelly']:
        folder=ROOT/'motion_player/task_models/groups'/group
        original=Usd.Stage.Open(str(folder/'initial.usda'))
        target=folder/'material_initial.usda'
        original.GetRootLayer().Export(str(target))
        stage=Usd.Stage.Open(str(target))
        scene=PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath('/World/Physics'))
        scene.CreateEnableGPUDynamicsAttr(True);scene.CreateBroadphaseTypeAttr('GPU')
        system=particleUtils.add_physx_particle_system(stage,'/World/MaterialSystem',simulation_owner='/World/Physics',
                    contact_offset=.005,rest_offset=.004,particle_contact_offset=.005,
                    solid_rest_offset=.004,fluid_rest_offset=.003,solver_position_iterations=8,
                    max_velocity=3.,non_particle_collision_enabled=True,global_self_collision_enabled=True)
        water=group=='pour_water'
        material='/World/ParticleMaterial'
        particleUtils.add_pbd_particle_material(stage,material,friction=.1 if water else .5,damping=.05,
                    viscosity=.0000017 if water else .05,cohesion=.01 if water else .3,
                    adhesion=0. if water else .1,surface_tension=.0074 if water else .1)
        physicsUtils.add_physics_material_to_prim(stage,system.GetPrim(),material)
        center=np.array([.74,.23,.815]) if water else np.array([.97,.32,.815])
        radius=.055 if water else .033
        layers=4 if water else 5
        spacing=.006
        points=[]
        for x in np.arange(-radius,radius+1e-9,spacing):
            for y in np.arange(-radius,radius+1e-9,spacing):
                if x*x+y*y>radius*radius:continue
                for k in range(layers):points.append(Gf.Vec3f(*(center+[x,y,k*spacing])))
        amount_ml=200. if water else 45.
        particle_mass=amount_ml/len(points)/1000*(1. if water else 1.1)
        particles=particleUtils.add_physx_particleset_points(stage,'/World/MaterialParticles',points,
                    [Gf.Vec3f(0,0,0)]*len(points),[.006]*len(points),'/World/MaterialSystem',True,True,0,particle_mass,0.)
        particles.CreateDisplayColorAttr([Gf.Vec3f(.12,.48,.82) if water else Gf.Vec3f(.62,.39,.18) if group.endswith('butter') else Gf.Vec3f(.45,.06,.19)])
        old_surface='/World/Objects/pitcher/WaterSurface' if water else '/World/Objects/spread_jar/IngredientSurface'
        stage.GetPrimAtPath(old_surface).SetActive(False)
        stage.GetRootLayer().Save()
        spec=json.loads((folder/'scene.json').read_text())
        spec['material_model']=dict(kind='PhysX_PBD_particles',particle_path='/World/MaterialParticles',
              system_path='/World/MaterialSystem',count=len(points),particle_volume_ml=amount_ml/len(points),
              particle_mass_kg=particle_mass,initial_amount_ml=amount_ml,
              substance_id='water' if water else 'almond_butter' if group.endswith('butter') else 'jelly',
              simulation_requires='GPU PhysX dynamics',calibration='Coarse uncalibrated PBD material approximation')
        spec['missing_success_evidence']=[
              'Validated physical transfer by a grasped tool or pitcher',
              'Particle-based quantity/coverage measurement calibration and a full successful demonstration']
        (folder/'material_scene.json').write_text(json.dumps(spec,indent=2)+'\n')
        print('MATERIAL_VARIANT',group,len(points),flush=True)
finally:app.close()
