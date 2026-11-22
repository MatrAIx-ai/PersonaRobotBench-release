"""Conserved PhysX PBD material and measured particle-state recording."""
import numpy as np
from b01_physics import Environment


def add_particles(scene,spec,points,spacing,volume_per_particle_m3=None,viscosity=.0000017,
                  cohesion=.01,surface_tension=.0074,friction=.1,adhesion=0.,color=(.12,.48,.82)):
    import carb
    from omni.physx.bindings import _physx
    from omni.physx.scripts import particleUtils,physicsUtils
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import PhysxSchema,Gf
    carb.settings.get_settings().set_bool(_physx.SETTING_UPDATE_PARTICLES_TO_USD,True)
    carb.settings.get_settings().set_bool(_physx.SETTING_UPDATE_TO_USD,True)
    SimulationManager.enable_usd_notice_handler(True)
    api=PhysxSchema.PhysxSceneAPI.Apply(scene.stage.GetPrimAtPath('/World/Physics'))
    api.CreateEnableGPUDynamicsAttr(True);api.CreateBroadphaseTypeAttr('GPU')
    rest=spacing/2;contact=spacing*.84
    system=particleUtils.add_physx_particle_system(scene.stage,'/World/MaterialSystem',simulation_owner='/World/Physics',
        contact_offset=contact,rest_offset=rest,particle_contact_offset=contact,
        solid_rest_offset=rest,fluid_rest_offset=rest,solver_position_iterations=8,max_velocity=4.,enable_ccd=True,
        non_particle_collision_enabled=True,global_self_collision_enabled=True)
    particleUtils.add_pbd_particle_material(scene.stage,'/World/ParticleMaterial',friction=friction,damping=.05,
        viscosity=viscosity,cohesion=cohesion,adhesion=adhesion,surface_tension=surface_tension)
    physicsUtils.add_physics_material_to_prim(scene.stage,system.GetPrim(),'/World/ParticleMaterial')
    volume=spacing**3 if volume_per_particle_m3 is None else volume_per_particle_m3
    pointset=particleUtils.add_physx_particleset_points(scene.stage,'/World/MaterialParticles',
        [Gf.Vec3f(*map(float,p)) for p in points],[Gf.Vec3f(0,0,0)]*len(points),[spacing]*len(points),
        '/World/MaterialSystem',True,True,0,volume*1000.,0.)
    pointset.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    spec.update(particle_count=len(points),particle_volume_m3=volume,particle_mass_kg=volume*1000.,
        particle_path='/World/MaterialParticles',particle_system_path='/World/MaterialSystem',
        particle_parameters=dict(spacing_m=spacing,rest_offset_m=rest,contact_offset_m=contact,
            viscosity=viscosity,cohesion=cohesion,surface_tension=surface_tension,friction=friction,adhesion=adhesion,
            density_kg_m3=1000.,calibration='Declared equal-volume PBD material; not experimentally calibrated'),
        particle_pose_updates_after_reset=0,particle_creation_or_deletion_after_reset=0)


def vessel(scene,path,position,radius,height,color,robot_parent=None):
    """Hollow 24-sided vessel; local origin is the inner bottom plane."""
    from pxr import UsdGeom,UsdPhysics,Gf
    scene.body(path,position,.25)
    if robot_parent:
        offset=np.asarray(position)-np.asarray(robot_parent[1])
        scene.joint('pitcher_tilt',robot_parent[0],path,'Y',-10.,130.,offset0=offset,
                    stiffness=1000.,damping=50.,force=50.,revolute=True)
    else:
        fixed=UsdPhysics.FixedJoint.Define(scene.stage,path+'/mount')
        fixed.CreateBody1Rel().SetTargets([path]);fixed.CreateLocalPos0Attr(Gf.Vec3f(*position))
    scene.shape(path+'/bottom',[0,0,-.008],[2*(radius+.006),2*(radius+.006),.016],color,kind='cylinder')
    for i,angle in enumerate(np.linspace(0,2*np.pi,24,endpoint=False)):
        p=np.array([(radius+.003)*np.cos(angle),(radius+.003)*np.sin(angle),height/2])
        prim=scene.shape(path+f'/wall_{i:02d}',p,[.006,2*(radius+.006)*np.tan(np.pi/24),height],color)
        x=UsdGeom.Xformable(prim);rotate=x.AddRotateZOp();rotate.Set(float(np.rad2deg(angle)))
        ops=x.GetOrderedXformOps();translate=next(o for o in ops if o.GetOpType()==UsdGeom.XformOp.TypeTranslate)
        scale=next(o for o in ops if o.GetOpType()==UsdGeom.XformOp.TypeScale)
        x.SetXformOpOrder([translate,rotate,scale])
    return dict(wall_count=24,inner_apothem_m=radius,inner_bottom_z_m=0.,rim_z_m=height)


class ParticleEnvironment(Environment):
    def setup_views(self):
        self.world.get_physics_context().enable_gpu_dynamics(True)
        self.world.get_physics_context().set_broadphase_type('GPU')

    def on_reset(self):
        import omni.usd
        from pxr import UsdGeom
        self.active_stage=omni.usd.get_context().get_stage()
        self.points=UsdGeom.Points(self.active_stage.GetPrimAtPath(self.spec['particle_path']))
        self.particle_trace=[];self.particle_times=[];self.particle_record_steps=[]
        self.contact_impulse=None

    def read_particles(self):
        points=np.array(self.points.GetPointsAttr().Get(),dtype=np.float32)
        if points.shape!=(self.spec['particle_count'],3) or not np.isfinite(points).all():
            raise RuntimeError('Particle loss/duplication or nonfinite material state')
        fresh=self.steps%16==0 or not self.particle_trace
        if fresh:
            self.particle_trace.append(points.copy());self.particle_times.append(self.time);self.particle_record_steps.append(self.steps)
        return points,dict(particle_frame_index=len(self.particle_trace)-1,particle_frame_fresh=fresh)
