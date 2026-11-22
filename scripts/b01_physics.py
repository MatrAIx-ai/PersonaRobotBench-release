"""Shared authored scene and measured-state infrastructure for B01 task adapters.

Only robot joint-drive targets are commanded during execution. Object and
material state changes must come from the declared physical model.
"""
import copy
import json
from pathlib import Path
import numpy as np

PERSONA = {'id': None, 'status': 'N/A', 'reason': 'No validated source-persona checker for this adapter'}


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


class Scene:
    def __init__(self, path):
        from pxr import Usd, UsdGeom, UsdPhysics, UsdLux, Gf
        self.stage = Usd.Stage.CreateNew(str(path))
        UsdGeom.SetStageUpAxis(self.stage, 'Z');UsdGeom.SetStageMetersPerUnit(self.stage, 1.)
        self.stage.SetDefaultPrim(UsdGeom.Xform.Define(self.stage, '/World').GetPrim())
        physics = UsdPhysics.Scene.Define(self.stage, '/World/Physics')
        physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1));physics.CreateGravityMagnitudeAttr(9.81)
        UsdLux.DomeLight.Define(self.stage, '/World/Light').CreateIntensityAttr(1200.)
        self.paths = [];self.joints = []

    def material(self, path, friction=1., restitution=0.):
        from pxr import UsdShade, UsdPhysics
        material = UsdShade.Material.Define(self.stage, path)
        physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics.CreateStaticFrictionAttr(friction);physics.CreateDynamicFrictionAttr(friction)
        physics.CreateRestitutionAttr(restitution)
        return material

    def body(self, path, position, mass=1., tracked=True):
        from pxr import UsdGeom, UsdPhysics, PhysxSchema, Gf
        prim = UsdGeom.Xform.Define(self.stage, path).GetPrim()
        transform = UsdGeom.Xformable(prim)
        transform.AddTranslateOp().Set(Gf.Vec3d(*position));transform.AddOrientOp().Set(Gf.Quatf(1))
        UsdPhysics.RigidBodyAPI.Apply(prim);UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
        api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        api.CreateSolverPositionIterationCountAttr(32);api.CreateSolverVelocityIterationCountAttr(8)
        if tracked:self.paths.append(path)
        return prim

    def shape(self, path, position, size, color, kind='box', collision=True, material=None):
        from pxr import UsdGeom, UsdPhysics, UsdShade, PhysxSchema, Gf
        if kind == 'cylinder':
            shape = UsdGeom.Cylinder.Define(self.stage, path)
            shape.CreateRadiusAttr(size[0]/2);shape.CreateHeightAttr(size[2]);shape.CreateAxisAttr('Z')
        else:
            shape = UsdGeom.Cube.Define(self.stage, path);shape.CreateSizeAttr(1.)
            shape.AddScaleOp().Set(Gf.Vec3f(*size))
        # Translation precedes local scale in the authored xform operation order.
        translate = shape.AddTranslateOp();translate.Set(Gf.Vec3d(*position))
        if kind != 'cylinder':shape.SetXformOpOrder([translate, *[o for o in shape.GetOrderedXformOps() if o != translate]])
        shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        if collision:
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
            api = PhysxSchema.PhysxCollisionAPI.Apply(shape.GetPrim())
            api.CreateContactOffsetAttr(.0002);api.CreateRestOffsetAttr(0.)
        if material:
            UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material, materialPurpose='physics')
        return shape.GetPrim()

    def joint(self, name, body0, body1, axis, lower, upper, offset0=(0,0,0),
              stiffness=20000., damping=300., force=100., revolute=False):
        from pxr import UsdPhysics, Gf
        cls = UsdPhysics.RevoluteJoint if revolute else UsdPhysics.PrismaticJoint
        joint = cls.Define(self.stage, '/World/Robot/'+name)
        joint.CreateBody0Rel().SetTargets([body0]);joint.CreateBody1Rel().SetTargets([body1])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*offset0));joint.CreateAxisAttr(axis)
        joint.CreateLowerLimitAttr(lower);joint.CreateUpperLimitAttr(upper)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), 'angular' if revolute else 'linear')
        drive.CreateStiffnessAttr(stiffness);drive.CreateDampingAttr(damping);drive.CreateMaxForceAttr(force)
        self.joints.append(name)
        return joint

    def cartesian(self, origin):
        from pxr import UsdPhysics, Gf
        base = self.body('/World/Robot/base', origin, tracked=False)
        UsdPhysics.ArticulationRootAPI.Apply(base)
        fixed = UsdPhysics.FixedJoint.Define(self.stage, '/World/Robot/anchor')
        fixed.CreateBody1Rel().SetTargets([base.GetPath()]);fixed.CreateLocalPos0Attr(Gf.Vec3f(*origin))
        previous = '/World/Robot/base'
        self.shape(previous+'/rail', [0,0,.15], [.05,.05,.3], (.15,.4,.6), collision=False)
        for axis in 'XYZ':
            path = '/World/Robot/'+axis
            self.body(path, origin, .3)
            self.joint('drive_'+axis, previous, path, axis, -.8, .8)
            self.shape(path+'/carriage', [0,0,0], [.035,.035,.025], (.15,.4,.6), collision=False)
            previous = path
        return previous

    def save(self):
        self.stage.GetRootLayer().Save()


class Environment:
    dt = 1/240

    def __init__(self, args, spec, scene):
        import omni.physx
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation, RigidPrim
        self.args, self.spec, self.scene = args, spec, scene
        self.time = 0.;self.steps = 0;self.phase = 'initial_settle'
        self.frames = [];self.trace = [];self.events = []
        self.world = World(physics_dt=self.dt, rendering_dt=self.dt, physics_prim_path='/World/Physics', device='cpu')
        self.robot = self.world.scene.add(Articulation('/World/Robot', name='robot'))
        self.bodies = self.world.scene.add(RigidPrim(scene.paths, name='tracked', reset_xform_properties=False))
        self.setup_views()
        self.world.reset()
        self.names = list(self.robot.dof_names)
        if set(self.names) != set(scene.joints):raise RuntimeError('Unexpected robot DOF mapping')
        self.command = np.array([spec.get('initial_joints', {}).get(n, 0.) for n in self.names], np.float32)
        self.robot.set_joint_positions(self.command[None]);self.robot.set_joint_velocities(np.zeros_like(self.command)[None])
        self.sim = omni.physx.get_physx_simulation_interface()
        self.on_reset()
        self.move(self.command, 1., 'initial_settle')
        self.initial = copy.deepcopy(self.frames[-1])

    def setup_views(self):
        pass

    def on_reset(self):
        pass

    def sample(self):
        positions, quaternions = self.bodies.get_world_poses()
        velocities = self.bodies.get_velocities()
        q = self.robot.get_joint_positions()[0]
        if not np.isfinite(np.r_[positions.ravel(), quaternions.ravel(), velocities.ravel(), q]).all():
            raise RuntimeError('Nonfinite physical state')
        state = {path:dict(position=positions[i], quaternion=quaternions[i], velocity=velocities[i])
                 for i,path in enumerate(self.bodies.prim_paths)}
        measurements, extra = self.measure(state)
        self.frames.append(dict(t=self.time, measurements=measurements))
        self.trace.append(dict(t=self.time, phase=self.phase, robot_q=q.tolist(),
            positions=positions.tolist(), quaternions_wxyz=quaternions.tolist(), **extra))

    def move(self, target, seconds, phase):
        # Preserve preload on unchanged axes (especially opposed grip drives).
        # Restarting from compressed measured jaw positions would release grip
        # whenever another Cartesian axis starts moving.
        target = np.asarray(target, np.float32);start = self.command.copy()
        self.phase = phase;steps = max(1, round(seconds/self.dt))
        for i in range(steps):
            w=(i+1)/steps;w=w*w*(3-2*w)
            self.robot.set_joint_position_targets((start*(1-w)+target*w)[None])
            self.sim.simulate(self.dt, self.time);self.sim.fetch_results()
            self.time += self.dt;self.steps += 1
            self.after_step()
            if self.steps%4 == 0:self.sample()
        self.command = target.copy()

    def after_step(self):
        pass

    def targets(self, **values):
        q = self.command.copy()
        for name,value in values.items():q[self.names.index(name)] = value
        return q

    def check(self):
        from interaction_scoring import score
        return score(self.spec, self.spec['config'], self.initial, self.frames)

    def observe(self):
        return dict(time_s=self.time, clip_id=self.args.clip, source_sample=self.spec['source_sample'],
            persona=PERSONA, scope=self.spec['scope'], measurements=self.frames[-1]['measurements'],
            task_checker=self.check()[0], skills=self.skills)

    def record(self, events):
        self.events = events;write(self.args.out/'execution_events.json', events)

    def common_action(self, action):
        if action['skill'] == 'done':return dict(status='success', finished=True, task_checker=self.check()[0])
        if action['skill'] == 'observe':
            self.move(self.command, max(.1, float(action['duration_s'])), 'observe')
            return dict(status='success')
        return None
