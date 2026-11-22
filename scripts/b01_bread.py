"""Declared coarse cohesive bread: actual PhysX bond fracture and measured separation."""
import numpy as np
from scipy.spatial.transform import Rotation
from b01_physics import Environment
from interaction_scoring import signal

ORIGIN=np.array([.5,0.,.94]);TOP=.75
SIZE=np.array([.035,.08,.04]);BOND='/World/MaterialBond'
PARTS=['/World/Bread/left','/World/Bread/right']


def build(scene,spec):
    from pxr import UsdGeom,UsdPhysics,Gf
    tool=scene.cartesian(ORIGIN)
    wedge=UsdGeom.Mesh.Define(scene.stage,tool+'/blade')
    points=[[-.008,-.05,.025],[.008,-.05,.025],[0,-.05,-.025],
            [-.008,.05,.025],[.008,.05,.025],[0,.05,-.025]]
    wedge.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    wedge.CreateFaceVertexCountsAttr([3,3,4,4,4])
    wedge.CreateFaceVertexIndicesAttr([0,2,1,3,4,5,0,1,4,3,1,2,5,4,2,0,3,5])
    wedge.CreateSubdivisionSchemeAttr('none');wedge.CreateDisplayColorAttr([Gf.Vec3f(.72,.76,.8)])
    UsdPhysics.CollisionAPI.Apply(wedge.GetPrim());UsdPhysics.MeshCollisionAPI.Apply(wedge.GetPrim()).CreateApproximationAttr('convexHull')
    scene.shape('/World/Board',[.5,0,TOP-.02],[.55,.35,.04],(.55,.38,.21))
    material=scene.material('/World/BreadMaterial',friction=.7)
    for i,path in enumerate(PARTS):
        scene.body(path,[.5+(-1 if i==0 else 1)*.01775,0,TOP+.0205],.025)
        scene.shape(path+'/bulk',[0,0,0],SIZE,(.78,.63,.39),material=material)
    bond=UsdPhysics.FixedJoint.Define(scene.stage,BOND)
    bond.CreateBody0Rel().SetTargets([PARTS[0]]);bond.CreateBody1Rel().SetTargets([PARTS[1]])
    bond.CreateLocalPos0Attr(Gf.Vec3f(.01775,0,0));bond.CreateLocalPos1Attr(Gf.Vec3f(-.01775,0,0))
    bond.CreateBreakForceAttr(8.);bond.CreateBreakTorqueAttr(.3);bond.CreateCollisionEnabledAttr(True)
    spec.update(checker='food_slicing',scope='AUTHORED_COARSE_COHESIVE_BREAD_BREAKABLE_BOND',
        origin=ORIGIN.tolist(),camera_target=[.5,0,.78],parts=PARTS,part_dimensions_m=SIZE.tolist(),
        material_bond={'path':BOND,'break_force_N':8.,'break_torque_Nm':.3},
        assumptions=['Two coarse rigid bread cells joined as one connected material component before cutting',
                     'Physical wedge blade fractures an 8 N/0.3 Nm bond; no scripted bond deletion or food pose commands',
                     'Minimum two-slice authored fixture, not source loaf/count reconstruction or continuum fracture',
                     'Separation uses conservative bounds of measured oriented cells; material identities and mass are conserved'])


class TaskEnvironment(Environment):
    skills={'cut':'Lower the driven wedge through the bonded seam, then retract and settle.',
            'separate':'Push the right slice farther away using physical tool contact.',
            'observe':'Hold and inspect measured topology/gap.', 'done':'End the episode.'}

    def setup_views(self):
        from isaacsim.core.prims import RigidPrim
        self.food=self.world.scene.add(RigidPrim(PARTS,name='food_contact',reset_xform_properties=False,
            track_contact_forces=True,contact_filter_prim_paths_expr=[['/World/Robot/Z'] for _ in PARTS],max_contact_count=4096))

    def on_reset(self):
        from physx_joint_events import JointBreakObserver
        self.observer=JointBreakObserver();self.contact_impulse=0.

    def after_step(self):
        self.observer.pump(self.time)
        forces=np.asarray(self.food.get_contact_force_matrix(dt=self.dt))
        self.contact_impulse+=float(np.linalg.norm(forces,axis=-1).sum())*self.dt

    def measure(self,state):
        broken=any(e['joint_path']==BOND for e in self.observer.events)
        boxes=[];retained=0.
        for path in PARTS:
            body=state[path];r=Rotation.from_quat(body['quaternion'][[1,2,3,0]]).as_matrix()
            extent=np.abs(r)@(SIZE/2);position=body['position'];boxes.append((position-extent,position+extent))
            if abs(position[0]-.5)<.275 and abs(position[1])<.175 and position[2]>TOP-.002:retained+=.5
        gap=float(np.linalg.norm(np.maximum(np.maximum(boxes[0][0]-boxes[1][1],boxes[1][0]-boxes[0][1]),0.)))
        components=({name:{'thickness_m':float(SIZE[0]),'gap_m':gap} for name in ['left','right']}
                    if broken else {'whole':{'thickness_m':.0705,'gap_m':0.}})
        material=dict(components=components,uncut_fraction=0. if broken else 1.,retained_fraction=retained)
        return {'cut_state':signal(material,'1')},dict(material=material,bond_broken=broken)

    def execute(self,action):
        result=self.common_action(action)
        if result is not None:return result
        speed=float(action.get('speed_scale',1.));skill=action['skill']
        if skill=='cut':
            self.move(self.targets(drive_X=0.,drive_Z=0.),.6/speed,'align')
            self.move(self.targets(drive_Z=TOP+.0255-ORIGIN[2]),3./speed,'cut')
            self.move(self.targets(drive_Z=0.),1./speed,'retract')
        elif skill=='separate':
            self.move(self.targets(drive_X=0.,drive_Z=0.),.6/speed,'align')
            self.move(self.targets(drive_Z=TOP+.04-ORIGIN[2]),1./speed,'engage')
            self.move(self.targets(drive_X=.06),2./speed,'separate')
            self.move(self.targets(drive_Z=0.),.8/speed,'retract')
        else:return dict(status='failed',reason='Unsupported skill')
        self.move(self.command,1.,'settle')
        return dict(status='success' if self.observer.events else 'failed',measurements=self.frames[-1]['measurements'])

    def reference(self):return ['cut']

    def wrong_action(self):self.move(self.targets(drive_X=.10),4.,'motion_above_food_without_contact')
