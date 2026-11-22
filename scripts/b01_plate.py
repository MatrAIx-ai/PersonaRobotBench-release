"""Free plate acquired/lifted by opposed frictional jaw contact, without attachment."""
import numpy as np
from scipy.spatial.transform import Rotation
from b01_physics import Environment
from interaction_scoring import signal

ORIGIN = np.array([.50, 0., 1.0])
RADIUS = .07
HEIGHT = .008
TABLE_TOP = .75


def build(scene, spec):
    material = scene.material('/World/GripMaterial', friction=1.5)
    end = scene.cartesian(ORIGIN)
    for name, sign in [('left', -1), ('right', 1)]:
        path = '/World/Robot/'+name;offset = np.array([sign*.095, 0., -.04])
        scene.body(path, ORIGIN+offset, .1)
        scene.joint('jaw_'+name, end, path, 'X', -.06, .06, offset0=offset,
                    stiffness=600., damping=20., force=12.)
        scene.shape(path+'/pad', [0,0,0], [.012,.065,.006], (.15,.2,.25), material=material)
        scene.shape(path+'/finger', [sign*.006,0,.025], [.008,.025,.05], (.2,.4,.6), collision=False)
    scene.body('/World/Plate', [.5,0,TABLE_TOP+HEIGHT/2+.001], .15)
    scene.shape('/World/Plate/disk', [0,0,0], [2*RADIUS,2*RADIUS,HEIGHT], (.85,.85,.82),
                kind='cylinder', material=material)
    scene.shape('/World/Table', [.5,0,TABLE_TOP-.025], [.6,.5,.05], (.43,.3,.20), material=material)
    spec.update(origin=ORIGIN.tolist(), radius_m=RADIUS, height_m=HEIGHT, plate_mass_kg=.15,
                friction=1.5, table_top_m=TABLE_TOP, camera_target=[.5,0,.82],
                assumptions=['Shared authored flat circular plate; original food/cutlery and kitchens not reconstructed',
                             'Fixed Cartesian gripper with physically opposed friction pads; no plate constraint or pose target',
                             'Slip is a conservative bound from measured relative linear/angular velocities',
                             'Grasp reference is latched only after measured contact on both opposed jaws'])


class PlateEnvironment(Environment):
    skills = {'approach':'Lower open jaws beside the plate rim.',
              'grasp':'Close both driven jaws; requires measured opposed contact.',
              'lift':'Lift the gripper 0.10 m while maintaining its jaw commands.',
              'release':'Open jaws physically; the plate can fall.',
              'observe':'Hold drives and inspect measured contact and stability.', 'done':'End the episode.'}

    def setup_views(self):
        from isaacsim.core.prims import RigidPrim
        self.plate = self.world.scene.add(RigidPrim('/World/Plate', name='plate_contacts', reset_xform_properties=False,
            track_contact_forces=True, contact_filter_prim_paths_expr=['/World/Robot/left','/World/Robot/right','/World/Table'],
            max_contact_count=4096))

    def on_reset(self):
        self.grasp_reference = None
        self.contact_impulse = 0.

    def after_step(self):
        force = np.asarray(self.plate.get_contact_force_matrix(dt=self.dt))[0]
        self.contact_impulse += float(np.linalg.norm(force[:2], axis=-1).sum())*self.dt

    def measure(self, state):
        plate = state['/World/Plate'];palm = state['/World/Robot/Z']
        rot = Rotation.from_quat(plate['quaternion'][[1,2,3,0]])
        palm_rot = Rotation.from_quat(palm['quaternion'][[1,2,3,0]])
        relative = palm_rot.inv().apply(plate['position']-palm['position'])
        relative_rot = palm_rot.inv()*rot
        forces = np.linalg.norm(np.asarray(self.plate.get_contact_force_matrix(dt=self.dt))[0], axis=-1)
        held = bool(np.all(forces[:2] >= .5))
        if held and self.grasp_reference is None:
            self.grasp_reference = (relative.copy(), relative_rot)
        if not held:self.grasp_reference = None
        drift = float(np.linalg.norm(relative-self.grasp_reference[0])) if held else 1.
        angle = float((self.grasp_reference[1].inv()*relative_rot).magnitude()) if held else np.pi
        delta_v = plate['velocity'][:3]-palm['velocity'][:3]-np.cross(palm['velocity'][3:],plate['position']-palm['position'])
        slip = float(np.linalg.norm(delta_v)+RADIUS*np.linalg.norm(plate['velocity'][3:]-palm['velocity'][3:]))
        rotation = rot.as_matrix();extent = RADIUS*np.linalg.norm(rotation[2,:2])+HEIGHT/2*abs(rotation[2,2])
        values = {'hand_contact_force':(float(forces[:2].sum()),'N'),
                  'hand_object_translation_drift':(drift,'m'), 'hand_object_rotation_drift':(angle,'rad'),
                  'contact_slip_speed':(slip,'m/s'), 'object_control_source':('contact_dynamics','1'),
                  'support_clearance':(float(plate['position'][2]-extent-TABLE_TOP),'m'),
                  'support_contact_force':(float(forces[2]),'N')}
        return {k:signal(v,u) for k,(v,u) in values.items()}, dict(contact_forces_N=forces.tolist(), grasp_reference_latched=held)

    def execute(self, action):
        result = self.common_action(action)
        if result is not None:return result
        speed = float(action.get('speed_scale',1.));skill=action['skill']
        if skill == 'approach':
            q=self.targets(drive_Z=TABLE_TOP+HEIGHT/2+.04-ORIGIN[2],jaw_left=0.,jaw_right=0.)
            self.move(q,2./speed,'approach')
        elif skill == 'grasp':
            closing=.040*float(action.get('grip_scale',1.))
            self.move(self.targets(jaw_left=closing,jaw_right=-closing),1.5/speed,'grasp')
        elif skill == 'lift':
            z=min(.15,float(self.command[self.names.index('drive_Z')])+.10)
            self.move(self.targets(drive_Z=z),2./speed,'lift')
        elif skill == 'release':
            self.move(self.targets(jaw_left=0.,jaw_right=0.),1./speed,'release')
        else:return dict(status='failed',reason='Unsupported skill')
        self.move(self.command,.5,'settle')
        m=self.frames[-1]['measurements']
        success = self.grasp_reference is not None if skill=='grasp' else m['support_clearance']['value']>.02 if skill=='lift' else True
        return dict(status='success' if success else 'failed', measurements=m)

    def reference(self):
        return ['approach','grasp','lift']

    def wrong_action(self):
        for skill in ['approach','lift']:self.execute(dict(skill=skill,speed_scale=1.))


TaskEnvironment = PlateEnvironment
