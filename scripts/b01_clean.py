"""Proposed plate-cleaning criterion: physically remove conserved loose dry residue."""
import numpy as np
from b01_physics import Environment
from components_spread_clean_metrics import CLEAN, cleaning, check_clean
from interaction_scoring import signal

ORIGIN=np.array([.34,0.,.94]);TOP=.78;CENTER=np.array([.5,0.])


def build(scene,spec):
    tool=scene.cartesian(ORIGIN)
    scene.shape(tool+'/pad',[0,0,0],[.020,.210,.012],(.15,.55,.65))
    scene.shape('/World/Table',[.5,0,.70],[.65,.50,.06],(.43,.30,.20))
    scene.shape('/World/Plate',[.5,0,TOP-.01],[.20,.20,.02],(.84,.84,.81),kind='cylinder')
    paths=[]
    for x in np.linspace(-.06,.06,9):
        for y in np.linspace(-.06,.06,9):
            path=f'/World/Dirt/part_{len(paths):03d}';paths.append(path)
            scene.body(path,[.5+x,y,TOP+.004],.0004)
            scene.shape(path+'/residue',[0,0,0],[.006]*3,(.42,.17,.055))
    spec.update(dirt_paths=paths,origin=ORIGIN.tolist(),camera_target=[.5,0,.80],checker='proposed_cleaning',
                scope='AUTHORED_PLATE_LOOSE_DRY_RESIDUE_PROPOSED_CRITERIA',
                assumptions=['Original per-sample task criteria are absent; these proposed criteria need team review',
                             'Clamped horizontal plate and rigid sponge-pad; no source grasp, cloth or liquid reconstruction',
                             '81 conserved rigid residue pieces; removals measured from geometry, never deleted'])


class TaskEnvironment(Environment):
    skills={'wipe_right':'Lower sponge-pad and sweep left to right over the plate.',
            'wipe_left':'Lower sponge-pad and sweep right to left over the plate.',
            'observe':'Hold drives and inspect residual area/count.', 'done':'End the episode.'}

    def setup_views(self):
        from isaacsim.core.prims import RigidPrim
        self.tool=self.world.scene.add(RigidPrim('/World/Robot/Z',name='tool_contacts',reset_xform_properties=False,
            track_contact_forces=True,contact_filter_prim_paths_expr=self.spec['dirt_paths'],max_contact_count=16384))

    def on_reset(self):self.contact_impulse=0.

    def after_step(self):
        force=np.asarray(self.tool.get_contact_force_matrix(dt=self.dt))[0]
        self.contact_impulse+=float(np.linalg.norm(force,axis=-1).sum())*self.dt

    def measure(self,state):
        points=np.array([state[p]['position'] for p in self.spec['dirt_paths']])
        metrics=cleaning(points,CENTER,TOP)
        return {k:signal(v,'1') for k,v in metrics.items() if k!='finite'},dict(metrics=metrics)

    def check(self):
        if self.spec['config']['thresholds'] != CLEAN:raise ValueError('Proposed criterion version changed')
        convert=lambda row:dict(t=row['t'],metrics={k:v['value'] for k,v in row['measurements'].items()})
        result=check_clean(convert(self.initial),[convert(row) for row in self.frames],self.contact_impulse)
        result.update(criteria_status='PROPOSED_REVIEW_REQUIRED',scope=self.spec['scope'])
        return result,self.spec['config'],dict(initial=self.initial,frames=self.frames,contact_impulse_Ns=self.contact_impulse)

    def execute(self,action):
        common=self.common_action(action)
        if common is not None:return common
        skill=action['skill'];speed=float(action.get('speed_scale',1.))
        if skill not in ('wipe_right','wipe_left'):return dict(status='failed',reason='Unsupported skill')
        start,end=(.35,.65) if skill=='wipe_right' else (.65,.35)
        self.move(self.targets(drive_Z=TOP+.12-ORIGIN[2]),.5/speed,'retract')
        self.move(self.targets(drive_X=start-ORIGIN[0]),.8/speed,'align')
        self.move(self.targets(drive_Z=TOP+.007-ORIGIN[2]),.8/speed,'contact')
        self.move(self.targets(drive_X=end-ORIGIN[0]),3./speed,skill)
        self.move(self.targets(drive_Z=TOP+.12-ORIGIN[2]),.7/speed,'release')
        self.move(self.command,1.,'settle')
        return dict(status='success',measurements=self.frames[-1]['measurements'])

    def reference(self):return ['wipe_right']

    def wrong_action(self):
        self.move(self.targets(drive_X=.30),4.,'motion_above_plate_without_contact')
