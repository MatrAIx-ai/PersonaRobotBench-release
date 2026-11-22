"""Conservative convex-geometry distances on measured articulation samples.

Uses native collider geometry (including instance proxies), not render meshes.
Non-uniform sphere scales use a circumscribed sphere. Static home triangle
meshes are bounded by their convex hull; these bounds may report
less clearance, never manufacture clearance across a concavity. This sampled
kinematic audit complements native 120 Hz contact reports; it is not continuous
collision detection or a hardware safety certificate.
"""
from itertools import combinations
import numpy as np


def _nearest_simplex(points):
    best = None
    for size in range(1, min(4, len(points)) + 1):
        for ids in combinations(range(len(points)), size):
            p = points[list(ids)]
            a = np.block([[p @ p.T, np.ones((size, 1))],
                          [np.ones((1, size)), np.zeros((1, 1))]])
            w = np.linalg.lstsq(a, np.r_[np.zeros(size), 1.], rcond=None)[0][:size]
            if np.min(w) < -1e-8:
                continue
            v = w @ p
            if best is None or v @ v < best[0]:
                best = (v @ v, v, p[w > 1e-9])
    return best[1], best[2]


def convex_distance(a, b, tolerance=1e-7):
    """GJK distance lower/upper bounds for callable convex support mappings."""
    v = a(np.array([1., 0., 0.])) - b(np.array([-1., 0., 0.]))
    simplex = np.array([v])
    lower = 0.
    for _ in range(64):
        upper = float(np.linalg.norm(v))
        if upper < tolerance:
            return 0., upper
        w = a(-v) - b(v)
        lower = max(lower, float(v @ w) / upper)
        if upper - lower <= tolerance or np.any(np.linalg.norm(simplex - w, axis=1) < 1e-10):
            return max(0., lower), upper
        v, simplex = _nearest_simplex(np.vstack([simplex, w]))
    # A lower bound is valid even if convergence is slow; retain the interval.
    return max(0., lower), float(np.linalg.norm(v))


class Collider:
    def __init__(self, stage, prim, body):
        from pxr import UsdGeom
        from .kinematics import usd_transform
        self.path, self.body = str(prim.GetPath()), body
        self.kind = prim.GetTypeName()
        world = usd_transform(stage, self.path)
        self.local = np.linalg.inv(usd_transform(stage, body)) @ world if body else world
        self.pose = world
        self.axis = 'XYZ'.index(prim.GetAttribute('axis').Get() or 'Z') if self.kind == 'Cylinder' else 2
        self.radius = float(prim.GetAttribute('radius').Get() or 0.)
        self.height = float(prim.GetAttribute('height').Get() or 0.)
        self.size = float(prim.GetAttribute('size').Get() or 0.)
        self.points = None
        if self.kind == 'Mesh':
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            from scipy.spatial import ConvexHull, QhullError
            try:
                points = points[ConvexHull(points).vertices]
            except QhullError:
                pass  # Flat wall quad: its convex support remains well-defined.
            self.points = points
        elif self.kind not in ('Cube', 'Cylinder', 'Sphere'):
            raise ValueError('Unsupported collider: ' + self.path + ' ' + self.kind)

    def support(self, direction):
        if self.kind == 'Sphere':
            # PhysX warns that a non-uniformly scaled sphere need not match its
            # visual ellipsoid. The maximum-scale sphere conservatively bounds
            # both; native G1 foot spheres have uniform scale.
            radius=self.radius*float(np.linalg.norm(self.pose[:3,:3],ord=2))
            return self.pose[:3,3]+radius*direction/max(np.linalg.norm(direction),1e-15)
        d = self.pose[:3, :3].T @ direction
        if self.kind == 'Mesh':
            p = self.points[np.argmax(self.points @ d)]
        elif self.kind == 'Cube':
            p = np.sign(d) * self.size / 2
        elif self.kind == 'Sphere':
            p = self.radius * d / max(np.linalg.norm(d), 1e-15)
        else:
            radial = d.copy(); radial[self.axis] = 0
            p = self.radius * radial / max(np.linalg.norm(radial), 1e-15)
            p[self.axis] = np.sign(d[self.axis]) * self.height / 2
        return self.pose[:3, :3] @ p + self.pose[:3, 3]

    def bounds(self):
        axes = np.eye(3)
        return (np.array([self.support(-a)[i] for i, a in enumerate(axes)]),
                np.array([self.support(a)[i] for i, a in enumerate(axes)]))


class ClearanceAudit:
    def __init__(self, stage, kinematics):
        from pxr import Usd, UsdPhysics
        self.k = kinematics
        self.colliders = []
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.CollisionAPI) or prim.GetAttribute('physics:collisionEnabled').Get() is False:
                continue
            parent = prim
            while parent and not parent.HasAPI(UsdPhysics.RigidBodyAPI):
                parent = parent.GetParent()
            body = str(parent.GetPath()) if parent else None
            self.colliders.append(Collider(stage, prim, body))
        self.robot = [c for c in self.colliders if c.path.startswith('/World/Robot/')]
        self.environment = [c for c in self.colliders if not c.path.startswith('/World/Robot/')]
        self.adjacent = {frozenset((j.parent, j.child)) for j in self.k.by_name.values()}
        # A joint without a collider is an intermediate frame, not a surface.
        bodies = {c.body for c in self.robot}
        for body in bodies:
            current = body
            while current in self.k.by_child:
                parent = self.k.by_child[current].parent
                self.adjacent.add(frozenset((body, parent)))
                if parent in bodies:
                    break
                current = parent
        self.samples = []

    def sample(self, row, selected):
        from .kinematics import transform
        poses = {b:self.k.fk(row['joints'], b) for b in {c.body for c in self.robot}}
        if row.get('link_poses'):
            poses.update({b:transform(p['position'],p['orientation_wxyz']) for b,p in row['link_poses'].items()})
        for name, state in row['objects'].items():
            poses['/World/Objects/' + name] = transform(state['position'], state['orientation_wxyz'])
        for c in self.colliders:
            if c.body in poses:
                c.pose = poses[c.body] @ c.local
        bounds = {c.path:c.bounds() for c in self.colliders}
        groups = {'self': [], 'environment': [], 'idle_environment': []}
        for i, a in enumerate(self.robot):
            for b in self.robot[i+1:]:
                if a.body == b.body or frozenset((a.body, b.body)) in self.adjacent:
                    continue
                groups['self'].append((a,b))
            for b in self.environment:
                if b.path.startswith('/World/Floor') and '_ankle_roll_link' in a.path:
                    continue
                if b.body == '/World/Objects/' + selected and '/left_hand/' in a.path:
                    continue  # Intended native grasp; separately measured.
                groups['environment'].append((a,b))
                if '/right_' in a.path:
                    groups['idle_environment'].append((a,b))
        result = {'time_s':row['time_s'], 'phase':row['phase'],
                  'pose_source':'measured_link_poses' if row.get('link_poses') else 'measured_joints_FK'}
        for name, pairs in groups.items():
            best = {'lower_m':float('inf'),'upper_m':float('inf'),'pair':None}
            for a,b in pairs:
                alo,ahi=bounds[a.path]; blo,bhi=bounds[b.path]
                broad=float(np.linalg.norm(np.maximum(0.,np.maximum(alo-bhi,blo-ahi))))
                if broad >= best['upper_m']:
                    continue
                lo,hi=convex_distance(a.support,b.support)
                if lo < best['lower_m']:
                    best={'lower_m':lo,'upper_m':hi,'pair':[a.path,b.path]}
            result[name]=best
        self.samples.append(result)
        return result

    def report(self):
        return {'method':'Native convex collider GJK lower/upper bounds; home mesh convex envelopes; sampled measured joints',
                'robot_colliders':len(self.robot),'environment_colliders':len(self.environment),
                'excluded_adjacent_body_pairs':[sorted(p) for p in sorted(self.adjacent,key=lambda p:sorted(p))],
                'exceptions':['same rigid body','adjacent collider-bearing bodies','foot-floor support','selected bottle-left hand grasp'],
                'samples':self.samples}


class IdleArmPlanner:
    """Choose modest, neutral-wrist shoulder/elbow poses with native clearance.

    This task-local finite search coordinates the unused arm with the active
    arm and waist. It is deliberately not a general collision planner.
    """
    def __init__(self, stage, kinematics):
        from itertools import product
        from .motion import arm_joint_names
        self.audit = ClearanceAudit(stage, kinematics)
        self.names = arm_joint_names('right')
        self.right = [c for c in self.audit.robot if any('/'+n in c.path for n in
                      ['right_shoulder','right_elbow','right_wrist','right_hand'])]
        self.right_paths = {c.path for c in self.right}
        self.neutral = np.array([.4,-.15,0.,.4,0.,0.,0.])
        self.candidates = [np.r_[v,0.,0.,0.] for v in product(
            [.1,.25,.4,.55,.7],[-.15,-.225,-.3,-.375,-.45],[-.6,-.3,0.,.3,.6],[.2,.4,.6,.8,1.])]
        self.calls = 0

    def choose(self, positions):
        k=self.audit.k
        for c in self.audit.colliders:
            if c.body and c.body.startswith('/World/Robot/'):
                c.pose=k.fk(positions,c.body)@c.local
        static={c.path:c.bounds() for c in self.audit.colliders if c.path not in self.right_paths}
        previous=np.array([positions[n] for n in self.names]);previous[4:]=0.
        weights=np.array([1.,2.,.6,.5,1.,1.,1.])
        candidates=[previous,self.neutral]+self.candidates
        candidates.sort(key=lambda v:float(np.sum(weights*(v-self.neutral)**2)+2.*np.sum((v-previous)**2)))
        for candidate in candidates:
            q=dict(positions);q.update(zip(self.names,candidate))
            for c in self.right:c.pose=k.fk(q,c.body)@c.local
            bounds=dict(static);bounds.update({c.path:c.bounds() for c in self.right})
            safe=True
            for a in self.right:
                if not safe:break
                for b in self.audit.colliders:
                    if a.path==b.path or (a.body and a.body==b.body) or (b.body and frozenset((a.body,b.body)) in self.audit.adjacent):continue
                    if b.path in self.right_paths and b.path<a.path:continue
                    margin=.005 if b.path in self.right_paths else .015
                    alo,ahi=bounds[a.path];blo,bhi=bounds[b.path]
                    if np.linalg.norm(np.maximum(0.,np.maximum(alo-bhi,blo-ahi)))>=margin:continue
                    lo,_=convex_distance(a.support,b.support)
                    if lo<margin:safe=False;break
            if safe:
                self.calls+=1
                return dict(zip(self.names,candidate.tolist()))
        raise ValueError('No neutral-wrist idle-arm candidate clears native geometry')
