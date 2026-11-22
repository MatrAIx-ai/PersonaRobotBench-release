"""Pure measurement processing; no policy-written completion flags are consumed."""
import copy
import math


def read_pose(prim):
    positions, orientations = prim.get_world_poses()
    def row(value):
        return (value.numpy() if hasattr(value, 'numpy') else value)[0].tolist()
    return {'position': row(positions), 'orientation_wxyz': row(orientations)}


def geometry_dimensions(stage, path):
    """Body-local geometry bounds, independent of its world rotation."""
    from pxr import UsdGeom, Usd, Gf
    root = stage.GetPrimAtPath(path)
    cache = UsdGeom.XformCache()
    inverse = cache.GetLocalToWorldTransform(root).GetInverse()
    points = []
    # Combining world-aligned compound bounds before undoing rotation inflates
    # dimensions. Transform each primitive's extent corners to body space first.
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Boundable):
            continue
        shape = UsdGeom.Boundable(prim)
        extent = UsdGeom.Boundable.ComputeExtentFromPlugins(shape, Usd.TimeCode.Default()) or shape.GetExtentAttr().Get()
        if not extent:
            continue
        matrix = cache.GetLocalToWorldTransform(prim) * inverse
        for x in (extent[0][0], extent[1][0]):
            for y in (extent[0][1], extent[1][1]):
                for z in (extent[0][2], extent[1][2]):
                    points.append(matrix.Transform(Gf.Vec3d(x,y,z)))
    if not points:
        raise ValueError('No measurable geometry at ' + path)
    return [max(p[i] for p in points)-min(p[i] for p in points) for i in range(3)]



class ContactMapper:
    def __init__(self, config):
        self.config = config
        self.paths = {c['prim_path']: [n] for n, c in config['objects'].items()}
        self.paths.update({'/World/Regions/' + n: [r['support']] for n, r in config['regions'].items()})
        self.paths.update({'/World/Robot': ['robot'], '/World/Board': ['board']})

    def names(self, path):
        for prefix in sorted(self.paths, key=len, reverse=True):
            if path == prefix or path.startswith(prefix + '/'):
                return self.paths[prefix]
        return [path]

    def convert(self, path0, path1, point, normal, impulse, dt):
        """PhysX normal points from collider1 toward collider0; impulse is N s."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Positive physics timestep required')
        force = math.sqrt(sum(float(v)**2 for v in impulse)) / dt
        output = []
        for path, other, sign in ((path0, path1, 1), (path1, path0, -1)):
            names = self.names(path)
            for name in names:
                if name in self.config['objects']:
                    output.append({'body': name, 'other': self.names(other)[0],
                                   'point': list(map(float, point)), 'normal': [sign*float(v) for v in normal],
                                   'force_n': force/len(names)})
        return output


class MarkCoverage:
    """Irreversible per-cell mark removal driven only by measured board contacts."""
    def __init__(self, config, criteria):
        self.config, self.criteria = config, criteria
        self.values = {n: [1.] * len(points) for n, points in config.get('mark_cells', {}).items()}

    def update(self, objects, contacts):
        for contact in contacts:
            if (contact['body'] != 'eraser' or contact['other'] != 'board'
                    or contact['force_n'] < self.criteria['board_contact_force_n']):
                continue
            point = contact['point']
            radius = self.criteria['eraser_radius_m']
            if math.dist(point, objects['eraser']['position']) > radius:
                continue
            for name, points in self.config['mark_cells'].items():
                for i, cell in enumerate(points):
                    if math.dist(point, cell) <= radius:
                        self.values[name][i] = 0.
        return copy.deepcopy(self.values)
