"""Render saved measured G1 rigid-body poses with independent stage readback.

Replays trace.json only: the timeline never plays, nothing is resimulated, and
every written body matrix is read back from the stage before a frame is kept.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import traceback
import numpy as np

SIZE = (960, 720)
p = argparse.ArgumentParser()
p.add_argument('--run', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--assets', type=Path, required=True)
p.add_argument('--fps', type=int, default=25)  # the gait's 0.26 s stride aliases at the H1 render's 6 fps
p.add_argument('--label', default='CONTROL')
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=False)
trace = json.loads((a.run/'trace.json').read_text())
report = json.loads((a.run/'verification.json').read_text())
assert trace and report['body_paths']
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'width': SIZE[0], 'height': SIZE[1], 'renderer': 'RaytracedLighting',
                     'active_gpu': 0, 'physics_gpu': 0, 'multi_gpu': False, 'limit_cpu_threads': 8,
                     'extra_args': ['--/renderer/multiGpu/enabled=false']})
writer = None
try:
    import omni.usd
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics
    from PIL import Image, ImageDraw
    from scipy.spatial.transform import Rotation
    from interaction_geometry import author_pose
    from v2d_g1_walk_control import USD_RELATIVE
    stage = omni.usd.get_context().get_stage()
    robot = stage.DefinePrim('/World/G1', 'Xform')
    robot.GetReferences().AddReference(str(a.assets/USD_RELATIVE))
    # g1_minimal's three box colliders are visible geometry; a replay shows the robot, not its colliders.
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdGeom.Imageable(prim).MakeInvisible()

    def box(path, center, size, colour):
        cube = UsdGeom.Cube.Define(stage, path)
        cube.GetSizeAttr().Set(1.)
        cube.AddTranslateOp().Set(Gf.Vec3f(*center))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        cube.GetDisplayColorAttr().Set([Gf.Vec3f(*colour)])

    xs = np.array([r['root_position'][0] for r in trace])
    ys = np.array([r['root_position'][1] for r in trace])
    low, high = int(np.floor(xs.min()))-3, int(np.ceil(xs.max()))+4
    middle, span = float(ys.mean()), 12.
    box('/World/Ground', ((low+high)/2, middle, -.05), (high-low, span, .1), (.16, .18, .22))
    # One-metre stripes so progression reads from any single frame; the x=0 stripe is the start line.
    for x in range(low, high+1):
        colour = (.95, .65, .1) if x == 0 else (.55, .58, .62)
        box(f'/World/Stripe_{x-low}', (x, middle, .001), (.03 if x else .05, span, .002), colour)
    # G1's white shell washes out under the H1 render's 1800 dome; a low dome plus a key light keeps its shape.
    UsdLux.DomeLight.Define(stage, '/World/Light').GetIntensityAttr().Set(350.)
    key = UsdLux.DistantLight.Define(stage, '/World/Key')
    key.GetIntensityAttr().Set(1400.)
    key.GetAngleAttr().Set(2.)
    UsdGeom.XformCommonAPI(key).SetRotate(Gf.Vec3f(55, 0, 35))
    camera = UsdGeom.Camera.Define(stage, '/World/Camera')
    camera.GetFocalLengthAttr().Set(24.)
    camera.GetHorizontalApertureAttr().Set(36.)
    product = rep.create.render_product('/World/Camera', SIZE)
    rgb = rep.AnnotatorRegistry.get_annotator('rgb')
    rgb.attach([product])
    for _ in range(10):
        app.update()
    def grab():
        # A cold shader cache returns an empty annotator buffer until the first frame exists.
        for _ in range(120):
            data = np.asarray(rgb.get_data(), dtype=np.uint8)
            if data.ndim == 3 and data.size:
                return data[:, :, :3]
            rep.orchestrator.step(rt_subframes=8, delta_time=0.)
        raise RuntimeError('Renderer produced no frame')

    times = [r['t'] for r in trace]
    indices = np.searchsorted(times, np.arange(times[0], times[-1], 1/a.fps))
    snapshots = set(np.linspace(0, len(indices)-1, 8).astype(int))
    images, manifest, max_error = [], [], 0.
    start = next((r for r in trace if r['t'] >= 2.), trace[0])['root_position']
    log = (a.out/'encoder.log').open('w')
    writer = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                               '-s', f'{SIZE[0]}x{SIZE[1]}', '-r', str(a.fps), '-i', '-', '-an', '-c:v', 'libx264',
                               '-threads', '2', '-pix_fmt', 'yuv420p', str(a.out/'replay.mp4')],
                              stdin=subprocess.PIPE, stderr=log)
    for sequence, idx in enumerate(indices):
        row = trace[int(idx)]
        poses = {}
        for path, pos, q in zip(report['body_paths'], row['body_positions'], row['body_quaternions_wxyz']):
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
            matrix[:3, 3] = pos
            poses[path] = matrix
        author_pose(stage, poses)
        # Follow the root in plan, from behind the robot's left, at a fixed height.
        focus = np.array([row['root_position'][0], row['root_position'][1], .5])
        eye = focus+[-1.2, -2.1, .3]
        camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*focus), Gf.Vec3d(0, 0, 1)).GetInverse())
        rep.orchestrator.step(rt_subframes=4, delta_time=0.)
        cache = UsdGeom.XformCache()
        for path, expected in poses.items():
            actual = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T
            max_error = max(max_error, float(np.max(np.abs(actual-expected))))
        assert max_error < 1e-5, 'Saved measured body pose mismatch'
        array = grab()
        if sequence == 0:
            for _ in range(15):
                if array.size and array.std() > 8:
                    break
                rep.orchestrator.step(rt_subframes=8, delta_time=0.)
                array = grab()
        assert array.size and array.std() > 8, 'Blank replay'
        image = Image.fromarray(array)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, SIZE[0], 44), fill='black')
        forces = np.array(row['foot_contact_forces'])[:, 2]
        draw.text((10, 6), f"V2D G1 {report.get('clip', a.label)} | saved measured physics t={row['t']:.2f}s | "
                           f"x={row['root_position'][0]-start[0]:+.2f}m y={row['root_position'][1]-start[1]:+.2f}m "
                           f"z={row['root_position'][2]:.3f}m", fill='white')
        draw.text((10, 24), f"cmd vx,vy,wz={row['command'][0]:+.2f},{row['command'][1]:+.2f},{row['command'][2]:+.2f} | "
                            f"measured {row['measured_base_velocity'][0]:+.2f},{row['measured_base_velocity'][1]:+.2f},"
                            f"{row['measured_base_velocity'][2]:+.2f} | foot Fz L={forces[0]:.0f}N R={forces[1]:.0f}N", fill='white')
        writer.stdin.write(np.asarray(image).tobytes())
        if sequence in snapshots:
            name = f'frame_{sequence:04d}.png'
            image.save(a.out/name)
            images.append(image)
            manifest.append(dict(path=name, simulation_time_s=row['t'], trace_index=int(idx)))
    writer.stdin.close()
    assert writer.wait(timeout=60) == 0
    writer = None
    log.close()
    sheet = Image.new('RGB', (960, 360))
    for i, image in enumerate(images):
        sheet.paste(image.resize((240, 180)), ((i % 4)*240, (i//4)*180))
    sheet.save(a.out/'contact_sheet.jpg')
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    result = dict(status='PASS_SAVED_STATE_RENDER', trace_sha256=sha(a.run/'trace.json'),
                  verification_sha256=sha(a.run/'verification.json'), video_sha256=sha(a.out/'replay.mp4'),
                  frames=len(indices), fps=a.fps, snapshots=manifest, max_body_matrix_readback_error=max_error,
                  scope='Saved measured rigid-body transforms; no source/reference animation or resimulation')
    (a.out/'render_verification.json').write_text(json.dumps(result, indent=2))
except BaseException:
    # app.close() ends the process with status 0, so report the failure before it runs.
    traceback.print_exc()
    (a.out/'render_failed.txt').write_text(traceback.format_exc())
    raise
finally:
    if writer is not None:
        writer.stdin.close()
        writer.wait(timeout=60)
    app.close()
