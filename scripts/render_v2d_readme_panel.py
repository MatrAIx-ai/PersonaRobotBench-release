"""Render a README panel from public measured contact states, without simulation."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import osqp

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('--number', type=int, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--frames', type=int, default=100)
a = p.parse_args()


def read(path):
    content = path.read_bytes() if path.exists() else gzip.decompress(Path(str(path)+'.gz').read_bytes())
    return json.loads(content)


release = read(ROOT/'motion_player/interaction/release_index.json')
row = next(r for r in release['rows'] if r['number'] == a.number)
folder = ROOT/row['output_root']/row['tag']
record = read(folder/'verification.json')
trace = read(folder/'trace.json')
scene = ROOT/row['scene']/'initial.usda'
assert record['scene_sha256'] == hashlib.sha256(scene.read_bytes()).hexdigest()
a.output.mkdir(parents=True, exist_ok=False)
from isaacsim import SimulationApp

gpu = int(os.environ.get('ISAAC_GPU_INDEX', '1'))
app = SimulationApp({'headless': True, 'width': 640, 'height': 480,
    'renderer': 'RaytracedLighting', 'active_gpu': gpu, 'physics_gpu': gpu,
    'multi_gpu': False, 'limit_cpu_threads': 8, 'create_new_stage': False,
    'extra_args': ['--/app/vulkan=true', '--/renderer/multiGpu/enabled=false', '--/renderer/asyncInit=false']})
try:
    import omni.usd
    import omni.replicator.core as rep
    from pxr import UsdGeom, Gf
    from PIL import Image
    from interaction_geometry import joint_graph, forward_kinematics, author_pose
    ctx = omni.usd.get_context()
    ctx.open_stage(str(scene))
    for _ in range(20):
        app.update()
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    root, graph = joint_graph(stage)
    spec = read(scene.parent/'scene.json')
    camera = UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'))
    camera.GetFocalLengthAttr().Set(28.)
    if row['kind'] == 'jar':
        center = np.array(trace[0]['objects']['jar']['position'])+[0, 0, .05]
        eye = center+root[:3, :3]@np.array([.65, -.45, .30])
    else:
        center = np.mean([s['center'] for s in spec['supports'].values()], axis=0)+[0, 0, .08]
        eye = center+root[:3, :3]@np.array([.80, -.55, .40])
        if spec.get('storage'):
            eye = center+root[:3, :3]@np.array([-.85, 1.20, .60])
        if spec.get('headphone'):
            center = np.array(trace[0]['head']['position'])+[0, 0, -.12]
            eye = center+root[:3, :3]@np.array([.85, -.65, .30])
    camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*center), Gf.Vec3d(0, 0, 1)).GetInverse())
    product = rep.create.render_product('/World/Camera', (640, 480))
    rgb = rep.AnnotatorRegistry.get_annotator('rgb')
    rgb.attach([product])
    indexes = np.linspace(0, len(trace)-1, a.frames).astype(int)
    frames = []
    for sequence, idx in enumerate(indexes):
        frame = trace[idx]
        q = dict(zip(record['joint_names'], frame['joint_positions_rad']))
        author_pose(stage, forward_kinematics(root, graph, q))
        states = [(spec['objects'][name]['path'], obj) for name, obj in frame['objects'].items()]
        if 'head' in frame:
            states.append(('/World/HeadProxy', frame['head']))
        for path, state in states:
            prim = stage.GetPrimAtPath(path)
            prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*state['position']))
            w, x, y, z = state['quaternion_wxyz']
            prim.GetAttribute('xformOp:orient').Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
        rep.orchestrator.step(rt_subframes=8 if sequence == 0 else 2, delta_time=0.)
        pixels = np.asarray(rgb.get_data(), dtype=np.uint8)[:, :, :3]
        assert pixels.std() > 8
        name = f'{sequence:04d}.png'
        Image.fromarray(pixels).save(a.output/name)
        frames.append(dict(path=name, t=float(frame['t']), phase=frame.get('phase', '')))
    manifest = dict(number=a.number, scene=row['scene'], tag=row['tag'],
        scene_sha256=record['scene_sha256'], renderer='Isaac Sim RTX', gpu=gpu,
        scope='Measured authored contact state replay; physics paused; independent playback speeds; no source-human motion',
        frames=frames)
    (a.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print('README_PANEL_RENDER_PASS', a.number, len(frames), flush=True)
finally:
    app.close()
