"""Replay saved measured PhysX link states of a gesture episode; no simulation, inference or new success."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

SIZE = (960, 720)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--label', default='')
    a = p.parse_args()
    run, out = a.run.resolve(), a.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    report = json.loads((run/'verification.json').read_text()); trace = json.loads((run/'trace.json').read_text()); paths = report['link_paths']
    assert trace and len(paths) == len(trace[0]['link_positions_m'])
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True, width=SIZE[0], height=SIZE[1], renderer='RaytracedLighting', active_gpu=0, physics_gpu=0,
                             multi_gpu=False, limit_cpu_threads=8, create_new_stage=False, extra_args=['--/renderer/multiGpu/enabled=false']))
    encoder = None
    try:
        import omni.usd, omni.timeline, omni.replicator.core as rep
        from pxr import Gf, UsdGeom, UsdLux, UsdPhysics
        from PIL import Image
        context = omni.usd.get_context(); context.open_stage(str(run/'initial.usda')); stage = context.get_stage()
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if prim.IsA(UsdPhysics.Joint):
                UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
        hidden = []
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            # Sharpa hands replace the stock rubber-hand visuals; display only, saved states are untouched.
            if ('/Body/' in path and prim.GetName() in ('left_rubber_hand', 'right_rubber_hand')) or prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdGeom.Imageable(prim).CreateVisibilityAttr().Set('invisible'); hidden.append(path)
        key = UsdLux.DistantLight.Define(stage, '/World/Key'); key.GetIntensityAttr().Set(1500.); key.GetAngleAttr().Set(3.)
        UsdGeom.XformCommonAPI(key).SetRotate(Gf.Vec3f(55, 0, 60))
        ops = []
        for path in paths:
            xf = UsdGeom.Xformable(stage.GetPrimAtPath(path)); op = xf.MakeMatrixXform(); xf.SetResetXformStack(True); ops.append(op)
        omni.timeline.get_timeline_interface().pause()
        product = rep.create.render_product('/World/Camera', SIZE); rgb = rep.AnnotatorRegistry.get_annotator('rgb'); rgb.attach([product])

        def grab():
            for _ in range(120):
                data = np.asarray(rgb.get_data(), dtype=np.uint8)
                if data.ndim == 3 and data.size and float(data[..., :3].std()) > 1:
                    return data[..., :3]
                rep.orchestrator.step(rt_subframes=4, delta_time=0.)
            raise RuntimeError('Renderer produced no frame')

        encoder = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{SIZE[0]}x{SIZE[1]}',
                                    '-r', '30', '-i', '-', '-an', '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', str(out/'replay.mp4')], stdin=subprocess.PIPE)
        keep = set(np.linspace(0, len(trace)-1, 6).astype(int)); maximum = 0.; saved = []
        for i, frame in enumerate(trace):
            for op, pos, quat in zip(ops, frame['link_positions_m'], frame['link_quaternions_wxyz']):
                m = Gf.Matrix4d(1); m.SetRotate(Gf.Quatd(float(quat[0]), Gf.Vec3d(*map(float, quat[1:])))); m.SetTranslateOnly(Gf.Vec3d(*map(float, pos))); op.Set(m)
            app.update(); rep.orchestrator.step(rt_subframes=4 if i == 0 else 1, delta_time=0.)
            pixels = grab(); encoder.stdin.write(np.ascontiguousarray(pixels).tobytes())
            if i in keep:
                cache = UsdGeom.XformCache()
                for path, pos in zip(paths, frame['link_positions_m']):
                    maximum = max(maximum, float(np.max(abs(np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)).ExtractTranslation())-pos))))
                name = f'frame_{i:05d}.png'; Image.fromarray(pixels).save(out/name); saved.append(name)
        encoder.stdin.close(); assert encoder.wait(timeout=60) == 0; encoder = None
        assert maximum < 1e-5, maximum
        sheet = Image.new('RGB', (960, 480))
        for n, name in enumerate(saved):
            sheet.paste(Image.open(out/name).resize((320, 240)), ((n % 3)*320, (n//3)*240))
        sheet.save(out/'contact_sheet.jpg', quality=90)
        digest = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
        (out/'render_verification.json').write_text(json.dumps(dict(status='PASS_SAVED_STATE_RENDER', frames=len(trace), fps=30, max_pose_error_m=maximum, hidden_visuals=len(hidden),
            trace_sha256=digest(run/'trace.json'), replay_sha256=digest(out/'replay.mp4')), indent=2)+'\n')
        print('GESTURE_RENDER_OK', len(trace), maximum, flush=True)
    finally:
        if encoder is not None:
            encoder.stdin.close(); encoder.wait(timeout=60)
        app.close()


if __name__ == '__main__':
    main()
