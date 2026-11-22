"""RTX replay of a recorded pour episode: measured water particles, jug and cup poses. Never used to score or resimulate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import traceback

import numpy as np

from components_pour import CUP, PARTICLES, PITCHER


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--frames', type=int, default=96)
    p.add_argument('--fps', type=int, default=8)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    report = json.loads((a.run / 'result.json').read_text())
    frames = json.loads((a.run / 'measurements.json').read_text())
    trace = np.load(a.run / 'water_trace.npz')
    times = trace['time']
    if len(frames) != len(times):
        raise ValueError(f'measurements ({len(frames)}) and water trace ({len(times)}) differ in length')
    gpu = int(os.environ.get('ISAAC_GPU_INDEX', '0'))
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True, width=960, height=720, renderer='RaytracedLighting', active_gpu=gpu, physics_gpu=gpu, multi_gpu=False,
                             limit_cpu_threads=8, create_new_stage=False,
                             extra_args=['--/app/vulkan=true', '--/renderer/multiGpu/enabled=false', '--/renderer/asyncInit=false']))
    process = None
    try:
        import omni.replicator.core as rep
        import omni.usd
        from PIL import Image, ImageDraw
        from pxr import Gf, UsdGeom, UsdPhysics
        ctx = omni.usd.get_context()
        ctx.open_stage(str((a.run / 'initial.usda').resolve()))
        for _ in range(8):
            app.update()
        stage = ctx.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        # Only the recorded states below are shown. The timeline never plays, so nothing is simulated here.
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
        cache = UsdGeom.XformCache()

        def pose_setter(path):
            prim = stage.GetPrimAtPath(path)
            parent = np.array(cache.GetLocalToWorldTransform(prim.GetParent())).T
            inverse = np.linalg.inv(parent)
            xform = UsdGeom.Xformable(prim)
            xform.ClearXformOpOrder()
            op = xform.AddTransformOp()

            def apply(position, quaternion_wxyz):
                w, x, y, z = map(float, quaternion_wxyz)
                rotation = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
                world = np.eye(4)
                world[:3, :3] = rotation
                world[:3, 3] = np.asarray(position, float)
                # Gf matrices are row-major with translation in the last row.
                op.Set(Gf.Matrix4d((inverse @ world).T.tolist()))
            return apply

        set_pitcher, set_cup = pose_setter(PITCHER), pose_setter(CUP)
        points = UsdGeom.Points(stage.GetPrimAtPath(PARTICLES)).GetPointsAttr()
        center = np.asarray(trace['cup_position'][0], float) + [0.03, 0.0, 0.07]
        eye = center + [0.28, -0.78, 0.26]
        camera = UsdGeom.Camera.Define(stage, '/World/PourReviewCamera')
        camera.CreateFocalLengthAttr(36.)
        camera.CreateHorizontalApertureAttr(36.)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
        camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*center), Gf.Vec3d(0, 0, 1)).GetInverse())
        product = rep.create.render_product(str(camera.GetPath()), (960, 720))
        rgb = rep.AnnotatorRegistry.get_annotator('rgb')
        rgb.attach([product])
        process = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '960x720', '-r', str(a.fps), '-i', '-', '-an',
                                    '-c:v', 'libx264', '-threads', '2', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(a.out / 'replay.mp4')], stdin=subprocess.PIPE)
        indices = np.linspace(0, len(times) - 1, a.frames).astype(int)
        selected = set(np.linspace(0, a.frames - 1, 12).astype(int))
        task = (report.get('task') or {}).get('task_outcome')
        persona = (report.get('persona') or {}).get('outcome')
        images, stills = [], []
        for k, index in enumerate(indices):
            set_pitcher(trace['pitcher_position'][index], trace['pitcher_quaternion_wxyz'][index])
            set_cup(trace['cup_position'][index], trace['cup_quaternion_wxyz'][index])
            points.Set([Gf.Vec3f(*map(float, q)) for q in trace['particle_positions'][index]])
            rep.orchestrator.step(rt_subframes=4 if k == 0 else 2, delta_time=0.)
            array = np.asarray(rgb.get_data(), np.uint8)[:, :, :3]
            assert array.shape == (720, 960, 3) and array.std() > 8
            image = Image.fromarray(array)
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 960, 92), fill='black')
            water = frames[index]['water']
            draw.text((10, 7), f"Clip {report['parameters']['clip']} | recorded PBD water | {report['parameters']['mode']} | t={times[index]:.2f}s", fill='white')
            draw.text((10, 27), 'AUTHORED kinematic mount: the jug follows stage joint targets (stage not drawn); not a recovered human grasp', fill='white')
            draw.text((10, 47), f"{trace['labels'][index]} | cup {water['cup_ml']:.1f} ml | pitcher {water['pitcher_ml']:.1f} ml | outside {water['outside_ml']:.1f} ml", fill='white')
            draw.text((10, 69), f'Final checker: task {task} / persona {persona}', fill='white')
            process.stdin.write(np.asarray(image).tobytes())
            if k in selected:
                name = f'frame_{k:03d}.jpg'
                image.save(a.out / name)
                images.append(image)
                stills.append(dict(t=float(times[index]), file=name))
        process.stdin.close()
        assert process.wait(timeout=60) == 0
        process = None
        sheet = Image.new('RGB', (960, 180 * ((len(images) + 3) // 4)), (20, 25, 30))
        for i, image in enumerate(images):
            sheet.paste(image.resize((240, 180)), ((i % 4) * 240, (i // 4) * 180))
        sheet.save(a.out / 'contact_sheet.jpg')
        images[-1].save(a.out / 'final.png')
        (a.out / 'render_manifest.json').write_text(json.dumps(dict(
            status='PASS_RENDERED_MEASURED_STATES', scope='Visualization only, no score changes',
            trace_sha256=hashlib.sha256((a.run / 'water_trace.npz').read_bytes()).hexdigest(),
            report_sha256=hashlib.sha256((a.run / 'result.json').read_bytes()).hexdigest(), frames=stills,
            source_sim_seconds=float(times[-1] - times[0]), playback_seconds=a.frames / a.fps,
            time_compression=float(times[-1] - times[0]) / (a.frames / a.fps)), indent=2) + '\n')
    except BaseException:
        (a.out / 'error.txt').write_text(traceback.format_exc())
        traceback.print_exc()
    finally:
        if process is not None:
            process.kill()
            process.wait()
        app.close()


if __name__ == '__main__':
    main()
