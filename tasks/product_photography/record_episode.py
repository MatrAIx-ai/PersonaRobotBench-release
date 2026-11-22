"""Record drive-only camera manipulation, native contacts and actual RTX frames."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
sys.path[:0] = [str(ROOT), str(REPO), str(ROOT.parent)]


def source_hashes(dependencies=()):
    paths = list(ROOT.glob('*.py')) + list((ROOT / 'config').glob('*.json'))
    paths += list((ROOT / 'scenes').glob('*.usda'))
    paths += list((REPO / 'tasks/beverage_selection/_support').glob('*.py'))
    paths += [REPO / 'tasks/beverage_selection/config/physical_execution.json',
              REPO / 'scripts/persona_task_logic.py', REPO / 'scripts/draft_task_logic.py',
              REPO / 'scripts/manipulation_scoring.py', REPO / 'scripts/manipulation_evidence.py',
              REPO / 'home_backgrounds/product_photography_home_initial.usda']
    paths += [Path(p) for p in dependencies]
    return {str(p.resolve().relative_to(REPO)) if p.resolve().is_relative_to(REPO) else str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--persona', choices=['A', 'B', 'C'], required=True)
    parser.add_argument('--control', choices=['baseline', 'wrong_view', 'noop'], default='baseline')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scene', choices=['home', 'task'], default='home')
    parser.add_argument('--video', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--max-steps', type=int, default=12000)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error('Use a fresh output directory')
    if args.video and not shutil.which('ffmpeg'):
        parser.error('ffmpeg is required for video recording')
    out.mkdir(parents=True)
    sources = source_hashes()
    (out / 'sources.json').write_text(json.dumps(sources, indent=2) + '\n')
    (out / 'command.json').write_text(json.dumps(sys.argv, indent=2) + '\n')
    rows, frames, sim, encoder = [], [], None, None
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'width': 960, 'height': 720,
                         'renderer': 'RayTracedLighting', 'disable_viewport_updates': True})
    try:
        import numpy as np
        import carb
        import omni.usd
        import omni.graph.core as og
        import omni.replicator.core as rep
        from pxr import Usd, UsdGeom
        from PIL import Image
        from isaacsim.core.api import SimulationContext
        from tasks.beverage_selection._support.scene_setup import configure_stage
        from tasks.product_photography.native_policy import NativeCameraPolicy
        from tasks.product_photography.task_logic import CONFIG
        from isaac_task import PersonalizedTask

        context = omni.usd.get_context()
        task_scene = ROOT / 'scenes/product_photography_g1.usda'
        scene = REPO / 'home_backgrounds/product_photography_home_initial.usda' if args.scene == 'home' else task_scene
        if not context.open_stage(str(scene)):
            raise RuntimeError('Scene failed to open')
        for _ in range(10):
            app.update()
        stage = context.get_stage()
        dependencies = sorted({layer.realPath for layer in stage.GetUsedLayers() if layer.realPath})
        sources = source_hashes(dependencies)
        (out / 'sources.json').write_text(json.dumps(sources, indent=2) + '\n')
        stage.SetEditTarget(stage.GetSessionLayer())
        configure_stage(stage)
        # Keep the task's close overview camera in the furnished kitchen.
        original_stage = Usd.Stage.Open(str(task_scene))
        original = original_stage.GetPrimAtPath('/World/Cameras/Overview')
        camera = stage.GetPrimAtPath('/World/Cameras/Overview')
        for name in ['xformOp:transform', 'xformOpOrder', 'focalLength', 'horizontalAperture', 'verticalAperture']:
            source = original.GetAttribute(name)
            if source and source.HasAuthoredValueOpinion():
                camera.CreateAttribute(name, source.GetTypeName()).Set(source.Get())
        rep.orchestrator.set_capture_on_play(False)
        product = rep.create.render_product('/World/Cameras/Overview', (960, 720))
        rgb = rep.AnnotatorRegistry.get_annotator('rgb')
        rgb.attach(product)
        dt = CONFIG['physics_dt']
        sim = SimulationContext(physics_dt=dt, rendering_dt=dt, stage_units_in_meters=1.,
                                physics_prim_path='/World/PhysicsScene', backend='numpy', device='cpu')
        sim.initialize_physics()
        sim.play()
        for _ in range(5):
            sim.step(render=False)
        task = PersonalizedTask(args.persona)
        task.reset()
        contacts = task.ledger
        for _ in range(60):
            task.before_step(dt)
            sim.step(render=False)
            task.after_step(dt)
        task.start_recording()
        rows = task.trace
        policy = NativeCameraPolicy(task, args.control)

        def capture(step, view='overview'):
            before_time, before_steps = sim.current_time, sim.current_time_step_index
            dispatcher = og.get_node_by_path('/Render/PostProcess/SDGPipeline/PostProcessDispatcher')
            before_compute = dispatcher.get_compute_count() if dispatcher else 0
            settings = carb.settings.get_settings()
            playing = settings.get_as_bool('/app/player/playSimulations')
            try:
                settings.set_bool('/app/player/playSimulations', False)
                rep.orchestrator.step(rt_subframes=1, delta_time=0., pause_timeline=False, wait_for_render=True)
            finally:
                settings.set_bool('/app/player/playSimulations', playing)
            if sim.current_time_step_index != before_steps or abs(sim.current_time - before_time) > 1e-9:
                raise RuntimeError('Capture advanced physics')
            dispatcher = og.get_node_by_path('/Render/PostProcess/SDGPipeline/PostProcessDispatcher')
            if not dispatcher or dispatcher.get_compute_count() <= before_compute:
                raise RuntimeError('Render graph did not produce a fresh frame')
            frame = np.asarray(rgb.get_data())[..., :3].astype(np.uint8).copy()
            if frame.shape != (720, 960, 3) or frame.std() < 1:
                raise RuntimeError('Invalid RTX frame')
            frames.append({'step': step, 'time_s': step * dt, 'view': view,
                           'sha256': hashlib.sha256(frame.tobytes()).hexdigest()})
            if encoder:
                encoder.stdin.write(frame.tobytes())
            return frame

        if args.video:
            encoder = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo',
                '-pix_fmt', 'rgb24', '-s', '960x720', '-r', '10', '-i', '-', '-an', '-c:v', 'libx264',
                '-preset', 'fast', '-crf', '21', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                str(out / 'rollout.mp4')], stdin=subprocess.PIPE)
        Image.fromarray(capture(0)).save(out / 'initial.png')
        peak = -float('inf')
        done = False
        for step in range(1, args.max_steps + 1):
            action = policy.step(task.observations(), dt)
            task.apply_joint_targets(action['joint_targets_rad'])
            task.phase = action['phase']
            task.before_step(dt)
            sim.step(render=False)
            task.after_step(dt)
            if args.video and step % 12 == 0:
                frame = capture(step)
                height = rows[-1]['objects'][policy.selected]['position'][2]
                if height > peak:
                    peak = height
                    Image.fromarray(frame).save(out / 'peak.png')
            if action['done']:
                done = True
                break
        Image.fromarray(capture(step)).save(out / 'final.png')
        if encoder:
            encoder.stdin.close()
            code = encoder.wait()
            encoder = None
            if code:
                raise RuntimeError('Video encoder failed')
        rgb.detach(product)
        optical_product = rep.create.render_product('/World/Objects/camera/OpticalCamera', (960,720))
        rgb = rep.AnnotatorRegistry.get_annotator('rgb')
        rgb.attach(optical_product)
        Image.fromarray(capture(step, 'held_camera')).save(out / 'camera_view.png')
        result = task.score()
        result.update({'runtime_status': 'COMPLETED', 'simulator': 'Isaac Sim 5.1',
                       'physics_backend': 'native PhysX CPU; RTX GPU rendering',
                       'scene': str(scene.relative_to(REPO)), 'control': args.control,
                       'policy_done': done,
                       'task_execution_verified': result['success'],
                       'tracking_errors': policy.tracking_errors, 'contact_summary': contacts.summary,
                       'initial_objects': rows[0]['objects'], 'frames': frames,
                       'scope': 'Fixed-base, exact-state IK. Contact records include self/environment contacts; collision-free motion is not certified.'})
        if source_hashes(dependencies) != sources:
            raise RuntimeError('Source files changed during recording')
        with gzip.open(out / 'trace.json.gz', 'wt') as stream:
            json.dump(rows, stream)
        (out / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
        print('CAMERA_REPORT', json.dumps({k: result[k] for k in ['success', 'task_execution_verified', 'execution_evidence']}), flush=True)
    except Exception:
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        # Preserve the primary exception while releasing every runtime resource.
        cleanup_errors = []
        def cleanup(label, action):
            try:
                action()
            except Exception:
                cleanup_errors.append(label + ': ' + traceback.format_exc())
        def save_trace():
            with gzip.open(out / 'trace.json.gz', 'wt') as stream:
                json.dump(rows, stream)
        if not (out / 'report.json').exists():
            cleanup('trace', save_trace)
        if encoder:
            cleanup('encoder stdin', encoder.stdin.close)
            cleanup('encoder wait', encoder.wait)
        if sim:
            cleanup('simulation stop', sim.stop)
        cleanup('application close', app.close)
        if cleanup_errors:
            (out / 'cleanup_errors.txt').write_text('\n'.join(cleanup_errors))



if __name__ == '__main__':
    main()
