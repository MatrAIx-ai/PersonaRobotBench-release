"""Isaac 6 inspect/reference/simulate runner with offline argument parsing."""
import argparse
import importlib
import json
from pathlib import Path


def parser_for(folder, argv=None):
    root = Path(__file__).resolve().parents[2] / folder
    personas = json.loads((root / 'config/personas.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--persona', choices=list(personas), default='A')
    parser.add_argument('--mode', choices=['inspect', 'reference', 'simulate'], default='inspect')
    parser.add_argument('--policy', help='module:factory returning step(observation, dt)')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--report')
    parser.add_argument('--capture')
    args = parser.parse_args(argv)
    if args.steps is not None and args.steps < 1:
        parser.error('--steps must be positive')
    if args.headless and args.steps is None:
        parser.error('--headless requires --steps')
    if args.policy and (args.mode != 'simulate' or ':' not in args.policy):
        parser.error('--policy requires --mode simulate and module:factory')
    if args.report and args.mode != 'simulate':
        parser.error('--report requires --mode simulate; reference layouts are not execution evidence')
    return args


def main(folder):
    args = parser_for(folder)
    logic = importlib.import_module(folder + '.task_logic')
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': args.headless, 'width': 1280, 'height': 800})
    task = None
    try:
        import omni.usd
        import omni.timeline
        from pxr import Usd, UsdPhysics
        context = omni.usd.get_context()
        filename = f'goal_{args.persona}.usda' if args.mode == 'reference' else folder + '_g1.usda'
        if not context.open_stage(str(logic.ROOT / 'scenes' / filename)):
            raise RuntimeError('Unable to open scene')
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        for _ in range(20):
            app.update()
        joints = [p for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.IsA(UsdPhysics.RevoluteJoint)]
        if len(joints) != 43:
            raise RuntimeError(f'Expected G1 with 43 joints; found {len(joints)}. Check tasks/shared_desk/assets/vendor.')
        if not args.headless:
            from omni.kit.viewport.utility import get_active_viewport
            viewport = get_active_viewport()
            if viewport:
                viewport.camera_path = '/World/Cameras/Overview'
        print(logic.CONFIG['instruction'], 'Persona:', args.persona, flush=True)
        if args.mode == 'simulate':
            import carb
            # app.update renders/dispatches callbacks without advancing physics a second time.
            carb.settings.get_settings().set_bool('/app/player/playSimulations', False)
            from isaacsim.core.simulation_manager import SimulationManager
            from isaacsim.core.rendering_manager import RenderingManager
            adapter = importlib.import_module(folder + '.isaac_task')
            task = adapter.PersonalizedTask(args.persona)
            dt = logic.CONFIG.get('physics_dt', 1/120)
            SimulationManager.setup_simulation(dt=dt, device='cpu')
            omni.timeline.get_timeline_interface().play()
            for _ in range(5):
                SimulationManager.step()
                app.update()
            task.reset()
            initial = task.observations()
            policy = None
            if args.policy:
                module, factory = args.policy.split(':', 1)
                policy = getattr(importlib.import_module(module), factory)(task)
            steps, done = 0, False
            while app.is_running() and (args.steps is None or steps < args.steps):
                if policy and not done:
                    action = policy.step(task.observations(), dt) or {}
                    if set(action) - {'joint_targets_rad', 'done'}:
                        raise ValueError('Policy actions may contain only joint_targets_rad and done')
                    task.apply_joint_targets(action.get('joint_targets_rad', {}))
                    done = bool(action.get('done', False))
                task.begin_step(dt)
                SimulationManager.step()
                RenderingManager.render()
                app.update()
                task.record_step(dt)
                steps += 1
            result = task.score()
            result.update(mode='simulate', policy=args.policy, physics_steps=steps, policy_done=done,
                          initial_robot=initial['robot'], final_robot=task.observations()['robot'],
                          runtime_check='Measured physics history; smoke motion does not solve the task')
            if args.report:
                path = Path(args.report)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
            print(json.dumps({k: v for k, v in result.items() if k not in ('trajectory', 'final_object_state', 'initial_robot', 'final_robot')}, indent=2))
            omni.timeline.get_timeline_interface().pause()
        else:
            print('REFERENCE: authored layout, not robot execution.' if args.mode == 'reference' else 'INSPECT: paused common reset.', flush=True)
            count = 0
            while app.is_running() and (args.steps is None or count < args.steps):
                app.update()
                count += 1
        if args.capture:
            import omni.replicator.core as rep
            writer = rep.WriterRegistry.get('BasicWriter')
            writer.initialize(output_dir=str(Path(args.capture).resolve()), rgb=True)
            product = rep.create.render_product('/World/Cameras/Overview', (1280, 800))
            writer.attach(product)
            rep.orchestrator.step(rt_subframes=4, pause_timeline=True)
            rep.orchestrator.wait_until_complete()
            writer.detach()
            product.destroy()
    finally:
        if task is not None:
            task.close()
        app.close()
