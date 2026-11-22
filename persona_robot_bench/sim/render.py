"""Re-render recorded episodes with any cameras (replay rendering), without simulating them again.

    bash scripts/isaac_python.sh -m persona_robot_bench.sim.render runs/glass/glass/glass-A-* \\
        --cameras head,overview,topdown --camera-res 424x240 --out runs/glass_rendered [--every 2]

Every row of an episode stores the full scene state (`replay.scene_state`: pelvis pose, every joint,
every object pose, fixture values, fold angles and the lift-table height). The renderer opens the task's
robot scene, puts it in each row's state and renders the cameras, so an episode recorded without
cameras, or with other ones, gets any camera set and resolution afterwards. Writes
`<out>/<task>/<episode>/<camera>.mp4` and `render.json` (cameras, resolution, frame rate, rows).
Cameras: `head` (the G1's D435 mount), the scene cameras `overview` and `topdown`, or USD camera paths.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


def render_app_config(headless, renderer=None, anti_aliasing=None, gpu=None):
    config={"headless":headless,"width":1280,"height":800}
    if renderer is not None: config['renderer']=renderer
    if anti_aliasing is not None: config['anti_aliasing']=anti_aliasing
    if gpu is not None:
        from .rollout import simulation_gpu_config
        config.update(simulation_gpu_config(gpu))
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("episodes", nargs="+", help="episode folders (each holding episode.npz or .h5)")
    parser.add_argument("--cameras", default="head,overview")
    parser.add_argument("--camera-res", default="424x240", help="WxH; the D435 colour camera is 16:9")
    parser.add_argument("--every", type=int, default=1, help="render every Nth row")
    parser.add_argument("--out", required=True)
    parser.add_argument("--home", action="store_true", help="the episodes were recorded in the home view")
    parser.add_argument("--resume", action="store_true", help="skip episodes already rendered")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--gpu", type=int, help="select one GPU, using its Omniverse device index")
    parser.add_argument("--skip-driver-check", action="store_true")
    parser.add_argument('--renderer',choices=['RealTimePathTracing','RaytracedLighting','PathTracing','MinimalRendering'])
    parser.add_argument('--anti-aliasing',type=int,choices=range(5),help='0 off, 1 TAA, 2 FXAA, 3 DLSS, 4 RTXAA')
    args = parser.parse_args(argv)
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu must be nonnegative")

    from persona_robot_bench.episode import read_header
    by_task = defaultdict(list)
    for folder in map(Path, args.episodes):
        path = next(folder.glob("episode.*"))
        by_task[read_header(path)["meta"]["task"]].append(folder)

    sys.argv = sys.argv[:1] + (["--/rtx/verifyDriverVersion/enabled=false"] if args.skip_driver_check else [])
    from isaacsim import SimulationApp
    app = SimulationApp(render_app_config(args.headless,args.renderer,args.anti_aliasing,args.gpu))
    try:
        import carb

        from persona_robot_bench import load_task
        from persona_robot_bench.episode import Episode
        from persona_robot_bench.replay import scene_state
        from persona_robot_bench.sim.rollout import open_task
        from persona_robot_bench.video import VideoWriter

        settings = carb.settings.get_settings()

        def render():
            settings.set_bool("/app/player/playSimulations", False)
            app.update()
            settings.set_bool("/app/player/playSimulations", True)

        cameras = args.cameras.split(",")
        for key, folders in by_task.items():
            task = load_task(key)
            _, backend, rig = open_task(app, task, render, home=args.home, cameras=cameras,
                                        camera_res=args.camera_res)
            for folder in folders:
                target = Path(args.out) / key / folder.name
                if args.resume and (target / "render.json").exists():
                    continue
                target.mkdir(parents=True, exist_ok=True)
                episode = Episode.load(next(folder.glob("episode.*")))
                rows = list(range(0, len(episode.time), max(1, args.every)))
                fps = float(episode.meta.get("record_hz", 30)) / max(1, args.every)
                writers = {name: VideoWriter(target / f"{name}.mp4", fps) for name in rig.names}
                for k in rows:
                    backend.pose(scene_state(episode, k, task))
                    for name, rgb in rig.capture().items():
                        writers[name].write(rgb)
                codecs = {}
                for name, writer in writers.items():
                    writer.close()
                    codecs[name] = writer.codec
                (target / "render.json").write_text(json.dumps({
                    "source": str(folder), "gpu":args.gpu,"renderer":args.renderer,"anti_aliasing":args.anti_aliasing,"cameras": rig.names, "resolution": list(rig.resolution), "fps": fps,
                    "rows": [rows[0], rows[-1], max(1, args.every)], "frames": len(rows), "codecs": codecs}, indent=1) + "\n")
                print(json.dumps({"rendered": str(target), "frames": len(rows), "cameras": rig.names}), flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
