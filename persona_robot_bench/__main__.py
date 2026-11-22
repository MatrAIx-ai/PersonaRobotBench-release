"""Command line: `python -m persona_robot_bench <command> --help`.

  tasks          list tasks, personas and conditioning modes
  rollout        run skill-track episodes on the kinematic backend (no GPU)
  references     write kinematic persona reference trajectories
  report         aggregate result.json files into benchmark tables
  export-lerobot convert recorded episodes to a LeRobot v2.1 dataset
  reachability   check which pick/place targets the G1 can reach
  obstacles      re-extract static scene colliders, fixtures and cameras (needs pxr)
  draft-spec     draft a task's config/benchmark.json from its native checks
  dataset        package successful rollouts as per-task LeRobot datasets + manifest
  sweep          scripted-expert yield over tasks x users x seeds (kinematic, parallel)

Isaac Sim rollouts: `bash scripts/isaac_python.sh -m persona_robot_bench.sim.rollout --help`.
"""
import argparse
import json
import sys
from pathlib import Path


def _seeds(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def _save(episode, out, policy):
    folder = Path(out) / episode.meta["task"] / f"{episode.meta['episode_id']}-{policy}"
    episode.save(folder / "episode.h5" if _has_h5py() else folder / "episode.npz")
    (folder / "result.json").write_text(json.dumps(episode.outcome, indent=1, default=float) + "\n")
    return folder


def _has_h5py():
    try:
        import h5py  # noqa: F401
        return True
    except ImportError:
        return False


def cmd_tasks(args):
    from . import all_tasks, load_task
    from .conditioning import available_modes
    for entry in all_tasks():
        task = load_task(entry.key)
        print(f"{entry.number:2d}  {entry.key:9s} {task.instruction:36s} personas={task.persona_ids()} "
              f"modes={available_modes(task)}")


def cmd_rollout(args):
    from . import load_task
    from .backends.kinematic import KinematicBackend
    from .env import PersonaEnv
    from .experts import make_policy, run_episode
    from .protocol import split_seeds
    task = load_task(args.task)
    seeds = split_seeds(args.split, _seeds(args.seeds) if args.seeds else None, args.trials)
    env = PersonaEnv(task, KinematicBackend(task), track="skill")
    for persona in args.personas or task.persona_ids():
        for seed in seeds:
            episode = run_episode(env, make_policy(args.policy, task, persona), persona, seed,
                                  args.conditioning, args.split, args.policy)
            folder = _save(episode, args.out, args.policy)
            o = episode.outcome["outcome"]
            print(f"{folder}: personalized_success={o['personalized_success']} failed={o['failed_checks']}")


def cmd_references(args):
    from . import all_tasks, load_task
    from .reference_motion import reference_episode
    from .scoring import score_episode
    for entry in all_tasks() if not args.task else [load_task(args.task).entry]:
        task = load_task(entry.key)
        for persona in task.persona_ids():
            for seed in _seeds(args.seeds):
                episode = reference_episode(task, persona, seed)
                episode.outcome = score_episode(task, episode)
                print(_save(episode, args.out, "kinematic_reference"))


def cmd_report(args):
    from .report import load_results, summarize, to_markdown
    summary = summarize(load_results(args.paths))
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print(to_markdown(summary))


def cmd_export(args):
    from .export_lerobot import export
    files = [p for path in args.paths for p in (sorted(Path(path).rglob("episode.*")) if Path(path).is_dir() else [Path(path)])]
    info = export(files, args.out)
    print(f"Wrote {info['total_episodes']} episodes / {info['total_frames']} frames to {args.out}")


def cmd_reachability(args):
    from . import all_tasks
    from .reachability import check
    from .registry import resolve
    keys = [resolve(args.task).key] if args.task else [t.key for t in all_tasks()]
    report = check(keys)
    for key in keys:
        rows = report[key]
        unreachable = [k for k, v in rows.items() if v["grasp"] is None]
        print(f"{key:10s} {len(rows) - len(unreachable)}/{len(rows)} reachable"
              + (f"; unreachable: {unreachable}" if unreachable else ""))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n")


def cmd_obstacles(args):
    from . import all_tasks
    from .calibration import write_cameras
    from .control.stations import write_obstacles
    from .fixtures import write_fixtures
    from .registry import REPO_ROOT, resolve
    from .task_api import scene_path
    keys = [resolve(t).key for t in args.tasks] or [t.key for t in all_tasks()]
    counts = write_obstacles(keys)
    configs = {k: json.loads((resolve(k).root / "config" / "task.json").read_text()) for k in keys}
    found = write_fixtures({k: (scene_path(resolve(k), c), c) for k, c in configs.items()})
    cameras = write_cameras(keys)
    for key in keys:
        scene = str(scene_path(resolve(key), configs[key]).relative_to(REPO_ROOT))
        print(f"{key:10s} {counts[key]:4d} static boxes; fixtures: {', '.join(found.get(key, [])) or '-'}; "
              f"cameras: {', '.join(cameras.get(scene, [])) or '-'}")


def cmd_draft_spec(args):
    from .spec_draft import draft_spec, write_spec
    if args.write:
        print(write_spec(args.task, overwrite=args.overwrite))
    else:
        print(json.dumps(draft_spec(args.task), indent=2))


def cmd_dataset(args):
    from .dataset import build
    manifest = build(args.paths, args.out, require_physics=args.require_physics, split=args.split,
                     paired=args.paired, overwrite=args.overwrite)
    for key, pairs in manifest["pairing"].items():
        t = manifest["tasks"].get(key, {"episodes": 0, "frames": 0, "videos": []})
        print(f"{key:10s} {t['episodes']:4d} episodes {t['frames']:7d} frames  cameras={t['videos']}  "
              f"paired seeds={pairs['paired_seeds']} partial={pairs['partial_seeds']}  "
              f"flagged={manifest['flagged'].get(key, {}).get('reasons', {})}")
    print(f"excluded: {manifest['excluded']}; files: {len(manifest['files'])}")


def cmd_sweep(args):
    from . import all_tasks
    from .registry import resolve
    from .sweep import sweep, table
    tasks = [resolve(t).key for t in args.tasks] or [t.key for t in all_tasks()]
    rows = sweep(tasks, _seeds(args.seeds), args.policy, args.workers, args.out, args.resume)
    print(table(rows))


def main(argv=None):
    from .protocol import EVALUATION_ONLY, SPLITS
    parser = argparse.ArgumentParser(prog="python -m persona_robot_bench", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("tasks").set_defaults(func=cmd_tasks)
    p = sub.add_parser("rollout")
    p.add_argument("--task", required=True)
    p.add_argument("--personas", nargs="*")
    p.add_argument("--seeds", help="e.g. 0-4,7 (default: the split's seeds, or 0)")
    p.add_argument("--policy", default="expert")
    p.add_argument("--conditioning", default="structured")
    p.add_argument("--split", choices=list(SPLITS), help="protocol split label; seeds must belong to it")
    p.add_argument("--trials", type=int, help="only the first N seeds")
    p.add_argument("--out", default="runs/kinematic")
    p.set_defaults(func=cmd_rollout)
    p = sub.add_parser("references")
    p.add_argument("--task")
    p.add_argument("--seeds", default="0")
    p.add_argument("--out", default="runs/reference")
    p.set_defaults(func=cmd_references)
    p = sub.add_parser("report")
    p.add_argument("paths", nargs="+")
    p.add_argument("--json")
    p.set_defaults(func=cmd_report)
    p = sub.add_parser("export-lerobot")
    p.add_argument("paths", nargs="+")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_export)
    p = sub.add_parser("reachability")
    p.add_argument("--task")
    p.add_argument("--out")
    p.set_defaults(func=cmd_reachability)
    p = sub.add_parser("obstacles")
    p.add_argument("tasks", nargs="*")
    p.set_defaults(func=cmd_obstacles)
    p = sub.add_parser("draft-spec")
    p.add_argument("--task", required=True)
    p.add_argument("--write", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_draft_spec)
    p = sub.add_parser("dataset")
    p.add_argument("paths", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--require-physics", action="store_true")
    p.add_argument("--split", choices=[s for s in SPLITS if s not in EVALUATION_ONLY],
                   help="keep only episodes whose seed belongs to this split (v1: train)")
    p.add_argument("--paired", action="store_true", help="keep only seeds with a usable episode for every user")
    p.add_argument("--overwrite", action="store_true", help="replace a previous build in --out")
    p.set_defaults(func=cmd_dataset)
    p = sub.add_parser("sweep")
    p.add_argument("--tasks", nargs="*", default=[])
    p.add_argument("--seeds", default="0")
    p.add_argument("--policy", default="expert")
    p.add_argument("--workers", type=int)
    p.add_argument("--out")
    p.add_argument("--resume", action="store_true")
    p.set_defaults(func=cmd_sweep)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
