from pathlib import Path
from persona_robot_bench.bridges.video_to_data.adapter import V2DAdapter
from persona_robot_bench.bridges.isaac.evaluator import inspect_replay
from persona_robot_bench.bridges.conditioning import export_conditioning_sidecar


class IsaacAdapter:
    """Replay V2D trajectories through the standalone Isaac Sim 6 adapter."""

    def __init__(self, v2d: V2DAdapter):
        self.v2d = v2d

    @staticmethod
    def bind_conditioning(bundle, manifest: Path, replay_output: Path, output: Path, *, root=".") -> Path:
        """Attach a separate audited input bundle without rewriting motion/replay evidence."""
        return export_conditioning_sidecar(
            bundle, output, manifest=manifest, root=root,
            artifacts={"replay_video": Path(replay_output) / "replay.mp4"},
            evidence=Path(replay_output) / "replay_evidence.json")

    def replay_command(self, motion: Path, output: Path, steps: int | None = None,
                       object_urdf: Path | None = None) -> list[str]:
        if steps is not None and steps < 2:
            raise ValueError("Motion verification requires at least two frames")
        script = Path(__file__).resolve().parents[3] / "scripts/replay_v2d_isaac6.py"
        command = [self.v2d.python, str(script), "--v2d", str(self.v2d.checkout),
                   "--motion-file", str(motion.resolve()), "--output", str(output.resolve())]
        if steps is not None:
            command.extend(["--end-frame", str(steps)])
        if object_urdf is not None:
            command.extend(["--object-urdf", str(object_urdf.resolve())])
        return command

    def replay(self, motion: Path, output: Path, steps: int | None = None,
               object_urdf: Path | None = None) -> dict:
        if not motion.exists():
            raise FileNotFoundError("Retargeted motion does not exist")
        if output.exists() and any(output.iterdir()):
            raise FileExistsError("Use an empty replay directory to exclude stale evidence")
        # The replay writer requires an empty output directory, including logs.
        log = output.resolve().parent / (output.name + ".log")
        result = self.v2d.run(self.replay_command(motion, output, steps, object_urdf), log)
        evidence = inspect_replay(output)
        result.update(embodiment="dual Sharpa Wave floating hands", **evidence,
                      status="PASS" if result["returncode"] == 0 and evidence["replay_verified"] else "FAIL")
        return result
