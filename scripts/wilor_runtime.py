"""Pinned, offline WiLoR loader for the isolated EPIC pilot runtime.

The upstream detector serializes an Ultralytics model, not a plain state dict.
PyTorch >=2.6 requires an explicit legacy load for that one hash-verified file.
No process-wide environment override or installed package patch is used.
Construction is intentionally single-threaded; the temporary torch.load wrapper
is restored before returning. This is setup compatibility, not quality evidence.
"""
from contextlib import contextmanager
import hashlib
from pathlib import Path

MODEL_REVISION = "b00adea9a6843bbb4c9042109c5eb29ab2a59dea"
WEIGHT_HASHES = {
    "wilor_final.ckpt": "3e97aafc7dd08d883a4cc5a027df61fdb6fda6136dbd1319405413862ada6bb2",
    "detector.pt": "5ef3df44e42d2db52d4ffe91f83a22ce9925e2acc9abebf453f2c5d22e380033",
    "mano_mean_params.npz": "efc0ec58e4a5cef78f3abfb4e8f91623b8950be9eff8b8e0dbb0d036ebc63988",
    "MANO_RIGHT.pkl": "45d60aa3b27ef9107a7afd4e00808f307fd91111e1cfa35afd5c4a62de264767",
    "MANO_LEFT.pkl": "c4022f7083f2ca7c78b2b3d595abbab52debd32b09d372b16923a801f0ea6a30",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_assets(weights_dir):
    root = Path(weights_dir).resolve() / "pretrained_models"
    records = {}
    for name, expected in WEIGHT_HASHES.items():
        path = root / name
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f"WiLoR asset checksum mismatch: {name}")
        if name.startswith("MANO_") and not path.is_symlink():
            raise ValueError(f"Expected existing licensed MANO symlink: {path}")
        records[name] = {"path": str(path), "resolved_path": str(path.resolve()),
                         "sha256": actual, "bytes": path.stat().st_size,
                         "symlink": path.is_symlink()}
    return records


@contextmanager
def _pinned_checkpoint_loading(weights_dir):
    import torch
    root = Path(weights_dir).resolve() / "pretrained_models"
    original = torch.load

    def load(file, *args, **kwargs):
        path = Path(file).resolve() if isinstance(file, (str, Path)) else None
        if path == root / "detector.pt":
            # verify_assets ran immediately before this private context.
            kwargs["weights_only"] = False
            kwargs["map_location"] = "cpu"
        elif path == root / "wilor_final.ckpt":
            kwargs["weights_only"] = True
            kwargs["map_location"] = "cpu"
        return original(file, *args, **kwargs)

    torch.load = load
    try:
        yield
    finally:
        torch.load = original


def load_pipeline(weights_dir, *, device="cpu", dtype=None, verbose=False):
    """Load only the pinned local assets; refuses missing or changed weights."""
    import torch
    from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
        WiLorHandPose3dEstimationPipeline,
    )
    verify_assets(weights_dir)
    with _pinned_checkpoint_loading(weights_dir):
        pipeline = WiLorHandPose3dEstimationPipeline(
            device=torch.device(device), dtype=dtype or torch.float32,
            wilor_pretrained_dir=str(Path(weights_dir).resolve()), verbose=verbose,
        )
    return pipeline
