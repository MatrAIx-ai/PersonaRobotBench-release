"""Gait3D identity index and hash-checked released SMPL observations.

The source contains ROMP predictions, not measured participant attributes.
Camera/translation parameters and source frame numbers remain observations;
the adapter does not invent capture timing or world-coordinate calibration.
"""
import hashlib
import io
import json
from pathlib import Path
import pickle
import re
import zipfile

from .base import ManifestDataset


class _NumpyOnlyUnpickler(pickle.Unpickler):
    """The official NPZ wraps arrays in a dictionary; forbid arbitrary globals."""

    def find_class(self, module, name):
        from importlib import import_module
        import numpy as np
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name in ("_reconstruct", "scalar"):
            core = "numpy._core.multiarray" if int(np.__version__.split(".")[0]) >= 2 else "numpy.core.multiarray"
            return getattr(import_module(core), name)
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        raise pickle.UnpicklingError(f"Unsupported source pickle global: {module}.{name}")


def _read_source_results(path):
    import numpy as np
    with zipfile.ZipFile(path) as archive:
        if "results.npy" not in archive.namelist():
            raise ValueError("Gait3D source NPZ has no results.npy")
        info = archive.getinfo("results.npy")
        if info.file_size > 8 * 1024**2:
            raise ValueError("Unexpectedly large per-frame Gait3D result")
        stream = io.BytesIO(archive.read(info))
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError(f"Unsupported source NPY version: {version}")
    if shape not in ((), (1,)) or not dtype.hasobject:
        raise ValueError("Expected a single-person official object wrapper")
    wrapper = _NumpyOnlyUnpickler(stream).load()
    if not isinstance(wrapper, np.ndarray) or wrapper.shape != shape:
        raise ValueError("Invalid official result wrapper")
    results = wrapper if shape == (1,) else wrapper.item()
    # Official preprocessing selects [0]. Only a single released person is
    # accepted here; multiple detections need an explicit association protocol.
    if isinstance(results, dict) and set(results) == {0}:
        person = results[0]
    elif isinstance(results, (list, tuple, np.ndarray)) and len(results) == 1:
        person = results[0]
    else:
        raise ValueError("Require exactly one source person indexed by 0")
    if not isinstance(person, dict):
        raise ValueError("Invalid source-person dictionary")
    return person

class Gait3DDataset(ManifestDataset):
    name = "gait3d"
    display_names = ("Gait3D",)
    route = "C"

    @staticmethod
    def read_parsing_sequence(index_path):
        """Read hash-verified 64px body-part masks without inventing frame IDs.

        The preprocessed release has only ordinal frames. Matching sequence IDs
        (or equal frame counts) do not establish alignment to the SMPL stream.
        """
        import numpy as np
        index_path = Path(index_path).resolve()
        index = json.loads(index_path.read_text())
        sid, uid = index.get("sample_id"), index.get("user_id")
        match = re.fullmatch(r"(\d{4})-(camid\d+_videoid\d+)-(seq\d+)", sid or "")
        if not match or uid != match[1]:
            raise ValueError("Original parsing sample ID and user ID must agree")
        relative = Path(index["file"])
        path = (index_path.parent / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(index_path.parent) or not path.is_file():
            raise ValueError("Parsing file must remain inside the selected sequence directory")
        if path.stat().st_size > 64 * 1024**2:
            raise ValueError("Unexpectedly large selected parsing file")
        data = path.read_bytes()
        if not index.get("sha256") or hashlib.sha256(data).hexdigest() != index["sha256"]:
            raise ValueError("Parsing source SHA256 mismatch")
        masks = _NumpyOnlyUnpickler(io.BytesIO(data)).load()
        if (not isinstance(masks, np.ndarray) or masks.ndim != 3 or masks.shape[0] == 0
                or masks.shape[1:] != (64, 64) or masks.dtype != np.uint8 or masks.max() > 11):
            raise ValueError("Expected released uint8 [T,64,64] body-part labels in 0..11")
        return {"sample_id": sid, "user_id": uid, "masks": masks,
                "source_sha256": index["sha256"], "capture_fps": None,
                "original_frame_indices": None, "frame_alignment_to_3d": "UNKNOWN_NOT_ASSUMED",
                "ordinal_alignment_to_3d_permitted": False}

    @staticmethod
    def read_smpl_sequence(index_path):
        """Read only the selected, CRC/SHA-bound original NPZ frames.

        Returns unchanged numeric source values in source frame order. The
        capture FPS and world coordinate frame are deliberately unspecified.
        Original full NPZs remain on disk, including vertices/2D observations.
        """
        import numpy as np
        index_path = Path(index_path).resolve()
        index = json.loads(index_path.read_text())
        sample_id, user_id = index.get("sample_id"), index.get("user_id")
        match = re.fullmatch(r"(\d{4})-(camid\d+_videoid\d+)-(seq\d+)", sample_id or "")
        if not match or user_id != match[1]:
            raise ValueError("Original sample ID and anonymous user ID must agree")
        frames = index.get("frames")
        if not isinstance(frames, list) or not frames:
            raise ValueError("Empty selected sequence")
        values = {key: [] for key in ("joints", "poses", "betas", "camera", "translations", "center_conf")}
        source_fields = {"joints": "j3d_smpl24", "betas": "betas", "camera": "cam",
                         "translations": "trans", "center_conf": "center_conf"}
        shapes = {"joints": (24, 3), "poses": (72,), "betas": (10,), "camera": (3,),
                  "translations": (3,), "center_conf": (1,)}
        indices, hashes = [], []
        for entry in frames:
            relative = Path(entry["file"])
            path = (index_path.parent / relative).resolve()
            if relative.is_absolute() or not path.is_relative_to(index_path.parent) or not path.is_file():
                raise ValueError("Source frame must remain inside the selected sequence directory")
            expected = entry.get("sha256")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if not expected or expected != digest:
                raise ValueError("Selected source frame SHA256 mismatch")
            frame = entry.get("frame_index")
            named_frame = re.search(r"_f(\d+)\.npz$", path.name)
            if type(frame) is not int or frame < 0 or not named_frame or int(named_frame[1]) != frame:
                raise ValueError("Original frame number must match the source filename")
            if indices and frame <= indices[-1]:
                raise ValueError("Source frame numbers must be unique and increasing")
            person = _read_source_results(path)
            pose_fields = [key for key in ("poses", "pose") if key in person]
            if len(pose_fields) != 1:
                raise ValueError("Expected exactly one documented pose field")
            fields = {**source_fields, "poses": pose_fields[0]}
            for key, field in fields.items():
                if field not in person:
                    raise ValueError(f"Required released source field missing: {field}")
                array = np.asarray(person[field])
                # Some released scalar confidence arrays serialize as a scalar.
                if key == "center_conf" and array.shape == ():
                    array = array.reshape(1)
                if array.shape != shapes[key] or array.dtype.kind not in "fi" or not np.isfinite(array).all():
                    raise ValueError(f"Invalid released numeric field: {field}; shape {array.shape}")
                values[key].append(array.copy())
            indices.append(frame)
            hashes.append(digest)
        result = {key: np.stack(arrays) for key, arrays in values.items()}
        result.update(sample_id=sample_id, user_id=user_id, frame_indices=np.asarray(indices, dtype=np.int64),
                      source_frame_sha256=hashes, sequence_index_sha256=hashlib.sha256(index_path.read_bytes()).hexdigest(),
                      source_kind="released_romp_predictions", capture_fps=None,
                      coordinate_scope="source model/camera frame; not calibrated world coordinates")
        return result
