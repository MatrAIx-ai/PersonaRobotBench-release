"""Small NumPy-only transport shared by the isolated model and simulator envs."""

import base64
import io
import json
import urllib.request
import numpy as np


def pack_arrays(arrays):
    for key, value in arrays.items():
        if not isinstance(value, np.ndarray) or value.dtype.kind not in "fiu":
            raise ValueError(f"Numeric ndarray required: {key}")
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite array: {key}")
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def unpack_arrays(payload):
    with np.load(
        io.BytesIO(base64.b64decode(payload, validate=True)), allow_pickle=False
    ) as data:
        arrays = {key: data[key].copy() for key in data.files}
    for key, value in arrays.items():
        if value.dtype.kind not in "fiu" or not np.isfinite(value).all():
            raise ValueError(f"Invalid numeric array: {key}")
    return arrays


def request(url, payload=None, timeout=300):
    data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        result = json.load(response)
    if result.get("status") != "ok":
        raise RuntimeError(result.get("error", str(result)))
    return result


def atomic_json(path, value):
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def file_sha256(path):
    import hashlib
    from pathlib import Path

    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()
