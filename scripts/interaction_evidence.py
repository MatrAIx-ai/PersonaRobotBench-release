"""Read exact recorded JSON bytes from runtime outputs or a packaged reference."""
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def evidence_directory(tag, output_root='outputs/open_jar_friction'):
    runtime = ROOT / output_root / tag
    if (runtime / 'verification.json').exists():
        return runtime
    packaged = ROOT / 'motion_player/interaction/119_friction_compact_avoid/evidence' / tag
    if (packaged / 'verification.json').exists():
        return packaged
    raise FileNotFoundError(f'No recorded evidence for {tag!r} in {runtime} or {packaged}')


def record_bytes(folder, name):
    path = Path(folder) / name
    if path.exists():
        return path.read_bytes()
    return gzip.decompress(path.with_suffix(path.suffix + '.gz').read_bytes())


def read_record(folder, name):
    return json.loads(record_bytes(folder, name))
