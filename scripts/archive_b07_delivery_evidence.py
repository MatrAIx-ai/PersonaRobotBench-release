"""Copy selected measured episodes/videos from volatile storage and verify bytes.

The output is private delivery evidence, never a public-code upload. Sources
are retained. Files, clocks, scores and frozen criteria are not rewritten.
"""
import argparse
import json
from pathlib import Path
import shutil

from audit_b07_astra_evidence import read, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replays', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    rows = read(a.replays)
    if len(rows) != 50 or len({r['id'] for r in rows}) != 50 or not all(r['technical_replay_binding_verified'] for r in rows):
        raise ValueError('Expected 50 verified per-ID replay bindings')
    copies = []
    for row in rows:
        root = Path(row['episode']).parent
        prefix = Path(f"clip_{row['id']}")
        for source in sorted(root.rglob('*')):
            if source.is_symlink():
                raise ValueError('Do not follow a source symlink: '+str(source))
            if source.is_file():
                copies.append((source, prefix/'episode'/source.relative_to(root)))
        copies.extend([(Path(row['video']), prefix/'replay/measured_replay.mp4'),
                       (Path(row['render_receipt']), prefix/'replay/render.json')])
    size = sum(source.stat().st_size for source, _ in copies)
    # Fail before allocating if another job has consumed the remaining space.
    if shutil.disk_usage(a.output.parent).free-size < 8*1024**3:
        raise ValueError('Insufficient room to archive evidence and retain an 8 GiB reserve')
    a.output.mkdir(exist_ok=False)
    manifest = []
    for source, relative in copies:
        target = a.output/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = sha(source)
        shutil.copy2(source, target)
        if sha(target) != expected:
            raise ValueError('Copied file hash differs: '+str(relative))
        manifest.append(dict(source=str(source), path=str(relative), sha256=expected, bytes=target.stat().st_size))
    (a.output/'private_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    summary = dict(schema='b07_private_delivery_archive.v1', ids=50, files=len(manifest), bytes=size,
        all_copied_files_sha256_verified=True, source_files_deleted=False,
        input_sha256=sha(a.replays), manifest_sha256=sha(a.output/'private_manifest.json'),
        auditor_sha256=sha(Path(__file__)), public_upload=False, new_model_calls=0, new_physics_steps=0,
        limitation='Archive preserves execution and replay evidence; does not resolve engineering attribution or establish delivery completion.')
    (a.output/'archive_receipt.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
