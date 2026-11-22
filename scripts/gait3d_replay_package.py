"""Register a batch's Gait3D replay package with verified identity and hashes.

Generalizes the B10 packager on chang/v2d_b10 to any ID range; each check is unchanged.
Licensed source data and replays stay outside Git, because the Gait3D license forbids
redistribution. This writes only paths relative to configurable roots, hashes and per-ID
verification outcomes:

  --data-root    holds data/raw/gait3d/{selected,parsing_selected}/<sample_id>/ (PRB_GAIT3D_ROOT)
  --replay-root  holds the copied Isaac replay folders, one per sample_id    (PRB_GAIT3D_REPLAY_ROOT)

Every ID is checked separately; a missing or mismatched file is BLOCKED with
the exact reason, never inferred from another ID.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REVIEW = ROOT/'reports/gait3d_expansion100_visual_review.json'
ORIGINAL_PREFIX = '/home/haichao/code/persona_pilot_staging/data/isaac/'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def video_frames(path):
    ffprobe = os.environ.get('PRB_FFPROBE') or str(Path(os.environ.get('PRB_FFMPEG', 'ffmpeg')).with_name('ffprobe'))
    out = subprocess.run([ffprobe, '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries',
                          'stream=nb_read_frames', '-of', 'csv=p=0', str(path)], capture_output=True, text=True, timeout=300)
    return int(out.stdout.strip()) if out.returncode == 0 and out.stdout.strip().isdigit() else None


def locate_replay(original, replay_root, sample_id):
    """Original absolute folder -> copied folder; accepts either preserved layout."""
    relative = original[len(ORIGINAL_PREFIX):] if original.startswith(ORIGINAL_PREFIX) else Path(original).name
    for candidate in (replay_root/relative, replay_root/sample_id/Path(original).name, replay_root/sample_id):
        if candidate.is_dir():
            return candidate, relative
    return None, relative


def verify(number, sample, record, review, data_root, replay_root):
    from persona_robot_bench.datasets.gait3d import Gait3DDataset
    sid = sample['sample_id']
    row = {'video_id': number, 'sample_id': sid, 'user_id': sample['user_id'], 'checks': {}, 'issues': []}
    issue = row['issues'].append
    provenance = record['provenance']
    index = data_root/record['files']['smpl_sequence_index']
    if not index.is_file():
        issue('missing source sequence index: ' + record['files']['smpl_sequence_index'])
    else:
        row['checks']['sequence_index_sha256'] = sha256(index) == provenance['sequence_index_sha256']
        try:
            sequence = Gait3DDataset.read_smpl_sequence(index)  # verifies every frame NPZ SHA256
            frames = [int(f) for f in sequence['frame_indices']]
            row['checks']['source_frames_hash_and_order'] = True
            row['checks']['source_frame_indices_match_manifest'] = frames == record['source_frame_indices']
            row['source_frames'] = len(frames)
        except Exception as exc:
            row['checks']['source_frames_hash_and_order'] = False
            issue(f'source frames rejected: {exc}')
    parsing = record['metadata'].get('human_parsing', {})
    if parsing.get('file'):
        path = data_root/parsing['file']
        row['checks']['parsing_sha256'] = path.is_file() and sha256(path) == parsing['sha256']
        if not path.is_file():
            issue('missing parsing pkl: ' + parsing['file'])
    original = str(Path(review['replay_evidence']['path']).parent)
    folder, relative = locate_replay(original, replay_root, sid)
    row['replay_relative_dir'] = relative
    if folder is None:
        issue('missing replay folder: ' + relative)
    else:
        for key, name in (('replay_evidence', 'replay_evidence.json'), ('video', 'replay.mp4'), ('visual_review', 'visual_review.json')):
            path = folder/Path(review[key]['path']).name
            row['checks'][f'{name}_sha256'] = path.is_file() and sha256(path) == review[key]['sha256']
            if not path.is_file():
                issue(f'missing {name}')
        evidence_path = folder/'replay_evidence.json'
        if evidence_path.is_file():
            evidence = json.loads(evidence_path.read_text())
            row['checks']['replay_identity'] = (evidence.get('sample_id'), evidence.get('user_id')) == (sid, sample['user_id'])
            if 'source_frame_indices' in evidence:
                row['checks']['replay_source_frames'] = evidence['source_frame_indices'] == record['source_frame_indices']
            if 'source_sequence_index_sha256' in evidence:
                row['checks']['replay_bound_to_source_index'] = evidence['source_sequence_index_sha256'] == provenance['sequence_index_sha256']
            written = evidence.get('frames_written')
            row['replay_status'] = evidence.get('status')
            video = folder/'replay.mp4'
            if video.is_file() and written is not None:
                decoded = video_frames(video)
                row['decoded_video_frames'] = decoded
                row['checks']['video_decodes_all_written_frames'] = decoded is not None and decoded >= written
    failed = [k for k, v in row['checks'].items() if v is not True]
    row['issues'] += [f'check failed: {k}' for k in failed]
    row['status'] = 'PASS_PACKAGE_AND_REPLAY_VERIFICATION' if not row['issues'] else 'BLOCKED'
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=Path(os.environ.get('PRB_GAIT3D_ROOT', ROOT)))
    p.add_argument('--replay-root', type=Path, default=Path(os.environ.get('PRB_GAIT3D_REPLAY_ROOT', ROOT/'data/isaac')))
    p.add_argument('--batch', default='B09')
    p.add_argument('--first', type=int, default=1)
    p.add_argument('--last', type=int, default=48)
    p.add_argument('--out', type=Path, default=ROOT/'reports/gait3d_b09_replay_package.json')
    a = p.parse_args()
    samples = {s['number']: s for s in json.loads((ROOT/'motion_player/index.json').read_text())['samples']}
    manifest = {s['sample_id']: s for s in json.loads((ROOT/'manifests/gait3d.json').read_text())['samples']}
    reviews = {s['sample_id']: s for s in json.loads(REVIEW.read_text())['samples']}
    rows = [verify(n, samples[n], manifest[samples[n]['sample_id']], reviews[samples[n]['sample_id']],
                   a.data_root.resolve(), a.replay_root.resolve()) for n in range(a.first, a.last + 1)]
    report = {'batch': a.batch, 'video_ids': f'{a.first}-{a.last}', 'dataset': 'gait3d',
              'roots': {'data': 'PRB_GAIT3D_ROOT', 'replays': 'PRB_GAIT3D_REPLAY_ROOT'},
              'scope': 'Identity, hash and decode verification of the released source sequences and the previously reviewed kinematic Isaac replays. Replays are fixed-root kinematic playback at nominal timing: not task success, physics or persona evidence.',
              'license': 'Gait3D approved noncommercial research; source data and numerical derived data stay local',
              'summary': {'pass': sum(r['status'].startswith('PASS') for r in rows), 'blocked': sum(r['status'] == 'BLOCKED' for r in rows)},
              'samples': rows}
    a.out.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report['summary']))


if __name__ == '__main__':
    main()
