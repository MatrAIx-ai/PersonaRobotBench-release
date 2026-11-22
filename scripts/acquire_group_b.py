#!/usr/bin/env python3
"""Reproduce bounded Gait3D/EPIC-100/NTU-120/WLASL pilot acquisition.

Only selected media are retained. Standard library + ffmpeg/ffprobe; no inference API.
Existing raw files are reused, never overwritten. NTU uses verified HTTP byte ranges
and refuses to fall back to a complete archive download. Dataset terms still apply.
"""
import argparse
import collections
import csv
import datetime
import hashlib
import io
import json
import math
import pathlib
import re
import subprocess
import urllib.parse
import urllib.request
import zipfile

SOURCES = {
    'gait3d': ('Gait3D/Gait3D-Benchmark', 'cbbafe7c28b11da85aaabb2b5a4303503c82f70c'),
    'ntu120': ('shahroudy/NTURGB-D', 'ac2ebc87e6e9777ea6bac67e65e53b325b903f74'),
    'wlasl': ('dxli94/WLASL', 'ac00e6be631c1a2a486621b65f202219f3964d6b'),
    'epic_kitchens': ('epic-kitchens/epic-kitchens-100-annotations', 'ea8b40457a400c3fffa1c7f406ef3dc169cc2522'),
    'epic_downloader': ('epic-kitchens/download-scripts-100', '4f11fb2b579833f360c3c7bb917bf1e24a9787b5'),
}
NTU_ARCHIVE_ID = '1tEbuaEqMxAV7dNc4fqu1O4M7mC6CJ50w'
NTU_ARCHIVE_SIZE = 4780938300


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(url, path, limit=20_000_000):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f'Per-file byte cap exceeded: {url}')
        path.write_bytes(data)
    return path


def source(dataset, remote_path, local_path):
    repo, commit = SOURCES[dataset]
    url = f'https://raw.githubusercontent.com/{repo}/{commit}/{remote_path}'
    fetch(url, local_path)
    return {'annotation_url': url, 'annotation_sha256': sha(local_path), 'source_commit': commit}


def seconds(timestamp):
    h, m, s = map(float, timestamp.split(':'))
    return h * 3600 + m * 60 + s


def video_check(path):
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_format', '-show_streams', '-of', 'json', str(path)], capture_output=True, text=True, check=True, timeout=30)
    probe = json.loads(result.stdout)
    write_json(path.with_suffix('.ffprobe.json'), probe)
    decode = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'null', '-'], capture_output=True, text=True, timeout=60)
    if decode.returncode:
        raise RuntimeError(decode.stderr)
    return {'bytes': path.stat().st_size, 'sha256': sha(path), 'duration': probe['format']['duration'], 'readable': True, 'decode_stderr': decode.stderr}


def save_manifest(root, key, name, samples, notes, status):
    assert len(samples) == 10
    assert len({x['sample_id'] for x in samples}) == 10
    write_json(root / 'manifests' / f'{key}.json', {'dataset': name, 'status': status, 'samples': samples, 'access_notes': notes})


def wlasl(root):
    d = root / 'data/raw/wlasl'
    prov = source('wlasl', 'start_kit/WLASL_v0.3.json', d / 'WLASL_v0.3.json')
    source('wlasl', 'README.md', d / 'README.md')
    source('wlasl', 'start_kit/C-UDA-1.0.pdf', d / 'C-UDA-1.0.pdf')
    selected = []
    for gloss in json.loads((d / 'WLASL_v0.3.json').read_text()):
        choices = [x for x in gloss['instances'] if x['url'].endswith('.mp4') and x['signer_id'] in (31, 36) and x['frame_start'] == 1 and x['frame_end'] == -1]
        if {x['signer_id'] for x in choices} == {31, 36}:
            for signer in (31, 36):
                selected.append(dict(gloss=gloss['gloss'], **next(x for x in choices if x['signer_id'] == signer)))
        if len(selected) == 10:
            break
    write_json(d / 'selected_source_records.json', selected)
    samples, validations = [], []
    for x in selected:
        path = fetch(x['url'], d / 'videos' / f"{x['video_id']}.mp4")
        v = dict(video_id=x['video_id'], url=x['url'], **video_check(path))
        validations.append(v)
        samples.append({'sample_id': x['video_id'], 'user_id': str(x['signer_id']), 'source_subject_id': x['signer_id'], 'action': x['gloss'], 'instruction': f"Sign '{x['gloss']}'.", 'source_file': str(path.relative_to(root)), 'files': {'video': str(path.relative_to(root))}, 'start_time': 0.0, 'end_time': float(v['duration']), 'available_modalities': ['rgb'], 'available_user_metadata': [], 'explicit_persona': {}, 'condition': {'variation_id': x['variation_id']}, 'media_status': 'downloaded_verified', 'license': 'C-UDA-1.0', 'provenance': {**prov, 'source_url': x['url'], 'source_record': x, 'source_video_id': x['video_id'], 'video_sha256': v['sha256'], 'instruction_origin': 'benchmark_template', 'segmentation': {'method': 'released_annotation', 'frame_start': 1, 'frame_end': -1, 'fps': 25, 'end_rule': '-1 denotes end of source; end_time measured by ffprobe'}, 'selection_rule': 'First five official gloss records with complete direct MP4 clips for both signers 31 and 36.'}})
    write_json(d / 'media_validation.json', validations)
    save_manifest(root, 'wlasl', 'WLASL', samples, ['10 decoded clips; five shared glosses across two anonymous signers.', 'Signer is confounded with source website/background/camera; no meaningful research performance can be inferred.', 'variation_id is a released dialect variation label, stored as condition, never inferred from demographics. Cow differs across the two signers (0 vs 1), so exclude cow from strict condition-matched style comparisons. Tall is variation 1 for both; the other three glosses are variation 0 for both.', 'C-UDA-1.0 computational use only; retain attribution and downstream agreement if redistributing data. Raw videos excluded from Git.', 'HandSpeak URL probe returned 403; no bypass was attempted.'], 'downloaded_verified')


def epic(root):
    d = root / 'data/raw/epic_kitchens'
    prov = source('epic_kitchens', 'EPIC_100_validation.csv', d / 'EPIC_100_validation.csv')
    source('epic_kitchens', 'license.txt', d / 'license.txt')
    source('epic_downloader', 'data/epic_55_splits.csv', d / 'epic_55_splits.csv')
    source('epic_downloader', 'epic_downloader.py', d / 'epic_downloader.py')
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for x in csv.DictReader((d / 'EPIC_100_validation.csv').open()):
        if .5 < seconds(x['stop_timestamp']) - seconds(x['start_timestamp']) < 5:
            groups[x['participant_id']][x['verb'] + ' ' + x['noun']].append(x)
    users = ('P01', 'P03')
    actions = sorted(set(groups[users[0]]) & set(groups[users[1]]), key=lambda a: (sum(min(seconds(x['start_timestamp']) for x in groups[p][a]) for p in users), a))[:5]
    selected = [min(groups[p][a], key=lambda x: seconds(x['start_timestamp'])) for a in actions for p in users]
    splits = {x['video_id']: x['split'] for x in csv.DictReader((d / 'epic_55_splits.csv').open())}
    write_json(d / 'selected_source_records.json', selected)
    samples, validations = [], []
    for x in selected:
        start, stop = seconds(x['start_timestamp']), seconds(x['stop_timestamp'])
        url = f"https://data.bris.ac.uk/datasets/3h91syskeag572hl6tvuovwv4d/videos/{splits[x['video_id']]}/{x['participant_id']}/{x['video_id']}.MP4"
        path = d / 'clips' / f"{x['narration_id']}.mp4"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=30) as response:
                if response.headers.get('Accept-Ranges') != 'bytes':
                    raise RuntimeError('Source does not advertise byte ranges; refusing full kitchen transfer')
            # Input seek uses the official server's HTTP byte ranges, retaining only this segment.
            cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'warning', '-y', '-rw_timeout', '15000000', '-ss', str(start), '-i', url, '-t', str(stop-start), '-an', '-vf', 'scale=-2:360', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23', '-threads', '2', str(path)]
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
            write_json(path.with_suffix('.command.json'), {'command': cmd, 'returncode': run.returncode, 'stderr': run.stderr})
            run.check_returncode()
        v = dict(sample_id=x['narration_id'], url=url, **video_check(path)); validations.append(v)
        samples.append({'sample_id': x['narration_id'], 'user_id': x['participant_id'], 'source_subject_id': x['participant_id'], 'action': x['verb'] + ' ' + x['noun'], 'instruction': x['narration'], 'source_file': str(path.relative_to(root)), 'files': {'video': str(path.relative_to(root))}, 'source_video_id': x['video_id'], 'start_time': start, 'end_time': stop, 'clip_start_time': 0.0, 'clip_end_time': float(v['duration']), 'available_modalities': ['rgb'], 'available_user_metadata': [], 'explicit_persona': {}, 'media_status': 'downloaded_verified', 'license': 'CC-BY-NC-4.0', 'provenance': {**prov, 'source_url': url, 'source_record': x, 'source_video_id': x['video_id'], 'video_sha256': v['sha256'], 'instruction_origin': 'released_narration', 'segmentation': {'method': 'released_action_timestamps', 'source_start_time': start, 'source_end_time': stop, 'local_clip_start_time': 0.0}, 'transformation': 'HTTP ranged input; exact annotated time seek/duration, resize to height 360 preserving aspect; H.264 CRF23; audio omitted.', 'selection_rule': 'Five common verb+noun labels for P01 and P03, minimizing sum of earliest segment start; 0.5 < duration < 5 seconds; one earliest clip per user/action.'}})
    write_json(d / 'media_validation.json', validations)
    save_manifest(root, 'epic_kitchens', 'EPIC-KITCHENS-100', samples, ['10 annotated clips from the EPIC-100 validation release; 2 participants, 5 shared actions, 7 source recordings.', 'The selected recordings originated in EPIC-55 and are included in EPIC-100. Download split test is EPIC-55 storage organization; semantic annotations are EPIC-100 validation.', 'Only ranged, resized clips retained; full kitchens never stored.', 'Background/kitchen/source recording can reveal participant; enforce source-video disjoint support and report confounds.', 'No released per-user demographic fields used. CC-BY-NC-4.0; attribution retained; modifications documented.'], 'downloaded_verified')


def gait(root):
    d = root / 'data/raw/gait3d'
    prov = source('gait3d', 'datasets/Gait3D/Gait3D.json', d / 'partition.json')
    source('gait3d', 'README.md', d / 'README.md')
    selected = json.loads((d / 'partition.json').read_text())['PROBE_SET'][:10]
    samples = []
    for identifier in selected:
        samples.append({'sample_id': identifier, 'user_id': identifier.split('-')[0], 'source_subject_id': identifier.split('-')[0], 'action': 'walking', 'instruction': 'Walk.', 'source_file': None, 'start_time': None, 'end_time': None, 'available_modalities': [], 'dataset_modalities': ['silhouette', '2d_pose', 'smpl'], 'available_user_metadata': [], 'explicit_persona': {}, 'media_status': 'metadata_only', 'license': 'Gait3D signed dataset agreement required', 'provenance': {**prov, 'source_url': prov['annotation_url'], 'source_record': identifier, 'source_partition': 'PROBE_SET', 'instruction_origin': 'benchmark_template', 'action_origin': 'dataset_walking_scope', 'selection_rule': 'First ten real sequence identifiers in official public PROBE_SET.'}})
    save_manifest(root, 'gait3d', 'Gait3D', samples, ['Ten real probe sequences indexed from public metadata only; zero media downloaded or validated.', 'Public probe partition has one selected sequence per identity; cannot test repeated-user consistency with this selection.', 'Released SMPL should route directly to body retargeting when supplied; no video reconstruction needed.', 'Raw data requires signed agreement https://gait3d.github.io/resources/AgreementForGait3D.pdf; no application submitted or agreement signed on user behalf.', 'No demographic or personality fields assumed.'], 'metadata_only')


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.pos, self.requests = url, size, 0, []
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos
    def read(self, count=-1):
        count = min(self.size - self.pos, count if count >= 0 else self.size - self.pos)
        if count <= 0: return b''
        if count > 16_000_000: raise ValueError('Range request exceeds 16 MB safety cap')
        start, end = self.pos, self.pos + count - 1
        with urllib.request.urlopen(urllib.request.Request(self.url, headers={'Range': f'bytes={start}-{end}'}), timeout=30) as response:
            if response.status != 206: raise RuntimeError('Server ignored range; refusing whole archive')
            if response.headers.get('Content-Range') != f'bytes {start}-{end}/{self.size}': raise RuntimeError('Unexpected Content-Range')
            data = response.read(count + 1)
        if len(data) != count: raise RuntimeError('Range response length mismatch')
        self.pos += count
        self.requests.append({'start': start, 'end': end, 'bytes': count, 'status': 206})
        return data


def skeleton_check(path):
    lines = path.read_text().splitlines(); i = 0; frames = int(lines[i]); i += 1
    bodies, tracks, joints = collections.Counter(), collections.Counter(), collections.Counter()
    tracking_states = collections.Counter()
    for _ in range(frames):
        nb = int(lines[i]); i += 1; bodies[nb] += 1
        for _ in range(nb):
            track = lines[i].split()[0]; i += 1; tracks[track] += 1
            nj = int(lines[i]); i += 1; joints[nj] += 1
            for _ in range(nj):
                values = list(map(float, lines[i].split())); i += 1
                if len(values) != 12: raise ValueError('Unexpected skeleton joint record')
                if not all(math.isfinite(x) for x in values): raise ValueError('Nonfinite skeleton coordinate')
                tracking_states[int(values[-1])] += 1
    if i != len(lines): raise ValueError('Skeleton record not completely parsed')
    if frames == 0 or not tracks: raise ValueError('Empty skeleton')
    return {'sample_id': path.stem, 'bytes': path.stat().st_size, 'sha256': sha(path), 'num_frames': frames, 'body_count_distribution': dict(bodies), 'track_observation_counts': dict(tracks), 'joint_count_distribution': dict(joints), 'joint_tracking_states': dict(tracking_states), 'nonfinite_joint_records': 0, 'readable': True}


def ntu(root):
    d = root / 'data/raw/ntu120'
    prov = source('ntu120', 'README.md', d / 'README.md')
    missing_path = d / 'missing_skeletons.txt'
    source('ntu120', 'Matlab/NTU_RGBD120_samples_with_missing_skeletons.txt', missing_path)
    missing = set(missing_path.read_text().split())
    # This public skeleton archive is linked directly in the official dataset README.
    url = f'https://drive.usercontent.google.com/uc?id={NTU_ARCHIVE_ID}&export=download'
    with urllib.request.urlopen(url, timeout=30) as response:
        page = response.read(100_000).decode()
    pairs = re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]+)"', page)
    if not pairs: raise RuntimeError('Google Drive download form changed; inspect access rather than bypass')
    url = 'https://drive.usercontent.google.com/download?' + urllib.parse.urlencode(pairs)
    stream = HTTPRangeFile(url, NTU_ARCHIVE_SIZE)
    archive = zipfile.ZipFile(stream)
    names = archive.namelist()
    write_json(d / 'archive_names.json', names)
    groups = collections.defaultdict(dict)
    for name in names:
        m = re.search(r'(S\d{3})(C\d{3})(P\d{3})(R\d{3})(A\d{3})\.skeleton$', name)
        if m and m[1] == 'S018' and m[2] == 'C003' and m[4] == 'R001' and pathlib.Path(name).stem not in missing:
            groups[m[3]][m[5]] = name
    pair = ('P008', 'P041')
    actions = sorted(set(groups[pair[0]]) & set(groups[pair[1]]))[:5]
    selected = [groups[p][action] for action in actions for p in pair]
    write_json(d / 'selected_archive_names.json', selected)
    labels = {f'A{int(n):03d}': text.strip().rstrip('.') for n, text in re.findall(r'\* A(\d+)\. ([^\n]+)', (d / 'README.md').read_text())}
    samples, validations = [], []
    for name in selected:
        path = d / 'skeletons' / pathlib.Path(name).name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(name))
        v = skeleton_check(path); validations.append(v)
        m = re.fullmatch(r'(S\d{3})(C\d{3})(P\d{3})(R\d{3})(A\d{3})', path.stem)
        samples.append({'sample_id': path.stem, 'user_id': m[3], 'source_subject_id': m[3], 'action': labels[m[5]], 'instruction': labels[m[5]], 'source_file': str(path.relative_to(root)), 'files': {'skeleton': str(path.relative_to(root))}, 'start_time': None, 'end_time': None, 'num_frames': v['num_frames'], 'available_modalities': ['skeleton_3d'], 'dataset_modalities': ['rgb', 'depth', 'infrared', 'skeleton_3d'], 'available_user_metadata': [], 'explicit_persona': {}, 'condition': {'setup': m[1], 'camera': m[2], 'replication': m[4]}, 'media_status': 'downloaded_verified', 'license': 'NTU RGB+D academic non-commercial research terms; redistribution/derived-dataset restrictions', 'provenance': {**prov, 'source_url': f'https://drive.google.com/file/d/{NTU_ARCHIVE_ID}/view', 'archive_member': name, 'skeleton_sha256': v['sha256'], 'source_action_class': m[5], 'source_video_id': m[1] + m[3] + m[4] + m[5], 'instruction_origin': 'benchmark_template_from_released_action_label', 'selection_rule': 'S018, camera C003, repetition R001; P008 and P041; first five common available actions, excluding official missing-skeleton list.', 'timing': 'No timestamps in skeleton text; start/end seconds intentionally unknown rather than assuming FPS.'}})
    write_json(d / 'skeleton_validation.json', validations)
    write_json(d / 'range_requests.json', stream.requests)
    with (d / 'range_request_runs.jsonl').open('a') as history:
        history.write(json.dumps({'time_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'bytes': sum(x['bytes'] for x in stream.requests), 'requests': stream.requests}) + '\n')
    save_manifest(root, 'ntu120', 'NTU RGB+D 120', samples, ['Ten released 3D skeleton sequences from official public archive; P008/P041 × five shared actions A061-A065.', 'Selective ZIP range reads; full 4.78 GB archive never downloaded. Range log records transferred bytes.', 'No video reconstruction needed. Skeleton body tracking IDs are sequence-local tracks, separate from persistent performer Pxxx.', 'Every selected frame contains exactly one tracked body and 25 joints. Some joints are SDK-inferred (trackingState=1), recorded separately from tracked joints (=2); no selected joint has state 0.', 'Participant-level demographic mapping not used; reported population diversity is population_statistics_only.', 'NTU terms restrict redistribution, derived dataset generation, and commercial use without permission; this pilot retains raw samples locally and writes reference manifests. Do not redistribute skeletons.', 'Raw RGB/depth/IR downloads normally require institutional registration, release agreement and approval; no request submitted.'], 'downloaded_verified')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1])
    parser.add_argument('--dataset', choices=['all', 'gait3d', 'epic_kitchens', 'ntu120', 'wlasl'], default='all')
    args = parser.parse_args()
    handlers = {'gait3d': gait, 'epic_kitchens': epic, 'ntu120': ntu, 'wlasl': wlasl}
    for key, handler in handlers.items():
        if args.dataset in ('all', key):
            handler(args.root.resolve())
            print(f'{key}: manifest written; 10 records')


if __name__ == '__main__':
    main()
