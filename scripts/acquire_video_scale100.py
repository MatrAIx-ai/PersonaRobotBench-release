#!/usr/bin/env python3
"""Select and acquire bounded RGB samples, preserving frozen pilot10 evidence.

Writes only outputs/scale100 and new files under existing data/raw/data/pilot.
No official manifest, shared loader, original pilot index, or GPU operation is changed.
Use `plan` before `fetch`; ActionSense metadata reads require h5py/fsspec/aiohttp.
"""
import argparse
import ast
from collections import Counter, defaultdict
from contextlib import ExitStack
import copy
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlparse
import zipfile
import zlib

from fetch_actionsense_pilot import (digest, download_if_absent, read_json,
    save_if_absent, save_json_if_absent, save_selection, verify_video)
from fetch_autsl_pilot import MultiHTTP, BASE, LABEL_URL, GLOSS_URL

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ('actionsense', 'autsl', 'wlasl', 'epic_kitchens')


def write(path, value):
    save_selection(path, value)


def seconds(value):
    h, m, s = map(float, value.split(':'))
    return h * 3600 + m * 60 + s


def csv_rows(path, dictionaries=True):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream) if dictionaries else csv.reader(stream))


def frozen(root, dataset):
    return read_json(root / 'manifests/pilot10' / (dataset + '.json'))


def old_rows(root, dataset):
    return copy.deepcopy(frozen(root, dataset)['samples'])


def selection_autsl(root):
    raw = root / 'data/raw/autsl'
    labels = csv_rows(raw / 'train_labels.csv', False)
    glosses = {int(x['ClassId']): x for x in csv_rows(raw / 'SignList_ClassId_TR_EN.csv')}
    selected = []
    for user in ('signer0', 'signer2', 'signer3', 'signer4', 'signer5'):
        for class_id in range(10):
            choices = [name for name, label in labels if name.startswith(user + '_') and int(label) == class_id]
            if len(choices) < 2:
                raise ValueError('Insufficient real repetitions')
            for name in choices[:2]:
                selected.append(dict(sample_id=name, user_id=user, action=glosses[class_id]['EN'],
                    class_id=class_id, turkish_gloss=glosses[class_id]['TR']))
    return selected


def selection_wlasl(root):
    allowed_hosts = {'signstock.blob.core.windows.net', 's3-us-west-1.amazonaws.com'}
    preferred_users = {31, 36, 4, 38, 32, 6, 39, 45}
    old = old_rows(root, 'wlasl')
    selected = [copy.deepcopy(r['provenance']['source_record']) for r in old]
    seen = {r['video_id'] for r in selected}
    counts = Counter(r['signer_id'] for r in selected)
    groups = []
    for gloss in read_json(root / 'data/raw/wlasl/WLASL_v0.3.json'):
        by_variation = defaultdict(list)
        for x in gloss['instances']:
            if (x['frame_start'] == 1 and x['frame_end'] == -1 and x['url'].lower().endswith('.mp4')
                    and urlparse(x['url']).hostname in allowed_hosts and x['signer_id'] in preferred_users):
                by_variation[x['variation_id']].append(dict(gloss=gloss['gloss'], **x))
        for variation, records in sorted(by_variation.items()):
            if len({r['signer_id'] for r in records}) >= 2:
                groups.append(records)
    # Matched-variation shared gloss groups; keep multiple released instances where available.
    # Existing cow variation mismatch is frozen evidence and not silently changed.
    for records in groups:
        new = [r for r in records if r['video_id'] not in seen]
        new.sort(key=lambda r: (counts[r['signer_id']], r['signer_id'], r['video_id']))
        for r in new:
            if len(selected) == 100:
                break
            selected.append(r); seen.add(r['video_id']); counts[r['signer_id']] += 1
        if len(selected) == 100:
            break
    if len(selected) != 100:
        raise ValueError('Insufficient full direct WLASL clips')
    return [dict(sample_id=r['video_id'], user_id=str(r['signer_id']), action=r['gloss'], source_record=r) for r in selected]


def selection_epic(root):
    raw = root / 'data/raw/epic_kitchens'
    splits = {r['video_id']: r['split'] for r in csv_rows(raw / 'epic_55_splits.csv')}
    groups = defaultdict(lambda: defaultdict(list))
    for x in csv_rows(raw / 'EPIC_100_validation.csv'):
        duration = seconds(x['stop_timestamp']) - seconds(x['start_timestamp'])
        if x['video_id'] in splits and .5 < duration < 5:
            groups[x['participant_id']][x['verb'] + ' ' + x['noun']].append(x)
    users = ('P01', 'P03', 'P18', 'P22', 'P30')
    common = sorted(set.intersection(*(set(a for a, rows in groups[u].items() if len(rows) >= 2) for u in users)))
    selected = [copy.deepcopy(r['provenance']['source_record']) for r in old_rows(root, 'epic_kitchens')]
    seen = {r['narration_id'] for r in selected}
    for user in users:
        for action in common:
            choices = groups[user][action]
            while sum(r['participant_id'] == user and r['verb'] + ' ' + r['noun'] == action for r in selected) < 2:
                recording_counts = Counter(r['video_id'] for r in selected if r['participant_id'] == user)
                remaining = [r for r in choices if r['narration_id'] not in seen]
                r = min(remaining, key=lambda r: (recording_counts[r['video_id']], seconds(r['start_timestamp']), r['narration_id']))
                selected.append(r); seen.add(r['narration_id'])
        while sum(r['participant_id'] == user for r in selected) < 20:
            action_counts = Counter(r['verb'] + ' ' + r['noun'] for r in selected if r['participant_id'] == user)
            recording_counts = Counter(r['video_id'] for r in selected if r['participant_id'] == user)
            remaining = [r for a in common for r in groups[user][a] if r['narration_id'] not in seen]
            r = min(remaining, key=lambda r: (action_counts[r['verb'] + ' ' + r['noun']], recording_counts[r['video_id']], seconds(r['start_timestamp']), r['narration_id']))
            selected.append(r); seen.add(r['narration_id'])
    return [dict(sample_id=r['narration_id'], user_id=r['participant_id'], action=r['verb'] + ' ' + r['noun'],
        source_record=r, source_url=f"https://data.bris.ac.uk/datasets/3h91syskeag572hl6tvuovwv4d/videos/{splits[r['video_id']]}/{r['participant_id']}/{r['video_id']}.MP4",
        source_start=seconds(r['start_timestamp']), source_end=seconds(r['stop_timestamp'])) for r in selected]


def actionsense_sources(root):
    urls = list(dict.fromkeys(re.findall(r'href="([^"]+)"', (root / 'data/raw/actionsense/index.html').read_text())))
    sources = []
    for user in ('S00', 'S02', 'S03', 'S04', 'S05'):
        h5s = [u for u in urls if user in u and 'wearable_data/' in u and u.endswith('.hdf5')]
        videos = [u for u in urls if user in u and u.endswith('world_frame.mp4')]
        # Preserve split2 recording for old subjects; use each new subject's last matched recording.
        h5 = h5s[1] if user in ('S00', 'S02') else h5s[-1]
        stamp = h5.rsplit('/', 1)[-1].split('_streamLog')[0]
        video = next(u for u in videos if stamp in u)
        split = h5s.index(h5) + 1
        sources.append(dict(user_id=user, hdf5_url=h5, source_url=video, split=split))
    return sources


def actionsense_metadata(root, source):
    import numpy as np
    uid, split = source['user_id'], source['split']
    raw = root / 'data/raw/actionsense'
    name = f'{uid}_split{split}'
    path = raw / f'{name}_activity_labels.json'
    if path.exists():
        labels = read_json(path)
        if labels.get('source_url') != source['hdf5_url'] or 'labels' not in labels:
            raise ValueError('Existing label cache has a different source/schema')
    else:
        import fsspec
        import h5py
        with fsspec.open(source['hdf5_url'], block_size=262144, cache_type='blockcache') as remote:
            with h5py.File(remote, 'r') as h5:
                group = h5['experiment-activities/activities']
                entries = [dict(time_s=float(t), data=[x.decode() for x in row])
                    for t, row in zip(group['time_s'][:].ravel(), group['data'][:])]
                video = h5['eye-tracking-video-world/frame_timestamp']
                times, data = video['time_s'][:].ravel(), video['data'][:].ravel()
                labels = dict(source_url=source['hdf5_url'], labels=entries,
                    first_video_time_s=float(times[0]), last_video_time_s=float(times[-1]), frame_count=len(times),
                    first_video_timestamp=float(data[0]), last_video_timestamp=float(data[-1]))
                save_if_absent(raw / f'{name}_timestamps.npz', lambda p: np.savez(p, time_s=times, data=data))
        save_json_if_absent(path, labels)
    return labels


def selection_actionsense(root):
    selected = []
    old = {r['sample_id']: r for r in old_rows(root, 'actionsense')}
    for source in actionsense_sources(root):
        labels = actionsense_metadata(root, source)
        choices = []
        for i, entry in enumerate(labels['labels'][:-1]):
            action = entry['data'][0]
            following = labels['labels'][i+1]
            if entry['data'][1:3] != ['Start', 'Good'] or following['data'][:3] != [action, 'Stop', 'Good']:
                continue
            if following['time_s'] - entry['time_s'] < 8:
                continue
            start = (entry['time_s'] + following['time_s']) / 2 - 4 - labels['first_video_time_s']
            if start < 0 or start + 8 > labels['last_video_time_s'] - labels['first_video_time_s']:
                continue
            sid = f"{source['user_id']}_split{source['split']}_label{i:03d}"
            choices.append(dict(**source, sample_id=sid, action=action, source_start=start, source_end=start+8,
                label_row=i, video_epoch=labels['first_video_time_s'], frame_count=labels['frame_count'],
                video_span=labels['last_video_time_s']-labels['first_video_time_s'],
                label_cache=str((root / 'data/raw/actionsense' / f"{source['user_id']}_split{source['split']}_activity_labels.json").relative_to(root)),
                source_interval_epoch=[entry['time_s'], following['time_s']]))
        chosen = [r for r in choices if r['sample_id'] in old]
        # Seed multiple executions of the shared kitchen actions before balancing remaining actions.
        priority = ['Peel a cucumber', 'Slice a cucumber', 'Peel a potato', 'Slice a potato', 'Slice bread']
        while len(chosen) < 20:
            counts = Counter(r['action'] for r in chosen)
            remaining = [r for r in choices if r not in chosen]
            if not remaining:
                raise ValueError(f"Fewer than 20 valid independent Good intervals for {source['user_id']}")
            r = min(remaining, key=lambda r: (0 if r['action'] in priority and counts[r['action']] < 3 else 1,
                counts[r['action']], r['label_row']))
            chosen.append(r)
        selected.extend(chosen)
    return selected


def validate_selection(root, dataset, rows):
    assert len(rows) == 100 and len({r['sample_id'] for r in rows}) == 100
    indexed = {r['sample_id']: r for r in rows}
    for old in old_rows(root, dataset):
        assert old['sample_id'] in indexed
        r = indexed[old['sample_id']]
        assert r['user_id'] == old['user_id'] and r['action'] == old['action']
    assert len({r['user_id'] for r in rows}) >= 2
    assert all(len({r['action'] for r in rows if r['user_id'] == u}) >= 2 for u in {r['user_id'] for r in rows})
    for row in rows:
        if 'source_start' in row:
            assert 0 <= row['source_start'] < row['source_end']
            assert row['source_end'] - row['source_start'] <= 8.001
    return dict(sample_count=len(rows), users=dict(Counter(r['user_id'] for r in rows)),
        actions=dict(Counter(r['action'] for r in rows)), frozen_pilot10_retained=True)


def plan(root, dataset):
    rows = globals()['selection_' + ('epic' if dataset == 'epic_kitchens' else dataset)](root)
    stats = validate_selection(root, dataset, rows)
    out = root / 'outputs/scale100' / dataset
    write(out / 'selection.json', rows)
    old = old_rows(root, dataset)
    old_bytes = sum((root / r['files']['video']).stat().st_size for r in old)
    old_seconds = sum(float(r.get('clip_end_time', r['end_time'])) - float(r.get('clip_start_time', r['start_time'])) for r in old)
    seconds_total = sum(r['source_end']-r['source_start'] for r in rows) if 'source_start' in rows[0] else old_seconds * 10
    write(out / 'resource_plan.json', dict(**stats, frozen_manifest_sha256=digest(root/'manifests/pilot10'/f'{dataset}.json'),
        selection_sha256=digest(out/'selection.json'), selected_duration_seconds=seconds_total,
        duration_basis='exact released selected intervals' if 'source_start' in rows[0] else 'estimate from frozen 10; actual media duration verified after fetch',
        estimated_retained_video_bytes=round(old_bytes/old_seconds*seconds_total), new_media_count=90,
        per_direct_file_cap_bytes=20_000_000, per_archive_read_cap_bytes=32*1024*1024,
        full_recording_or_archive_download=False, gpu=False,
        network_accounting='AUTSL exact archive range bytes; other providers retained bytes measured, HTTP transfer bytes not inferred from output size',
        created_at=datetime.now(timezone.utc).isoformat()))
    print(dataset, stats, flush=True)


def public_archive_key():
    # Reuse the existing official public-distribution key without printing or duplicating it.
    tree = ast.parse((Path(__file__).parent / 'fetch_autsl_pilot.py').read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == 'pwd' and isinstance(node.value, ast.Constant):
            return node.value.value
    raise RuntimeError('Existing public-distribution key not found')


def ensure_range(url):
    import requests
    with requests.get(url, headers={'Range': 'bytes=0-0'}, stream=True, timeout=30) as response:
        response.raise_for_status()
        if response.status_code != 206 or not response.headers.get('Content-Range', '').startswith('bytes 0-0/'):
            raise ValueError('Source does not honor bounded ranges')
        if len(response.raw.read(2)) != 1:
            raise ValueError('Unexpected one-byte range response')


def bounded_clip(path, url, start, duration, width=None):
    ensure_range(url)
    def produce(temp):
        command = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-rw_timeout', '15000000',
            '-ss', str(start), '-i', url, '-t', str(duration), '-an', '-vf', f'scale={width}:-2' if width else 'scale=-2:360',
            '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23', '-threads', '2', '-movflags', '+faststart', '-n', str(temp)]
        subprocess.run(command, capture_output=True, text=True, check=True, timeout=120)
    save_if_absent(path, produce, verify_video)


def base_row(item, path, root, probe, license):
    local = str(path.relative_to(root))
    return dict(sample_id=item['sample_id'], user_id=item['user_id'], source_subject_id=item['user_id'],
        action=item['action'], instruction=item['action'], source_file=local, files={'video': local},
        start_time=0., end_time=float(probe['format']['duration']), available_modalities=['rgb'],
        available_user_metadata=[], explicit_persona={}, media_status='downloaded_verified', license=license,
        provenance=dict(video_sha256=digest(path), full_decode_check='PASS', instruction_origin='released_action_label',
            selection_manifest='outputs/scale100/' + item.get('dataset', '') + '/selection.json'))


def acquire_one(root, dataset, item, context):
    sid = item['sample_id']
    raw = root / 'data/raw' / dataset
    if dataset == 'autsl':
        path = root / 'data/pilot/autsl' / (sid + '_color.mp4')
        if context.get('archive') is None:
            remote = context['stack'].enter_context(MultiHTTP())
            context['remote'] = remote
            context['archive'] = context['stack'].enter_context(zipfile.ZipFile(remote))
            context['members'] = {Path(x.filename).name: x for x in context['archive'].infolist()}
        info = context['members'][sid + '_color.mp4']
        if info.file_size > 20_000_000:
            raise ValueError('Member exceeds bounded short-clip cap')
        range_index = len(context['remote'].ranges)
        save_if_absent(path, lambda p: p.write_bytes(context['archive'].read(info, pwd=public_archive_key())), verify_video)
        if zlib.crc32(path.read_bytes()) != info.CRC:
            raise ValueError('Archive CRC mismatch')
        row = base_row(item, path, root, verify_video(path), 'AUTSL academic/research use only; commercial use prohibited')
        row.update(source_video_id=sid, split='train')
        row['provenance'].update(source_url=BASE+'001', archive_member=info.filename, archive_index_crc32=f'{info.CRC:08x}',
            source_subject_id=item['user_id'], class_id=item['class_id'], turkish_gloss=item['turkish_gloss'],
            label_source_url=LABEL_URL, gloss_source_url=GLOSS_URL, label_source_sha256=digest(raw/'train_labels.csv'),
            gloss_source_sha256=digest(raw/'SignList_ClassId_TR_EN.csv'), sha256=digest(path),
            archive_transfer_ranges=context['remote'].ranges[range_index:],
            download_method='Strict 206 HTTP byte ranges; selected RGB ZIP members only',
            selection='Five released signers x class IDs 0-9 x first two CSV-listed instances; frozen old ten retained')
    elif dataset == 'wlasl':
        record = item['source_record']; path = raw / 'videos' / (sid + '.mp4')
        download_if_absent(path, record['url'], verify_video, max_bytes=20_000_000)
        row = base_row(item, path, root, verify_video(path), 'C-UDA-1.0')
        row.update(source_subject_id=record['signer_id'], instruction=f"Sign '{item['action']}'.", condition={'variation_id': record['variation_id']})
        row['provenance'].update(annotation_url=frozen(root,dataset)['samples'][0]['provenance']['annotation_url'],
            annotation_sha256=digest(raw/'WLASL_v0.3.json'), source_url=record['url'], source_record=record,
            source_video_id=sid, instruction_origin='benchmark_template',
            segmentation=dict(method='released_annotation', frame_start=1, frame_end=-1, fps=record['fps'], end_rule='end of full released short source clip'),
            selection_rule='Frozen old10 plus complete Azure/S3 clips grouped by official gloss and matching variation, multiple original signers')
    elif dataset == 'epic_kitchens':
        record = item['source_record']; path = raw / 'clips' / (sid+'.mp4')
        if not path.exists():
            bounded_clip(path, item['source_url'], item['source_start'], item['source_end']-item['source_start'])
        row = base_row(item, path, root, verify_video(path), 'CC-BY-NC-4.0')
        row.update(source_video_id=record['video_id'], instruction=record['narration'], start_time=item['source_start'],
            end_time=item['source_end'], clip_start_time=0., clip_end_time=float(verify_video(path)['format']['duration']))
        row['provenance'].update(annotation_url=frozen(root,dataset)['samples'][0]['provenance']['annotation_url'],
            annotation_sha256=digest(raw/'EPIC_100_validation.csv'), source_url=item['source_url'], source_record=record,
            source_video_id=record['video_id'], instruction_origin='released_narration',
            segmentation=dict(method='released_action_timestamps', source_start_time=item['source_start'], source_end_time=item['source_end'], local_clip_start_time=0.),
            transformation='HTTP range seek; exact original action interval; resize height360; H264 CRF23; audio omitted',
            selection_rule='Frozen old10; five original participants x20; nine shared actions with >=2 instances, preferring less represented recordings')
    else:
        labels = read_json(root / item['label_cache'])
        probe_path = raw / f"{item['user_id']}_split{item['split']}_source_video_probe.json"
        if not probe_path.exists():
            ensure_range(item['source_url'])
            probe = json.loads(subprocess.run(['ffprobe','-v','error','-show_entries','stream=duration,nb_frames,avg_frame_rate,width,height','-of','json',item['source_url']],capture_output=True,text=True,check=True,timeout=60).stdout)
            save_json_if_absent(probe_path, probe)
        stream = read_json(probe_path)['streams'][0]
        if int(stream['nb_frames']) != item['frame_count'] or abs(float(stream['duration'])-item['video_span']) >= .1:
            raise ValueError('Video/HDF5 timestamp count or duration mismatch')
        path = root / 'data/pilot/actionsense' / (sid+'.mp4')
        if not path.exists():
            bounded_clip(path,item['source_url'],item['source_start'],8,width=640)
        row = base_row(item,path,root,verify_video(path),'CC BY-NC-SA 4.0')
        row.update(source_video_id=item['source_url'])
        row['provenance'].update(source_url=item['source_url'],label_source_url=item['hdf5_url'],
            label_source_sha256=digest(root/item['label_cache']), source_start_time=item['source_start'],source_end_time=item['source_end'],
            source_video_first_frame_epoch_s=item['video_epoch'], label_row_index=item['label_row'],
            label_rows=labels['labels'][item['label_row']:item['label_row']+2], source_video_probe=read_json(probe_path),
            source_dataset_citation='DelPreto et al., ActionSense, NeurIPS 2022 Datasets and Benchmarks',
            local_start_time=0.,local_end_time=row['end_time'],sha256=digest(path),
            transformation='Middle8 seconds of original Good action; resize width640; H264 CRF23; audio omitted',
            selection_limitations='Multiple Good intervals per original participant; intervals from one selected recording per participant. No cross-session claim.')
        attach_actionsense_persona(root,row)
        attach_actionsense_motion(root,row,item,context)
    return row


def attach_actionsense_persona(root, row):
    import openpyxl
    raw=root/'data/raw/actionsense'; uid=row['user_id']
    wb=openpyxl.load_workbook(raw/'survey.xlsx',data_only=True)
    physical=openpyxl.load_workbook(raw/'body_measurements.xlsx',data_only=True)['Measurements']
    def lookup(sheet):return next((i,r) for i,r in enumerate(wb[sheet].values,1) if len(r)>1 and r[1]==uid)
    info_i,info=lookup('Subject Information');exp_i,exp=lookup('Subject Expertise');pref_i,pref=lookup('Robot Assistants')
    phy_i,phy=next((i,r) for i,r in enumerate(physical.values,1) if len(r)>1 and r[1]==uid)
    headers=list(physical.values)[1]; exp_headers=list(wb['Subject Expertise'].values)[8]; pref_headers=list(wb['Robot Assistants'].values)[7]
    row['explicit_persona']={'handedness':info[2],'eye_dominance':info[3],
        'physical':{headers[i]:phy[i] for i in range(2,14) if phy[i] is not None},
        'expertise':{exp_headers[i]:exp[i] for i in range(2,7) if isinstance(exp[i],(int,float))},
        'preferences':{'robot_assistant':{pref_headers[i]:{'autonomous':pref[i],'collaborative':pref[i+1]} for i in range(2,20,2)}}}
    row['available_user_metadata']=list(row['explicit_persona']);row['persona_evidence']={}
    for key,sheet,i,col,file,url in [('handedness','Subject Information',info_i,'C','survey.xlsx','ActionSense_survey_data.xlsx'),
        ('eye_dominance','Subject Information',info_i,'D','survey.xlsx','ActionSense_survey_data.xlsx'),
        ('expertise','Subject Expertise',exp_i,'C:G','survey.xlsx','ActionSense_survey_data.xlsx'),
        ('preferences','Robot Assistants',pref_i,'C:T','survey.xlsx','ActionSense_survey_data.xlsx'),
        ('physical','Measurements',phy_i,'C:N','body_measurements.xlsx','ActionSense_body_measurements.xlsx')]:
        row['persona_evidence'][key]=dict(source_url='https://data.csail.mit.edu/ActionNet/survey_data/'+url,mapping='participant_id',source_subject_id=uid,
            worksheet=sheet,row=i,columns=col,subject_column='B',source_file='data/raw/actionsense/'+file,source_sha256=digest(raw/file))
    row['persona_evidence']['expertise']['scale']={'minimum':0,'minimum_label':'Novice','maximum':10,'maximum_label':'Expert'}
    row['persona_evidence']['preferences']['scale']={'minimum':0,'minimum_label':'Not at all','maximum':10,'maximum_label':'Definitely'}
    workload_i,workload=lookup('NASA TLX Workload');headers=list(wb['NASA TLX Workload'].values)[7]
    row['condition']={'session_workload':{headers[i]:workload[i] for i in range(2,8)},
        'source':dict(worksheet='NASA TLX Workload',row=workload_i,mapping='participant_id'),
        'note':'Reported whole-session workload; not persistent persona or per-action annotation.'}


def attach_actionsense_motion(root,row,item,context):
    import numpy as np
    import fsspec
    import h5py
    path=root/'data/pilot/actionsense'/f"{item['sample_id']}_xsens.npz"
    sidecar=path.with_suffix('.json')
    if not path.exists():
        handles=context.setdefault('h5_handles',{})
        source=item['hdf5_url']
        if source not in handles:
            remote=context['stack'].enter_context(fsspec.open(source,block_size=262144,cache_type='blockcache'))
            handle=context['stack'].enter_context(h5py.File(remote,'r'));group=handle['xsens-segments/position_cm']
            handles[source]=(group,group['time_s'][:].ravel())
        group,timestamps=handles[source]
        start,end=item['source_start']+item['video_epoch'],item['source_end']+item['video_epoch']
        first,last=np.searchsorted(timestamps,[start,end],side='left');times=timestamps[first:last]-start
        joints=group['data'][first:last,:23,:]/100.
        if len(times)<200 or not np.isfinite(joints).all() or not (np.diff(times)>0).all():raise ValueError('Invalid measured Xsens slice')
        save_if_absent(path,lambda p:np.savez_compressed(p,timestamps=times,joints=joints))
        save_json_if_absent(sidecar,dict(source_url=source,hdf5_position_dataset='xsens-segments/position_cm/data',
            hdf5_timestamp_dataset='xsens-segments/position_cm/time_s',source_frame_range_half_open=[int(first),int(last)],
            source_epoch_range_half_open=[start,end],source_units='cm',export_units='m',
            coordinate_frame='Z-up right-handed (released HDF5 attribute)',source_attributes={k:str(v) for k,v in group.attrs.items()},
            right_hand_index=10,left_hand_index=14,sha256=digest(path)))
    meta=read_json(sidecar)
    if digest(path)!=meta['sha256']:raise ValueError('Existing Xsens hash mismatch')
    row['files']['motion']=str(path.relative_to(root));row['available_modalities'].append('xsens_3d_segments');row['provenance']['xsens']=meta


def fetch(root,dataset,limit=None):
    out=root/'outputs/scale100'/dataset;rows=read_json(out/'selection.json')
    validate_selection(root,dataset,rows)
    plan=read_json(out/'resource_plan.json')
    if digest(out/'selection.json')!=plan['selection_sha256']:raise ValueError('Plan/selection hash mismatch')
    old=old_rows(root,dataset);ready={r['sample_id']:r for r in old}
    manifest_path=out/'ready_manifest.json'
    if manifest_path.exists():
        ready.update({r['sample_id']:r for r in read_json(manifest_path)['samples']})
    for r in old:
        if ready[r['sample_id']]!=r:raise ValueError('Frozen pilot row changed')
    failures=read_json(out/'failures.json') if (out/'failures.json').exists() else []
    attempts=0
    with ExitStack() as stack:
        context={'stack':stack}
        for item in rows:
            if item['sample_id'] in ready:continue
            if limit is not None and attempts>=limit:break
            attempts+=1
            try:
                item=dict(item,dataset=dataset)
                row=acquire_one(root,dataset,item,context)
                row['provenance']['selection_manifest']=str((out/'selection.json').relative_to(root))
                row['provenance']['selection_sha256']=plan['selection_sha256']
                ready[row['sample_id']]=row
                print(dataset,item['sample_id'],'verified',len(ready),flush=True)
            except Exception as exc:
                failure=dict(sample_id=item['sample_id'],type=type(exc).__name__,message=str(exc)[:600],time_utc=datetime.now(timezone.utc).isoformat())
                failures.append(failure);write(out/'failures.json',failures)
                print(dataset,item['sample_id'],'FAILED',type(exc).__name__,flush=True)
            samples=[ready[r['sample_id']] for r in rows if r['sample_id'] in ready]
            value=dict(dataset=frozen(root,dataset)['dataset'],status='downloaded_verified' if len(samples)==100 else 'acquisition_in_progress',
                sample_limit=100,pilot_phase='expanded_100',samples=samples,indexed_count=len(samples),
                frozen_manifest_sha256=plan['frozen_manifest_sha256'],selection_sha256=plan['selection_sha256'],
                access_notes=['Frozen pilot10 rows preserved unchanged. New rows validated by full ffmpeg decode.',
                    'Original labels and original subject IDs retained; explicit persona only from verified subject-linked survey rows.',
                    'Selection is a small local research sample, not a representative population or train/test benchmark.',
                    'Dataset license/terms apply; raw media and derived restricted data remain private.'])
            write(manifest_path,value)
            if context.get('remote') is not None:
                write(out/'latest_range_transfer.json',dict(bytes=context['remote'].transferred,ranges=context['remote'].ranges))
        samples=list(ready.values())
        write(out/'acquisition_summary.json',dict(verified_count=len(samples),target=100,
            users=dict(Counter(r['user_id'] for r in samples)),retained_video_bytes=sum((root/r['files']['video']).stat().st_size for r in samples),
            failure_attempts=len(failures),current_missing=[r['sample_id'] for r in rows if r['sample_id'] not in ready],gpu_used=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['plan','fetch'])
    parser.add_argument('dataset',choices=DATASETS);parser.add_argument('--limit',type=int);parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args()
    if args.command=='plan':plan(args.root,args.dataset)
    else:fetch(args.root,args.dataset,args.limit)


if __name__=='__main__':main()
