#!/usr/bin/env python3
"""Acquire ten AUTSL RGB clips using bounded reads, preserving existing assets.

Existing metadata, media and acquisition provenance are validated and reused.
No archive requests occur on a complete cached rerun. Importing is side-effect free.
Requires requests and system ffmpeg/ffprobe; no bulk archive is downloaded.
"""
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import zipfile
import zlib

if __package__:
    from .fetch_actionsense_pilot import (digest, download_if_absent, nonempty_file, read_json,
        save_if_absent, save_json_if_absent, save_selection, selection_rows, verify_video)
else:
    from fetch_actionsense_pilot import (digest, download_if_absent, nonempty_file, read_json,
        save_if_absent, save_json_if_absent, save_selection, selection_rows, verify_video)

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://data.chalearnlap.cvc.uab.cat/AuTSL/data/train/train_set_vfbha39.zip.'
LABEL_URL = 'https://data.chalearnlap.cvc.uab.cat/AuTSL/data/train/train_labels.csv'
GLOSS_URL = 'https://data.chalearnlap.cvc.uab.cat/AuTSL/data/SignList_ClassId_TR_EN.csv'


class MultiHTTP(io.RawIOBase):
    """Read public multipart ZIP byte ranges without retaining/downloading full parts."""
    def __init__(self):
        self.pos = 0
        self.part_size = 1048576000
        self.size = 17 * self.part_size + 688988403
        self.transferred = 0
        self.ranges = []

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        position = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        if whence not in (0, 1, 2) or position < 0:
            raise ValueError('Invalid archive seek')
        self.pos = position
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        import requests
        if n < 0:
            n = self.size - self.pos
        # The central directory is about 7 MB; members are short signing videos.
        if n > 32 * 1024 * 1024:
            raise ValueError('Refusing an unexpectedly large archive read')
        chunks = []
        while n > 0 and self.pos < self.size:
            part, offset = self.pos // self.part_size + 1, self.pos % self.part_size
            length = min(n, self.part_size - offset, self.size - self.pos)
            url = BASE + f'{part:03}'
            with requests.get(url, headers={'Range': f'bytes={offset}-{offset + length - 1}'},
                              timeout=30, stream=True) as response:
                response.raise_for_status()
                # Check before consuming response bytes, so ignored Range cannot download a GB part.
                if response.status_code != 206:
                    raise ValueError(f'Server ignored byte-range request: {url}')
                expected_range = f'bytes {offset}-{offset + length - 1}/'
                if not response.headers.get('Content-Range', '').startswith(expected_range):
                    raise ValueError(f'Unexpected Content-Range: {url}')
                body = bytearray()
                for chunk in response.iter_content(65536):
                    if len(body) + len(chunk) > length:
                        raise ValueError(f'Archive range response exceeded request: {url}')
                    body.extend(chunk)
                if len(body) != length:
                    raise ValueError(f'Truncated archive range: {url}')
            chunks.append(bytes(body))
            self.transferred += length
            self.ranges.append({'url': url, 'start': offset, 'end': offset + length - 1})
            self.pos += length
            n -= length
        return b''.join(chunks)


def validate_labels(path):
    nonempty_file(path)
    with path.open(newline='') as source:
        rows = list(csv.reader(source))
    if not rows or any(len(row) != 2 or not row[0].startswith('signer') or not row[1].isdigit() for row in rows):
        raise ValueError(f'Invalid AUTSL label CSV; preserved: {path}')


def validate_glosses(path):
    nonempty_file(path)
    with path.open(newline='') as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ['ClassId', 'TR', 'EN']:
            raise ValueError(f'Invalid AUTSL class CSV; preserved: {path}')
        rows = list(reader)
    if not rows or any(not row['ClassId'].isdigit() or not row['EN'] for row in rows):
        raise ValueError(f'Incomplete AUTSL class CSV; preserved: {path}')


def main(root=ROOT):
    root = Path(root).resolve()
    raw, output = root / 'data/raw/autsl', root / 'data/pilot/autsl'
    raw.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    download_if_absent(raw / 'train_labels.csv', LABEL_URL, validate_labels)
    download_if_absent(raw / 'SignList_ClassId_TR_EN.csv', GLOSS_URL, validate_glosses)
    with (raw / 'train_labels.csv').open(newline='') as source:
        labels = dict(csv.reader(source))
    with (raw / 'SignList_ClassId_TR_EN.csv').open(newline='') as source:
        glosses = {row['ClassId']: row for row in csv.DictReader(source)}
    previous = selection_rows(raw / 'selected_clips.json')
    selected = []
    remote = archive = None
    with ExitStack() as resources:
        for signer in ('signer0', 'signer2'):
            for gloss in ('0', '1', '2', '3', '4'):
                name = next(k for k, v in labels.items() if k.startswith(signer + '_') and v == gloss)
                path = output / (name + '_color.mp4')
                old = previous.get(name)
                if old:
                    provenance = old['provenance']
                    if (old['user_id'] != signer or old['action'] != glosses[gloss]['EN'] or
                            provenance['class_id'] != int(gloss) or provenance['source_url'] != BASE + '001' or
                            not provenance['archive_member'].endswith(name + '_color.mp4')):
                        raise ValueError(f'Selection conflicts with original provenance: {name}')
                    if not path.exists():
                        raise ValueError(f'Previously indexed video is missing: {path}; explicit recovery required')
                    verify_video(path, provenance['sha256'])
                    if f'{zlib.crc32(path.read_bytes()):08x}' != provenance['archive_index_crc32']:
                        raise ValueError(f'Archive CRC mismatch; existing file preserved: {path}')
                    row = old  # Do not relabel or replace original acquisition provenance.
                else:
                    if path.exists() or path.is_symlink():
                        raise ValueError(f'Existing video lacks acquisition provenance: {path}; preserved')
                    if archive is None:
                        remote = resources.enter_context(MultiHTTP())
                        archive = resources.enter_context(zipfile.ZipFile(remote))
                        save_json_if_absent(raw / 'zip_index_summary.json', {
                            'count': len(archive.infolist()),
                            'first_entries': [x.filename for x in archive.infolist()[:30]],
                            'transfer_bytes': remote.transferred})
                    info = next(x for x in archive.infolist() if x.filename.endswith(name + '_color.mp4'))
                    if info.file_size > 32 * 1024 * 1024:
                        raise ValueError(f'Refusing unexpectedly large pilot member: {info.filename}')
                    range_start = len(remote.ranges)
                    save_if_absent(path, lambda temp: temp.write_bytes(archive.read(info, pwd=b'MdG3z6Eh1t')), verify_video)
                    probe = verify_video(path)
                    row = {'sample_id': name, 'user_id': signer, 'action': glosses[gloss]['EN'],
                        'source_file': str(path.relative_to(root)), 'start_time': 0,
                        'end_time': float(probe['format']['duration']), 'available_modalities': ['rgb'],
                        'available_user_metadata': [], 'media_status': 'media_verified', 'provenance': {
                            'source_url': BASE + '001', 'archive_member': info.filename,
                            'class_id': int(gloss), 'turkish_gloss': glosses[gloss]['TR'],
                            'label_source_url': LABEL_URL, 'gloss_source_url': GLOSS_URL,
                            'archive_index_crc32': f'{info.CRC:08x}', 'sha256': digest(path),
                            'ffprobe': probe, 'full_decode_check': 'PASS',
                            'selection': 'First example for each of class IDs 0-4 from signer0 and signer2; same signs across signers and multiple signs per signer',
                            'download_method': 'HTTP range reading of public multipart ZIP; only selected RGB members retained',
                            'archive_transfer_ranges': remote.ranges[range_start:],
                            'public_key_source': 'https://chalearnlap.cvc.uab.cat/dataset/40/data/66/description/',
                            'downloaded_at': datetime.now(timezone.utc).date().isoformat()}}
                    previous[name] = row
                    save_selection(raw / 'selected_clips.json', list(previous.values()))
                selected.append(row)
                print(f'{name}: verified, existing media preserved', flush=True)
        if remote is not None:
            save_json_if_absent(raw / 'download_ranges.json', {
                'transferred_bytes': remote.transferred, 'ranges': remote.ranges})
    if len(selected) != 10 or set(previous) - {r['sample_id'] for r in selected}:
        raise ValueError('Cached selection conflicts with the fixed ten-sample pilot')
    save_selection(raw / 'selected_clips.json', selected)


if __name__ == '__main__':
    main()
