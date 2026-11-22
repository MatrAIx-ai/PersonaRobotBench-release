#!/usr/bin/env python3
"""Extract a bounded, native-time ActionSense hand/body sensor interval.

No model inference, resampling, pose repair, or camera/world alignment is applied.
HTTP requests must return byte ranges; a hard cumulative transfer cap prevents a
server that ignores ranges from downloading an entire recording.
"""
from __future__ import annotations

import argparse
import ast
from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STREAMS = {
    'segment_positions_cm': 'xsens-segments/position_cm',
    'segment_orientations_wxyz': 'xsens-segments/orientation_quaternion',
    'joint_angles_xzy_deg': 'xsens-joints/rotation_xzy_deg',
    'joint_angles_zxy_deg': 'xsens-joints/rotation_zxy_deg',
    'body_velocity_cm_s': 'xsens-segments/velocity_cm_s',
    'body_angular_velocity_deg_s': 'xsens-segments/angular_velocity_deg_s',
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


class RangeReader(io.RawIOBase):
    """Small seekable HTTP reader with exact range validation and byte budget."""
    def __init__(self, url, max_bytes=64 * 1024**2, block_size=65536, session=None):
        import requests
        self.session = session or requests.Session()
        self.url, self.max_bytes, self.block_size = url, max_bytes, block_size
        self.position, self.size, self.transferred = 0, None, 0
        self.blocks, self.requests = OrderedDict(), []
        self.validators = None
        self._block(0)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        value = offset + (self.position if whence == 1 else self.size if whence == 2 else 0)
        if whence not in (0, 1, 2) or value < 0:
            raise ValueError('Invalid seek')
        self.position = value
        return value

    def _block(self, number):
        if number in self.blocks:
            self.blocks.move_to_end(number)
            return self.blocks[number]
        start = number * self.block_size
        end = start + self.block_size - 1
        if self.size is not None:
            end = min(end, self.size - 1)
        if self.transferred + end - start + 1 > self.max_bytes:
            raise RuntimeError('Bounded HTTP transfer budget exceeded')
        headers = {'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'}
        with self.session.get(self.url, headers=headers, stream=True, timeout=30) as r:
            if r.status_code != 206:
                raise RuntimeError(f'Server must honor ranges, got HTTP {r.status_code}; body not read')
            m = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', r.headers.get('Content-Range', ''))
            if not m or int(m[1]) != start or int(m[2]) != min(end, int(m[3])-1):
                raise RuntimeError('Invalid Content-Range')
            total = int(m[3])
            validators = {k: r.headers.get(k) for k in ('ETag', 'Last-Modified')}
            if self.size is not None and (total != self.size or validators != self.validators):
                raise RuntimeError('Remote source changed during extraction')
            self.size, self.validators = total, validators
            expected = int(m[2]) - start + 1
            data = r.raw.read(expected + 1)
            if len(data) != expected:
                raise RuntimeError('Unexpected range response length')
        self.transferred += len(data)
        self.requests.append({'start': start, 'end_inclusive': start+len(data)-1,
                              'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
        self.blocks[number] = data
        if len(self.blocks) > 256:
            self.blocks.popitem(last=False)
        return data

    def readinto(self, buffer):
        if self.position >= self.size:
            return 0
        n = min(len(buffer), self.size-self.position)
        copied = 0
        while copied < n:
            number, offset = divmod(self.position, self.block_size)
            block = self._block(number)
            take = min(n-copied, len(block)-offset)
            buffer[copied:copied+take] = block[offset:offset+take]
            self.position += take
            copied += take
        return n

    def close(self):
        self.session.close()
        super().close()


def lower_bound(dataset, value):
    """Binary search monotonically ordered released timestamps without full read."""
    lo, hi = 0, len(dataset)
    while lo < hi:
        mid = (lo+hi)//2
        if float(np.asarray(dataset[mid]).reshape(-1)[0]) < value:
            lo = mid+1
        else:
            hi = mid
    return lo


def nearest_alignment(native_times, target_times):
    native_times, target_times = np.asarray(native_times), np.asarray(target_times)
    if not np.isfinite(native_times).all() or np.any(np.diff(native_times) <= 0):
        raise ValueError('Native timestamps must be finite and strictly increasing')
    if target_times.min() < native_times[0] or target_times.max() > native_times[-1]:
        raise ValueError('Native interval does not bracket target frames')
    right = np.searchsorted(native_times, target_times).clip(1, len(native_times)-1)
    left = right-1
    nearest = np.where(target_times-native_times[left] <= native_times[right]-target_times, left, right)
    return nearest, native_times[nearest]-target_times


def segment_names(attrs, width):
    headings = attrs['Data headings']
    if isinstance(headings, str):
        headings = ast.literal_eval(headings)
    names = [str(x).rsplit(' (', 1)[0] for x in headings[::width]]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate segment names')
    return names


def json_attr(value):
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.ndarray):
        return [json_attr(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def hand_variation(positions_cm, orientations, names):
    """Numerical diagnostics in the released wrist frame, not accuracy labels."""
    from scipy.spatial.transform import Rotation
    if not (np.isfinite(positions_cm).all() and np.isfinite(orientations).all()):
        return {'status': 'INVALID_NONFINITE_INPUT'}
    output = {}
    for side in ('Left', 'Right'):
        wrist = names.index(side+' Hand')
        fingers = [i for i,n in enumerate(names) if n.startswith(side+' ') and i >= 23]
        q = orientations[:, wrist]
        norm = np.linalg.norm(q, axis=-1)
        if np.any(norm < 1e-8):
            output[side.lower()] = {'status': 'INVALID_ZERO_WRIST_QUATERNION'}
            continue
        r = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
        local = np.einsum('tji,tkj->tki', r,
                          (positions_cm[:, fingers]-positions_cm[:, wrist, None])/100.0)
        component_std = np.std(local, axis=0)
        output[side.lower()] = {
            'status': 'NUMERICAL_VARIATION_ONLY_NOT_GLOVE_ACCURACY',
            'segment_indices': fingers,
            'segment_names': [names[i] for i in fingers],
            'wrist_local_position_std_norm_m': np.linalg.norm(component_std, axis=-1).tolist(),
            'max_wrist_local_component_range_m': float(np.ptp(local, axis=0).max()),
            'max_adjacent_wrist_local_position_change_m': float(np.linalg.norm(np.diff(local, axis=0), axis=-1).max()),
        }
    return output


def extract(source_url, replay_npz, camera_timestamps, output, evidence_dir, sample_id,
            max_bytes=64*1024**2):
    import h5py
    output, evidence_dir = Path(output), Path(evidence_dir)
    if output.exists() or (evidence_dir/'extraction.json').exists():
        raise FileExistsError('Use a new output/evidence directory; existing evidence is preserved')
    replay_npz, camera_timestamps = Path(replay_npz), Path(camera_timestamps)
    with np.load(replay_npz, allow_pickle=False) as replay:
        epochs_ns = replay['source_epoch_ns'].copy()
        source_frames = replay['source_frame_indices'].copy()
        relative_times = replay['timestamps_seconds'].copy()
    camera = np.loadtxt(camera_timestamps, dtype=np.int64)
    released_epochs = camera[source_frames, 0]*10**9 + camera[source_frames, 1]
    if not np.array_equal(released_epochs, epochs_ns):
        raise ValueError('Replay frame epochs do not exactly match released C01 timestamps')
    targets = epochs_ns.astype(np.float64)/1e9
    if len(targets) != 176 or targets[-1]-targets[0] > 9:
        raise ValueError('This extractor is bounded to the selected 176-frame pilot')
    start, stop = targets[0]-.025, targets[-1]+.025
    arrays = {'target_camera_epoch_ns': epochs_ns, 'target_source_frame_indices': source_frames,
              'target_original_relative_times_s': relative_times}
    report = {'schema_version': 1, 'dataset': 'ActionSense', 'sample_id': sample_id,
              'user_id': 'S00', 'session': 'split2', 'action': 'Slice a cucumber',
              'created_utc': datetime.now(timezone.utc).isoformat(), 'source_url': source_url,
              'replay': {'path': str(replay_npz), 'sha256': sha256(replay_npz)},
              'camera_timestamps': {'path': str(camera_timestamps), 'sha256': sha256(camera_timestamps),
                  'camera': 'C01', 'matches_all_176_replay_epoch_ns_exactly': True},
              'target_epoch_range_s': targets[[0,-1]].tolist(),
              'requested_native_interval_s': [start,stop], 'streams': {},
              'limitations': [
                  'Released sensor estimates, not guaranteed motion ground truth. Official ActionSense warns early Manus gloves may be unreliable.',
                  'No per-sample tracking confidence/validity is invented; finite/nonzero checks are numerical diagnostics only.',
                  'Positions use the released Xsens Z-up right-handed frame, centimeters; quaternions are scalar-first wxyz.',
                  'Xsens-to-C01 spatial calibration is not established by matching timestamps. No camera/world transform is fabricated.',
                  '20 segments per hand include carpus and phalange origins, not a measured MediaPipe 21-point fingertip skeleton.',
                  'Native data and timestamps are preserved; target nearest indices/errors are diagnostic only, not resampled poses.',
                  'The official merger estimates system time using its configured postprocessing strategy. Epoch agreement is not proof of perfect hardware synchronization.',
              ], 'official_sources': [
                  'https://action-sense.csail.mit.edu/data.html',
                  'https://action-sense.csail.mit.edu/dataset_info.html',
                  'https://github.com/delpreto/ActionNet/blob/master/recording_data/sensor_streamers/XsensStreamer.py']}
    with RangeReader(source_url,max_bytes=max_bytes) as remote:
        with h5py.File(remote,'r') as h:
            for key,path in STREAMS.items():
                g = h[path]
                first,last = lower_bound(g['time_s'],start),lower_bound(g['time_s'],stop)
                if not 2 <= last-first <= 600:
                    raise ValueError(f'Unexpected interval length in {path}: {last-first}')
                data, times = g['data'][first:last],g['time_s'][first:last].reshape(-1)
                attrs = {a:json_attr(b) for a,b in g.attrs.items()}
                nearest,error = nearest_alignment(times,targets)
                arrays[key] = data
                arrays[key+'_epoch_s'] = times
                arrays[key+'_native_row_indices'] = np.arange(first,last,dtype=np.int64)
                arrays[key+'_target_nearest_index'] = nearest
                arrays[key+'_target_time_error_s'] = error
                for extra in ('xsens_sample_number','xsens_time_since_start_s'):
                    if extra in g:
                        arrays[key+'_'+extra] = g[extra][first:last]
                report['streams'][key] = {'hdf5_group':path,'source_rows_half_open':[first,last],
                    'source_shape':list(g['data'].shape),'retained_shape':list(data.shape),
                    'source_dtype':str(g['data'].dtype),'attributes':attrs,
                    'finite':bool(np.isfinite(data).all()),'sample_rate_hz':float(1/np.median(np.diff(times))),
                    'sample_rate_estimator':'inverse median timestamp difference; quantized timestamps can bias this',
                    'span_effective_sample_rate_hz':float((len(times)-1)/(times[-1]-times[0])),
                    'native_epoch_range_s':times[[0,-1]].tolist(),
                    'max_target_nearest_time_error_s':float(np.max(np.abs(error)))}
            names = segment_names(report['streams']['segment_positions_cm']['attributes'],3)
            qnames = segment_names(report['streams']['segment_orientations_wxyz']['attributes'],4)
            if names != qnames or len(names) != 63:
                raise ValueError('Unexpected original segment mapping')
            arrays['segment_names'] = np.asarray(names)
        report['http'] = {'remote_size_bytes':remote.size,'received_bytes':remote.transferred,
                          'range_requests':remote.requests,'validators':remote.validators,
                          'max_bytes':max_bytes,'full_recording_downloaded':False}
    tpos,tq = arrays['segment_positions_cm_epoch_s'],arrays['segment_orientations_wxyz_epoch_s']
    report['position_orientation_native_timestamps_equal'] = bool(np.array_equal(tpos,tq))
    if np.array_equal(tpos,tq):
        report['hand_diagnostics'] = hand_variation(arrays['segment_positions_cm'],arrays['segment_orientations_wxyz'],names)
    q = arrays['segment_orientations_wxyz']
    report['quaternion_norm_max_deviation'] = float(np.max(np.abs(np.linalg.norm(q,axis=-1)-1)))
    angles = arrays['joint_angles_xzy_deg'][:,22:,:]
    report['finger_joint_angle_component_range_deg'] = np.ptp(angles,axis=0).tolist()
    report['status'] = 'ACQUIRED_NATIVE_SENSOR_INTERVAL_RELIABILITY_UNVERIFIED'
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('xb') as f:
        np.savez_compressed(f,**arrays)
    report['output'] = {'path':str(output),'sha256':sha256(output),'bytes':output.stat().st_size,
                        'keys':{k:{'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in arrays.items()}}
    evidence_dir.mkdir(parents=True,exist_ok=True)
    (evidence_dir/'extraction.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay-npz',type=Path,default=ROOT/'data/v2d/rgb_first/S00_split2_label008/retarget_clip_run02/robot_hands.npz')
    p.add_argument('--camera-timestamps',type=Path,default=ROOT/'data/raw/actionsense/exocentric_timestamps/PG1_2022-06-07-18-10-57.txt')
    p.add_argument('--source-metadata',type=Path,default=ROOT/'data/pilot/actionsense/S00_split2_label008_xsens.json')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--evidence-dir',type=Path,required=True)
    args = p.parse_args()
    source = json.loads(args.source_metadata.read_text())['source_url']
    report = extract(source,args.replay_npz,args.camera_timestamps,args.output,args.evidence_dir,'S00_split2_label008')
    print(json.dumps({k:report[k] for k in ('status','output','hand_diagnostics','quaternion_norm_max_deviation')},indent=2))


if __name__ == '__main__':
    main()
