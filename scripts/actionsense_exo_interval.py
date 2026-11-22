#!/usr/bin/env python3
"""Acquire one real C01 clip by released epoch coverage, never split-name guess.

An ephemeral loopback-only proxy requires upstream HTTP206 and caps application
bytes read across FFprobe/FFmpeg requests. It is closed when this job exits.
Only one short indexed interval is retained; no scene/motion inference is run.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import threading
import time
from urllib.parse import urlparse

import numpy as np
import requests
from actionsense_native_interval import ROOT, artifact, select_sample, checked
from actionsense_hand_sensor import nearest_alignment, sha256


def timestamp_matrix(path):
    a=np.loadtxt(path,dtype=np.int64)
    if (a.ndim!=2 or a.shape[1]!=2 or len(a)<2 or np.any(a[:,1]<0) or np.any(a[:,1]>=10**9)):
        raise ValueError('Require released seconds+nanoseconds camera timestamps')
    ns=a[:,0]*10**9+a[:,1]
    if np.any(np.diff(ns)<=0):raise ValueError('Camera epoch clock is nonmonotonic')
    return a,ns


def choose_coverage(candidates,start,stop):
    matches=[]
    for item in candidates:
        a,ns=timestamp_matrix(item['timestamps_file']);times=ns.astype(float)/1e9
        if times[0]<=start and times[-1]>=stop:
            first,last=np.searchsorted(times,[start,stop])
            if 0<=first<last<=len(a):matches.append((item,a,ns,int(first),int(last)))
    if len(matches)!=1:raise ValueError(f'Need one real C01 recording covering epoch interval, got {len(matches)}')
    return matches[0]


def discover_timestamps(row,index_path,cache,max_bytes=8*1024**2):
    text=Path(index_path).read_text();uid=row['user_id']
    urls=sorted(set(re.findall(r'https://data\.csail\.mit\.edu/ActionNet/external_data/[^"<> ]+_experiment_'+re.escape(uid)+r'/PG1_[^"<> ]+\.avi',text)))
    if not 1<=len(urls)<=8:raise ValueError('Unexpected number of official C01 source recordings')
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True);items=[]
    for url in urls:
        timestamp_url=url[:-4]+'.txt'
        if timestamp_url not in text:raise ValueError('Paired timestamp URL absent from official index')
        name=Path(urlparse(timestamp_url).path).name
        old=ROOT/'data/raw/actionsense/exocentric_timestamps'/name
        target=old if old.is_file() else cache/name
        received=0
        if not target.exists():
            part=target.with_suffix('.partial')
            if part.exists():raise FileExistsError(f'Previous partial timestamp preserved: {part}')
            with requests.get(timestamp_url,stream=True,timeout=30,headers={'Accept-Encoding':'identity'}) as response:
                if response.status_code!=200:raise RuntimeError(f'Timestamp HTTP{response.status_code}')
                length=int(response.headers.get('Content-Length','0'))
                if length>max_bytes:raise RuntimeError('Timestamp exceeds8MiB cap; body not read')
                with part.open('xb') as f:
                    for chunk in response.iter_content(65536):
                        received+=len(chunk)
                        if received>max_bytes:raise RuntimeError('Timestamp exceeds byte cap')
                        f.write(chunk)
            timestamp_matrix(part);part.rename(target)
        a,ns=timestamp_matrix(target)
        items.append({'video_url':url,'timestamps_url':timestamp_url,'timestamps_file':str(target.resolve()),
            'timestamps_sha256':sha256(target),'frame_count':len(a),'source_first_epoch_ns':int(ns[0]),
            'source_last_epoch_ns':int(ns[-1]),'downloaded_this_run_bytes':received})
    return items


def valid_upstream_range(headers,start,total_before=None,validators_before=None):
    m=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',headers.get('Content-Range',''))
    if not m or int(m[1])!=start or int(m[2])<start:raise RuntimeError('Bad upstream range')
    total=int(m[3]);validators={k:headers.get(k) for k in ('ETag','Last-Modified')}
    if total_before is not None and (total!=total_before or validators!=validators_before):
        raise RuntimeError('Upstream video changed during clip acquisition')
    return total,validators


@contextmanager
def bounded_video_proxy(url,max_bytes,*,range_chunk_bytes=None):
    if range_chunk_bytes is not None and range_chunk_bytes < 65536:
        raise ValueError('Range chunk must be at least 64KiB')
    state={'upstream_url':url,'read_bytes':0,'max_read_bytes':max_bytes,'requests':[],
           'upstream_total_bytes':None,'validators':None,'errors':[],
           'scope':'Application bytes read; OS/network buffering is not an exact wire-byte meter. No complete source retained.'}
    lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args):pass
        def do_GET(self):
            if self.path!='/video.avi':self.send_error(404);return
            request_range=self.headers.get('Range','bytes=0-')
            match=re.fullmatch(r'bytes=(\d+)-(\d*)',request_range)
            if not match:self.send_error(416);return
            start=int(match[1]);row={'range':request_range,'read_bytes':0,'client_closed':False}
            if range_chunk_bytes is not None and not match[2]:
                # Some archive servers fail open-ended AVI index seeks. Use a
                # bounded upstream range; Content-Range retains the full size.
                request_range=f'bytes={start}-{start+range_chunk_bytes-1}'
                row['upstream_range']=request_range
            try:
                with requests.get(url,headers={'Range':request_range,'Accept-Encoding':'identity'},stream=True,timeout=30) as r:
                    if r.status_code!=206:raise RuntimeError(f'Video must honor Range; HTTP{r.status_code}; range={request_range}; body not read')
                    with lock:
                        total,validators=valid_upstream_range(r.headers,start,state['upstream_total_bytes'],state['validators'])
                        state['upstream_total_bytes']=total;state['validators']=validators;state['requests'].append(row)
                    self.send_response(206)
                    for header in ('Content-Range','Content-Length','Content-Type','Accept-Ranges'):
                        if header in r.headers:self.send_header(header,r.headers[header])
                    self.send_header('Connection','close');self.end_headers()
                    self.connection.settimeout(15)
                    while True:
                        with lock:
                            remaining=max_bytes-state['read_bytes']
                            if remaining<=0:raise RuntimeError('Cumulative video application-read budget exceeded')
                            # Reserve bytes under lock so concurrent seek requests cannot exceed the cap.
                            count=min(65536,remaining);state['read_bytes']+=count
                        chunk=r.raw.read(count)
                        with lock:state['read_bytes']-=count-len(chunk);row['read_bytes']+=len(chunk)
                        if not chunk:break
                        try:self.wfile.write(chunk)
                        except (BrokenPipeError,ConnectionResetError):row['client_closed']=True;break
            except (BrokenPipeError,ConnectionResetError):row['client_closed']=True
            except Exception as e:
                with lock:state['errors'].append(f'{type(e).__name__}: {e}')
            finally:self.close_connection=True
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:yield f'http://127.0.0.1:{server.server_port}/video.avi',state
    finally:
        server.shutdown();server.server_close();thread.join(timeout=3)
        state['server_closed']=True;state['bind_address']='127.0.0.1';state['cookie_or_auth_headers_recorded']=False


def acquire(manifest,sample_id,output,max_video_bytes=128*1024**2):
    started=time.perf_counter();output=Path(output).resolve()
    if output.exists():raise FileExistsError('Use a fresh exocentric attempt directory')
    row,meta,_,_,_,session=select_sample(manifest,sample_id)
    output.mkdir(parents=True)
    report={'status':'RUNNING','source_dataset':'ActionSense','dataset':'ActionSense','sample_id':sample_id,
        'user_id':row['user_id'],'action':row['action'],'session':session,'source_sample':row,
        'source_manifest':str(Path(manifest).resolve()),'source_manifest_sha256':sha256(manifest),
        'timestamp_clock':'unix_epoch','source_epoch_interval_half_open':meta['source_epoch_range_half_open'],
        'script':artifact(__file__),'views':[],'created_utc':datetime.now(timezone.utc).isoformat()}
    report_path=output/'input_evidence.json'
    try:
        index=ROOT/'data/raw/actionsense/index.html';report['official_index']=artifact(index)
        candidates=discover_timestamps(row,index,ROOT/'data/raw/actionsense/exocentric_timestamps100')
        report['recording_candidates']=candidates
        candidate,a,ns,first,last=choose_coverage(candidates,*meta['source_epoch_range_half_open'])
        report['recording_selection']='unique released C01 epoch coverage; not wearable split label'
        with bounded_video_proxy(candidate['video_url'],max_video_bytes) as (local_url,proxy):
            report['video_http']=proxy
            args=['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                  'stream=codec_name,width,height,nb_frames,avg_frame_rate,r_frame_rate,duration','-of','json',local_url]
            probe=json.loads(subprocess.check_output(args,timeout=60))['streams'][0]
            fps=Fraction(probe['avg_frame_rate'])
            if fps!=Fraction(probe['r_frame_rate']) or int(probe['nb_frames'])!=len(a):
                raise ValueError('Source is not validated CFR with one timestamp per frame')
            video=output/f'{sample_id}_C01.mp4'
            cmd=['ffmpeg','-nostdin','-v','error','-threads','2','-ss',f'{float(Fraction(first)/fps):.12f}',
                 '-i',local_url,'-frames:v',str(last-first),'-an','-vsync','0','-c:v','libx264','-threads','2',
                 '-crf','18','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart','-n',str(video)]
            report['clip_command_argv_redacted_loopback']=[('LOOPBACK_BOUND_VIDEO' if x==local_url else x) for x in cmd]
            subprocess.run(cmd,check=True,timeout=180)
        if proxy['errors']:raise RuntimeError(f'Bounded proxy errors: {proxy["errors"]}')
        subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(video),'-f','null','-'],check=True,timeout=60)
        decoded=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
            '-show_entries','stream=nb_read_frames,avg_frame_rate,width,height','-of','json',str(video)]))['streams'][0]
        if int(decoded['nb_read_frames'])!=last-first or Fraction(decoded['avg_frame_rate'])!=fps:
            raise ValueError('Derived clip frame count/FPS differs from selected source interval')
        selected=output/f'{sample_id}_C01_timestamps.npz';times=ns[first:last].astype(float)/1e9
        np.savez_compressed(selected,source_epoch_seconds=a[first:last,0],source_nanoseconds=a[first:last,1],
            source_frame_index=np.arange(first,last),relative_to_selected_interval_s=times-meta['source_epoch_range_half_open'][0])
        view={'camera_id':'C01','source_url':candidate['video_url'],'timestamps_url':candidate['timestamps_url'],
            'timestamps_file':candidate['timestamps_file'],'timestamps_sha256':candidate['timestamps_sha256'],
            'source_probe':probe,'source_frame_range_half_open':[first,last],
            'selected_first_epoch_ns':int(ns[first]),'selected_last_epoch_ns':int(ns[last-1]),
            'video_file':str(video),'video_sha256':sha256(video),'video_probe':decoded,
            'selected_timestamps_file':str(selected),'selected_timestamps_sha256':sha256(selected)}
        report['views']=[view]
        native_report=ROOT/'data/pilot/actionsense/native100'/sample_id/'attempt01/extraction.json'
        if native_report.exists():
            native=json.loads(native_report.read_text());npz=checked(native['output'])
            if any(native[k]!=row[k] for k in ('sample_id','user_id','action')):raise ValueError('Native identity mismatch')
            with np.load(npz,allow_pickle=False) as z:
                nearest,error=nearest_alignment(z['segment_positions_cm_epoch_s'],times)
            align=output/'camera_to_native_nearest.npz';np.savez_compressed(align,
                camera_source_frame_indices=np.arange(first,last),camera_epoch_ns=ns[first:last],
                native_position_array_nearest_indices=nearest,native_minus_camera_time_error_s=error)
            report['native_clock_alignment']={'native_extraction':artifact(native_report),'native_npz':artifact(npz),
                'mapping':artifact(align),'max_abs_nearest_time_error_s':float(np.max(np.abs(error))),
                'median_abs_nearest_time_error_s':float(np.median(np.abs(error))),
                'spatial_camera_to_xsens_alignment_established':False,'poses_resampled':False}
        report.update(status='PASS_PREPARED_EXACT_RELEASED_C01_INTERVAL',frame_count=last-first,source_fps=float(fps),
            full_local_clip_decoded=True,output_video_bytes=video.stat().st_size,elapsed_seconds=time.perf_counter()-started,
            limitations=['Native/exocentric split labels are independent; selected via actual epoch coverage.',
                'Time agreement does not establish spatial camera calibration or hardware synchronization accuracy.',
                'Frame index selection uses validated CFR source and accurate FFmpeg input seek; source pixels are H264 transcoded.',
                'No action/object reconstruction, camera transform, old knife attachment or scene reuse is applied.',
                'Only selected short video is retained; application-read cap is not an exact wire-byte meter.'])
        (output/'selected_cameras_1.json').write_text(json.dumps(report,indent=2)+'\n')
    except Exception as e:
        report.update(status='FAIL_INPUT_ACQUISITION',error=f'{type(e).__name__}: {e}',elapsed_seconds=time.perf_counter()-started)
        raise
    finally:report_path.write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=ROOT/'manifests/actionsense.json')
    p.add_argument('--sample',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=acquire(a.manifest,a.sample,a.output)
    print(json.dumps({k:r[k] for k in ('status','sample_id','frame_count','source_fps','output_video_bytes','elapsed_seconds','native_clock_alignment')},indent=2))


if __name__=='__main__':main()
