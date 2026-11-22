#!/usr/bin/env python3
"""CPU-only H.264 browser previews; preserve original AUTSL files and manifests."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from fetch_actionsense_pilot import digest, read_json, save_if_absent, save_selection, verify_video

ROOT=Path(__file__).resolve().parents[1]


def video_timing(path):
    run=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=codec_name,width,height,time_base,avg_frame_rate,r_frame_rate,start_time,duration,nb_frames:frame=best_effort_timestamp_time,pkt_duration_time',
        '-show_frames','-of','json',str(path)],capture_output=True,text=True,check=True,timeout=30)
    data=json.loads(run.stdout);stream=data['streams'][0];frames=data['frames']
    pts=[float(f['best_effort_timestamp_time']) for f in frames]
    if not pts or any(b<=a for a,b in zip(pts,pts[1:])):raise ValueError('Missing or nonmonotonic actual presentation timestamps')
    return dict(codec=stream['codec_name'],width=int(stream['width']),height=int(stream['height']),
        frame_count=len(frames),time_base=stream['time_base'],avg_frame_rate=stream['avg_frame_rate'],
        r_frame_rate=stream['r_frame_rate'],start_time=stream.get('start_time'),duration=stream.get('duration'),
        actual_pts_seconds=pts,actual_frame_duration_seconds=[float(f['pkt_duration_time']) if 'pkt_duration_time' in f else None for f in frames])


def build(root,manifest,output):
    cohort=read_json(manifest)
    if len(cohort['samples'])!=100:raise ValueError('Expected verified AUTSL100 cohort')
    summary_path=output/'summary.json';existing={}
    if summary_path.exists():existing={r['sample_id']:r for r in read_json(summary_path)['samples']}
    samples=[]
    for row in cohort['samples']:
        sid=row['sample_id'];source=root/row['files']['video'];source_hash=digest(source)
        expected=row['provenance'].get('video_sha256',row['provenance'].get('sha256'))
        if expected!=source_hash:raise ValueError('Source hash differs from verified acquisition manifest')
        output_video=output/(sid+'.mp4')
        if sid in existing:
            cached=existing[sid]
            if cached['source_sha256']!=source_hash or digest(output_video)!=cached['video_sha256']:
                raise ValueError('Cached browser preview source/output hash mismatch')
            samples.append(cached)
        else:
            before=video_timing(source)
            def produce(temp):
                subprocess.run(['ffmpeg','-nostdin','-v','error','-copyts','-i',str(source),'-map','0:v:0',
                    '-an','-vsync','0','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p',
                    '-threads','2','-movflags','+faststart','-n',str(temp)],capture_output=True,text=True,check=True,timeout=90)
            save_if_absent(output_video,produce,verify_video)
            after=video_timing(output_video)
            if (before['frame_count'],before['width'],before['height'])!=(after['frame_count'],after['width'],after['height']):
                raise ValueError('Preview changed actual frame count or dimensions')
            pts_error=max(abs(a-b) for a,b in zip(before['actual_pts_seconds'],after['actual_pts_seconds']))
            if pts_error>.0001:raise ValueError('Preview changed presentation timing beyond 0.1 milliseconds')
            if after['codec']!='h264':raise ValueError('Preview codec must be H.264')
            if digest(source)!=source_hash:raise ValueError('Original source changed during preview generation')
            samples.append(dict(sample_id=sid,user_id=row['user_id'],action=row['action'],
                source_video=str(source.relative_to(root)),source_sha256=source_hash,
                video=str(output_video.relative_to(root)),video_sha256=digest(output_video),
                source_timing=before,output_timing=after,max_absolute_pts_error_seconds=pts_error,
                frame_count=after['frame_count'],width=after['width'],height=after['height'],
                bytes=output_video.stat().st_size,full_decode_check='PASS',source_unchanged=True))
        save_selection(summary_path,dict(dataset='AUTSL',status='verified' if len(samples)==100 else 'in_progress',
            source_manifest=str(manifest.relative_to(root)),source_manifest_sha256=digest(manifest),
            sample_count=len(samples),samples=samples,gpu_used=False,
            transformation='CPU H.264/libx264 CRF20 yuv420p; threads2; copyts; vsync0; original dimensions; audio omitted; no inferred FPS or interpolation',
            timing_note='actual_pts_seconds measured independently from each decoded source/output frame; retained frame rate is not a claim about camera capture timing',
            updated_at=datetime.now(timezone.utc).isoformat()))
        print(sid,'browser_verified',len(samples),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--manifest',type=Path,default=Path('outputs/scale100/autsl/ready_manifest.json'))
    parser.add_argument('--output',type=Path,default=Path('data/processed/autsl/browser100'))
    args=parser.parse_args();root=args.root.resolve()
    # Keep the portable repository spelling when data/ is a private staging symlink.
    build(root,root/args.manifest,root/args.output)


if __name__=='__main__':main()
