"""Decode every frame of hash-bound latest replays; never infer task success.

FFmpeg framehash output stays private. Public receipts contain scalar metadata,
tool fingerprints and hashes, not images or reconstructed source trajectories.
"""
import argparse
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def frame_sync_args(ffmpeg):
    """Select timestamp passthrough without requiring a recent FFmpeg build.

    FFmpeg 4.x exposes ``-vsync 0``; newer builds prefer the per-stream
    ``-fps_mode passthrough``. Both preserve decoded frames and timestamps.
    The existing exact frame-count/clock checks remain authoritative.
    """
    help_text = subprocess.check_output(
        [ffmpeg, '-hide_banner', '-h', 'full'], stderr=subprocess.STDOUT,
        timeout=30, text=True)
    options = {line.split()[0] for line in help_text.splitlines()
               if line.startswith('-') and line.split()}
    if '-fps_mode' in options:
        return ['-fps_mode', 'passthrough']
    if '-vsync' in options:
        return ['-vsync', '0']
    raise RuntimeError('FFmpeg lacks a supported frame timestamp passthrough option')


def decode_one(row,output,ffmpeg,ffprobe):
    selected=row['selected'];directory=Path(selected['directory'])
    video=directory/'measured_replay.mp4';render=directory/'render.json'
    before=sha(video)
    if before!=selected['video_sha256'] or sha(render)!=selected['render_json_sha256']:
        raise ValueError('Replay/video fingerprint changed')
    metadata=json.loads(subprocess.check_output([ffprobe,'-v','error','-show_streams','-show_format','-of','json',str(video)],timeout=60))
    streams=metadata['streams']
    if len(streams)!=1 or streams[0]['codec_type']!='video':raise ValueError('Expected exactly one video stream')
    stream=streams[0];expected=int(selected['frames']);fps=Fraction(str(selected['video_fps']))
    if Fraction(stream['avg_frame_rate'])!=fps or int(stream['nb_frames'])!=expected:
        raise ValueError('Container frame count/rate differs from bound render')
    sync_args=frame_sync_args(ffmpeg)
    command=[ffmpeg,'-nostdin','-v','error','-xerror','-err_detect','explode','-threads','1','-copyts','-i',str(video),
        '-map','0:v:0','-an',*sync_args,'-threads','1','-f','framehash','-hash','sha256','-']
    completed=subprocess.run(command,capture_output=True,timeout=300)
    private=output/('clip_'+str(row['id']));private.mkdir()
    (private/'decode.framehash.private.txt').write_bytes(completed.stdout)
    (private/'decode.stderr.private.txt').write_bytes(completed.stderr)
    if completed.returncode!=0 or completed.stderr:raise ValueError('FFmpeg full-frame decode failed; inspect private stderr')
    timebase=None;frames=[]
    for line in completed.stdout.decode('ascii').splitlines():
        if line.startswith('#tb 0:'):timebase=Fraction(line.split(':',1)[1].strip())
        if not line or line.startswith('#'):continue
        fields=[s.strip() for s in line.split(',')]
        if len(fields)!=6 or fields[0]!='0':raise ValueError('Unexpected decoded framehash row')
        dts,pts,duration,size=map(int,fields[1:5]);digest=fields[5]
        if duration<=0 or size<=0 or len(digest)!=64:raise ValueError('Invalid decoded frame metadata')
        frames.append((dts,pts,duration,size,digest))
    if not timebase or len(frames)!=expected:raise ValueError('Decoded frame count/timebase mismatch')
    for index,(_,pts,duration,_,_) in enumerate(frames):
        if pts*timebase!=Fraction(index,1)/fps or duration*timebase!=1/fps:
            raise ValueError('Decoded presentation timeline differs from render frame clock')
        if index and frames[index][0]<=frames[index-1][0]:raise ValueError('Non-monotonic decoded DTS')
    if abs(Fraction(stream['duration'])-Fraction(expected,1)/fps)>Fraction(1,100000):
        raise ValueError('Video duration differs from complete frame clock')
    if sha(video)!=before or sha(render)!=selected['render_json_sha256']:raise ValueError('Replay changed during audit')
    return {'id':row['id'],'status':'COMPLETE_DECODE_AND_VIDEO_CLOCK_PASS','video_sha256':before,
        'render_json_sha256':selected['render_json_sha256'],'episode_sha256':row['episode_sha256'],
        'decoded_frames':len(frames),'video_fps':str(fps),'width':stream['width'],'height':stream['height'],
        'codec':stream['codec_name'],'pixel_format':stream['pix_fmt'],'duration_s':float(Fraction(expected,1)/fps),
        'frame_sync_args':sync_args,
        'first_pts_s':float(frames[0][1]*timebase),'last_pts_s':float(frames[-1][1]*timebase),
        'duplicate_adjacent_decoded_frames':sum(a[-1]==b[-1] for a,b in zip(frames,frames[1:])),
        'complete_framehash_sha256':sha(private/'decode.framehash.private.txt'),
        'complete_decode_stderr_sha256':sha(private/'decode.stderr.private.txt'),
        'render_and_video_unchanged':True,'task_score_changed':False,'visual_semantics_verified':False}


def audit(inventory,output):
    inventory=Path(inventory);output=Path(output)
    if output.exists():raise FileExistsError('Fresh decode audit output required')
    before=sha(inventory);data=json.loads(inventory.read_text());rows=data['rows']
    ids=[r['id'] for r in rows]
    if len(ids)!=len(set(ids)) or len(ids)!=data['latest_actual_ids'] or data['latest_matching_local_video_ids']!=len(ids):
        raise ValueError('Incomplete or duplicated latest replay inventory')
    ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe')
    if not ffmpeg or not ffprobe:raise RuntimeError('Installed FFmpeg and ffprobe required')
    output.mkdir(mode=0o700,parents=True);results=[]
    for row in rows:
        try:record=decode_one(row,output,ffmpeg,ffprobe)
        except Exception as error:record={'id':row['id'],'status':'DECODE_AUDIT_FAILED','error':str(error)}
        results.append(record)
        (output/('clip_'+str(row['id'])+'.json')).write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps({'id':row['id'],'status':record['status']}),flush=True)
    if sha(inventory)!=before:raise ValueError('Inventory changed during audit')
    summary={'schema':'b07_latest_replay_full_decode.v1','utc':datetime.now(timezone.utc).isoformat(),
        'inventory_sha256':before,'auditor_sha256':sha(__file__),'ffmpeg_sha256':sha(ffmpeg),'ffprobe_sha256':sha(ffprobe),
        'ids':len(ids),'passed':sum(r['status']=='COMPLETE_DECODE_AND_VIDEO_CLOCK_PASS' for r in results),
        'decoded_frames':sum(r.get('decoded_frames',0) for r in results),'records':results,
        'scope':'Every decoded frame, complete video PTS/DTS/duration and matching frozen render metadata. No human visual review, task/persona or physical acceptance inferred.',
        'new_model_calls':0,'new_physics_steps':0,'source_motion_modified':False,'task_scores_changed':False}
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();result=audit(args.inventory,args.output);print(json.dumps({k:v for k,v in result.items() if k!='records'}))
    raise SystemExit(0 if result['passed']==result['ids'] else 1)
