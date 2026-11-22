#!/usr/bin/env python3
"""Render V2D MANO predictions with exact source-frame-preserving encoding.

The upstream renderer's geometry is unchanged. Only its image-sequence FFmpeg
invocation is corrected from input -r to rational -framerate with passthrough.
"""
import argparse
from datetime import datetime, timezone
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess

from rgb_first_body import ROOT, sha256
os.environ.setdefault('PYOPENGL_PLATFORM','egl')


def run(args):
    from v2d.wilor.lib import render_hands_video as renderer
    source,hands,output=map(lambda p:p.resolve(),(args.source,args.hands,args.output))
    if output.exists(): raise FileExistsError('Existing render attempt preserved')
    descriptor=json.loads((source/'selected_cameras_1.json').read_text()); view=descriptor['views'][0]
    report=json.loads((hands/'result.json').read_text())
    if report['source_descriptor_sha256'] != sha256(source/'selected_cameras_1.json'):
        raise ValueError('Inference source descriptor changed')
    for frame in report['frames']:
        if sha256(frame['record_file'])!=frame['record_sha256']: raise ValueError('A MANO record changed')
    rate=Fraction(view['source_probe']['r_frame_rate'])
    original_run=subprocess.run; encoding=[]

    def encode(argv,*pos,**kwargs):
        command=list(argv)
        if command and command[0]=='ffmpeg' and Path(command[-1]).resolve()==output:
            input_rate=command.index('-r')
            if input_rate>command.index('-i'): raise ValueError('Unexpected upstream FFmpeg command')
            command[input_rate:input_rate+2]=['-framerate',str(rate)]
            command[-1:-1]=['-vsync','0','-video_track_timescale',
                             str(Fraction(view['source_probe']['time_base']).denominator)]
            encoding.append(command)
        return original_run(command,*pos,**kwargs)

    renderer.subprocess.run=encode
    try:
        renderer.render_hands_video(str(source/'frames'),str(hands/'wilor_raw'),
            str(ROOT/'data/raw/licensed_models/mano_v1_2'),str(output),fps=float(rate))
    finally:
        renderer.subprocess.run=original_run
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=time_base,r_frame_rate','-show_entries','frame=best_effort_timestamp',
        '-of','json',str(output)]))
    ticks=Fraction(probe['streams'][0]['time_base'])
    times=[Fraction(int(row['best_effort_timestamp']))*ticks for row in probe['frames']]
    expected=[Fraction(frame['source_pts'])*Fraction(view['source_probe']['time_base']) for frame in report['frames']]
    if len(times)!=report['frame_count'] or times!=expected:
        raise ValueError('Rendered frame count or presentation times differ from source')
    result={'status':'PASS_EXACT_FRAME_CLOCK_RENDER_ONLY','created_utc':datetime.now(timezone.utc).isoformat(),
            'sample_id':descriptor['sample_id'],'user_id':descriptor['user_id'],'action':descriptor['action'],
            'source_descriptor_sha256':sha256(source/'selected_cameras_1.json'),
            'hand_inference_report_sha256':sha256(hands/'result.json'),
            'video_sha256':sha256(output),'source_frame_count':len(expected),'rendered_frame_count':len(times),
            'frame_pts_exact':True,'source_fps_rational':str(rate),'adapter_sha256':sha256(__file__),
            'upstream_renderer_sha256':sha256(renderer.__file__),'encoding_command':encoding,
            'claim_scope':'Projected model mesh overlay only, not robot replay or hand reconstruction accuracy',
            'missing_hand_frames_retained':report['frames_without_hand_detections']}
    output.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['encoding_command','missing_hand_frames_retained']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'data/v2d/epic_first/P01_11_0')
    p.add_argument('--hands',type=Path,default=ROOT/'data/v2d/epic_first/P01_11_0/hands_run01')
    p.add_argument('--output',type=Path,default=ROOT/'data/v2d/epic_first/P01_11_0/hands_run01/hands_overlay_run02.mp4')
    run(p.parse_args())
