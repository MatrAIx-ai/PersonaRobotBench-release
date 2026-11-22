#!/usr/bin/env python3
"""Compare background revisions while requiring exactly the same robot motion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from compare_actionsense_repair import Reader,artifact,probe


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--before-evidence',type=Path,required=True)
    p.add_argument('--after-evidence',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--before-label',default='Before: coarse exclusion / background holes')
    p.add_argument('--after-label',default='After: tighter mask / independent observed table')
    p.add_argument('--completion-comparison',action='store_true',
                   help='Require an explicit completion evidence binding and label added surfaces as hypotheses')
    a=p.parse_args()
    reports=[json.loads(path.read_text()) for path in (a.before_evidence,a.after_evidence)]
    for r in reports:
        if r['status']!='PASS_PENDING_VISUAL_INSPECTION' or not r['full_source_sequence_rendered']:
            raise ValueError('Need complete successful renders and a separate visual review')
        if artifact(r['video'])['sha256']!=r['video_sha256']:
            raise ValueError('Render video changed')
    before,after=reports
    if a.completion_comparison:
        if before.get('completion_evidence') or not after.get('completion_evidence'):
            raise ValueError('Completion comparison needs an observed-only baseline and bound inferred completion')
        if before['geometry_evidence_sha256']!=after['geometry_evidence_sha256']:
            raise ValueError('Completion must preserve the exact observed geometry export')
    for key in ('dataset','sample_id','user_id','semantic_action','source_frames','source_fps',
                'rendered_source_offsets','source_frame_indices','humanoid_retarget_evidence',
                'camera_intrinsics','camera_pose_xyzw'):
        if before[key]!=after[key]:raise ValueError('Background comparison changes '+key)
    if not before['humanoid_retarget_evidence']:
        raise ValueError('Require a shared verified robot-motion binding')
    count=before['source_frames'];fps=before['source_fps']
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    refs={'before_evidence':artifact(a.before_evidence),'after_evidence':artifact(a.after_evidence),
          'before_video':artifact(before['video']),'after_video':artifact(after['video'])}
    report={'status':'RUNNING','inputs':refs,'sample_id':before['sample_id'],'user_id':before['user_id'],
            'frames':count,'fps':fps,'robot_motion_unchanged':True,'camera_unchanged':True,
            'scope':'Background/object revision comparison; no new motion or physics-success inference.',
            'completion_comparison':a.completion_comparison,
            'panel_labels':[a.before_label,a.after_label]}
    readers=[];encoder=None
    try:
        readers=[Reader(r['video']) for r in reports]
        if any(int(r.info['nb_read_frames'])!=count or (r.width,r.height)!=(960,720) for r in readers):
            raise ValueError('Videos must retain all source frames and reviewed source viewport')
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',21)
        small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
        video=out/'background_before_after.mp4'
        encoder=subprocess.Popen(['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24',
            '-s','1440x610','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-threads','4',
            '-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
        for i in range(count):
            image=Image.new('RGB',(1440,610),'#14202b');draw=ImageDraw.Draw(image)
            for column,label in enumerate([a.before_label,a.after_label]):
                frame=readers[column].at(i).resize((720,540),Image.Resampling.LANCZOS)
                image.paste(frame,(column*720,36));draw.text((column*720+12,7),label,font=font,fill='white')
            scope='Filled surfaces are hypotheses, NOT recovered ground truth' if a.completion_comparison else 'hidden surfaces remain unknown'
            draw.text((12,584),f'{before["sample_id"]} | same motion / camera / {fps:g} fps | frame {i}/{count-1} | {scope}',font=small,fill='#dce6f0')
            encoder.stdin.write(np.asarray(image).tobytes())
            if i in {0,count//2,count-1}:image.save(out/f'comparison_frame{i:06d}.png')
        encoder.stdin.close()
        if encoder.wait(timeout=45):raise RuntimeError('Comparison encode failed')
        encoder=None
        for reader in readers:reader.close()
        readers=[]
        for ref in refs.values():
            if artifact(ref['path'])!=ref:raise RuntimeError('Input changed during comparison')
        info=probe(video)
        if int(info['nb_read_frames'])!=count:raise RuntimeError('Incomplete output decode')
        report.update(status='PASS_FULL_DECODE_PENDING_VISUAL_REVIEW',video=artifact(video),output_probe=info)
    except Exception as exc:
        report.update(status='FAIL',error=str(exc));raise
    finally:
        for reader in readers:
            reader.process.terminate();reader.process.wait(timeout=10)
        if encoder:
            encoder.terminate();encoder.wait(timeout=10)
        (out/'comparison_evidence.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
