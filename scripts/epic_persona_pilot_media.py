"""Extract original EPIC frames for an explicit CPU-only evidence annotation.

No reconstruction, learned detector, model call, temporal retiming, or robot run.
Frame selection is fixed before visual annotation; source clips remain unchanged.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MEDIA_ROOT = Path('/home/haichao/code/PersonaRobotBench')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selected_indices(count, samples=9):
    if count < 1 or samples < 2:
        raise ValueError('Nonempty video and at least two samples required')
    return sorted({round(i * (count - 1) / (samples - 1)) for i in range(samples)})


def extract(ids, out, media_root=DEFAULT_MEDIA_ROOT):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    manifest_path=ROOT/'manifests/epic_kitchens.json'
    index_path=ROOT/'motion_player/index.json'
    sources={s['sample_id']:s for s in json.loads(manifest_path.read_text())['samples']}
    entries={e['number']:e for e in json.loads(index_path.read_text())['samples'] if e['dataset']=='epic_kitchens'}
    rows=[]
    for number in ids:
        entry=entries[number];source=sources[entry['sample_id']]
        path=Path(media_root)/source['files']['video']
        before=sha(path)
        if before!=source['provenance']['video_sha256']:
            raise ValueError('Original video hash mismatch: '+str(path))
        cap=cv2.VideoCapture(str(path));frames=[];timestamps=[]
        fps=cap.get(cv2.CAP_PROP_FPS)
        while True:
            ok,frame=cap.read()
            if not ok:break
            frames.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            timestamps.append(float(cap.get(cv2.CAP_PROP_POS_MSEC))/1000)
        cap.release()
        selected=selected_indices(len(frames));record=[]
        width,height=frames[0].shape[1],frames[0].shape[0]
        canvas=Image.new('RGB',(width*3,(height+30)*3+40),'white');draw=ImageDraw.Draw(canvas)
        draw.text((8,8),f'{number} / {source["sample_id"]} / {source["action"]} — original RGB, no mirror',fill='black')
        for cell,i in enumerate(selected):
            x=(cell%3)*width;y=40+(cell//3)*(height+30)
            canvas.paste(Image.fromarray(frames[i]),(x,y))
            text=f'frame {i}; local {timestamps[i]:.6f}s; source {source["start_time"]+timestamps[i]:.6f}s'
            draw.text((x+4,y+height+5),text,fill='black')
            record.append(dict(frame_index=i,decoder_local_timestamp_s=timestamps[i],source_time_s=source['start_time']+timestamps[i],rgb_sha256=hashlib.sha256(np.ascontiguousarray(frames[i]).tobytes()).hexdigest()))
        sheet=out/f'clip{number}_contact_sheet.png';canvas.save(sheet)
        if sha(path)!=before:raise ValueError('Original video changed during decode')
        rows.append(dict(clip_id=number,source_sample_id=source['sample_id'],user_id=source['user_id'],action=source['action'],source_video_id=source['source_video_id'],video_path=str(path),video_sha256=before,source_start_time=source['start_time'],source_end_time=source['end_time'],decoded_frames=len(frames),fps=fps,frame_size=[width,height],frame_selection='nine uniformly indexed original decoded frames including endpoints',selected_frames=record,contact_sheet=str(sheet.resolve()),contact_sheet_sha256=sha(sheet),annotation=None))
    result=dict(schema='epic_persona_pilot.media.v1',scope='CPU_ORIGINAL_RGB_EVIDENCE_ONLY',rows=rows,manifest_sha256=sha(manifest_path),index_sha256=sha(index_path),script_sha256=sha(__file__),models=0,simulations=0,replays=0,source_bytes_modified=False)
    (out/'media_receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--ids',type=int,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--media-root',type=Path,default=DEFAULT_MEDIA_ROOT);a=p.parse_args()
    print(json.dumps(extract(a.ids,a.out,a.media_root),indent=2))
