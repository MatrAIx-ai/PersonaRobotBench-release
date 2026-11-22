"""Create local real-video / authored-Isaac comparisons for the 48 B01 passes."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
from html import escape
import json
import math
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'outputs/claims/b01'
FPS = 30
WIDTH, HEIGHT = 1920, 864
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
BOLD = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'


def read(path):return json.loads(Path(path).read_text())
def write(path, data):Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):h.update(block)
    return h.hexdigest()


def require(value, message):
    if not value:raise ValueError(message)


def run(args, **kw):return subprocess.run(args, check=True, capture_output=True, **kw)


def probe(path, frames=False):
    args = ['ffprobe','-v','error','-select_streams','v:0']
    if frames:args += ['-show_frames']
    args += ['-show_entries','stream=codec_name,width,height,nb_frames,avg_frame_rate,duration:format=duration:frame=best_effort_timestamp_time',
             '-of','json',str(path)]
    raw = json.loads(run(args).stdout);stream=raw['streams'][0]
    result = dict(stream, duration_s=float(stream.get('duration',raw['format']['duration'])))
    if frames:
        times=[float(f['best_effort_timestamp_time']) for f in raw['frames']]
        require(len(times)>1 and all(b>a for a,b in zip(times,times[1:])), 'Invalid video clock: '+str(path))
        result.update(decoded_frames=len(times),first_pts_s=times[0],last_pts_s=times[-1])
    return result


def selected_rows(ledger):
    rows=ledger['rows'];numbers=[r['number'] for r in rows]
    require(len(numbers)==len(set(numbers)), 'Duplicate ledger IDs')
    selected=sorted([r for r in rows if r['task_success']=='PASS'],key=lambda r:r['number'])
    expected={140,145,195,199,*range(501,545)}
    require({r['number'] for r in selected}==expected, 'Expected exactly 48 original-criteria B01 passes')
    require(all(r.get('criteria_origin')=='ORIGINAL_SAMPLE_CONFIG' for r in selected), 'Proposed criteria cannot enter this comparison')
    return selected


def identity(row, sample, source, report):
    keys=['dataset','sample_id','action']
    require(all(row[k]==sample[k] for k in keys), 'Ledger/source index mismatch')
    # Dataset membership comes from the selected manifest file; its sample
    # records carry sample/action/user identity but do not repeat dataset.
    require(all(source[k]==sample[k] for k in ['sample_id','action']) and source['user_id']==sample['user_id'], 'Dataset manifest identity mismatch')
    require(report.get('clip_id')==row['number'] and report.get('source_sample')==sample, 'Wrong episode source identity')
    require(report.get('parameters',{}).get('mode')=='astra' and report.get('task_checker',{}).get('outcome')=='PASS', 'Expected a passing Astra episode')


def catalog(ledger_path):
    rows=selected_rows(read(ledger_path));index=read(ROOT/'motion_player/index.json')['samples']
    manifests={d:read(ROOT/'manifests'/f'{d}.json')['samples'] for d in ['actionsense','epic_kitchens']}
    checked={}
    for name in ['articulated_recheck02.json','remaining_recheck01.json']:
        for row in read(BASE/name)['rows']:checked[row['clip']]=row['replay_sha256']
    with zipfile.ZipFile(BASE/'B01_review_2026-11-02.zip') as z:
        checked[140]=json.loads(z.read('SHA256SUMS.json'))['140_astra_attempt01/replay01/replay.mp4']
    result=[]
    for row in rows:
        samples=[s for s in index if s['number']==row['number']]
        require(len(samples)==1,'Nonunique source index ID');sample=samples[0]
        matches=[s for s in manifests[row['dataset']] if s['sample_id']==row['sample_id']]
        require(len(matches)==1,'Nonunique dataset sample');source=matches[0]
        episode=Path(row['evidence']);report_path=episode/'job/evidence/verification.json';report=read(report_path)
        identity(row,sample,source,report)
        require(sha(report_path)==row['attempts'][-1]['report_sha256'],'Episode report changed')
        real=ROOT/source['files']['video'];sim=Path(row['replay'])
        require(sha(real)==source['provenance']['video_sha256'],'Source video hash differs')
        require(sha(sim)==checked[row['number']],'Replay differs from verified artifact')
        render=read(sim.parent/'render_manifest.json')
        require(render['report_sha256']==sha(report_path),'Replay binds to another report')
        result.append(dict(number=row['number'],action=row['action'],dataset=row['dataset'],sample_id=row['sample_id'],
            user_id=sample['user_id'],real_path=str(real.resolve()),sim_path=str(sim.resolve()),
            real_sha256=sha(real),sim_sha256=sha(sim),report_sha256=sha(report_path),episode=str(episode),
            sim_duration_s=render['source_sim_seconds'],sim_first_t=render['frames'][0]['t'],sim_last_t=render['frames'][-1]['t'],
            scope=row['scope'],task_result='PASS on authored fixture',criteria_origin=row['criteria_origin'],persona='N/A',
            source_motion='NOT_VALIDATED',source_url=source['provenance'].get('source_url'),license=source.get('license'),
            note=('Cupboard interaction was not visible in the prior source-frame review; the original released clip is retained.' if row['number']==541 else '')))
    return result


def timing(info, seconds):
    frames=round(seconds*FPS)
    require(frames>=2 and math.isclose(seconds*FPS,frames,abs_tol=1e-7),'Duration must map to an integer frame count')
    return dict(output_seconds=seconds,output_frames=frames,
                pts_multiplier=((frames-1)/FPS)/(info['last_pts_s']-info['first_pts_s']),
                approximate_source_seconds_per_output_second=info['duration_s']/seconds)


def background(row, path, seconds):
    from PIL import Image,ImageDraw,ImageFont
    image=Image.new('RGB',(WIDTH,HEIGHT),'#0b1420');draw=ImageDraw.Draw(image)
    font=lambda size,bold=False:ImageFont.truetype(BOLD if bold else FONT,size)
    draw.text((24,8),f"B01 / {row['number']}    {row['action']}",font=font(27,True),fill='white')
    sample=f"{row['dataset']} / {row['sample_id']}"
    draw.text((WIDTH-24-draw.textlength(sample,font=font(20)),14),sample,font=font(20),fill='#b9c8d8')
    draw.text((24,46),'REAL-WORLD VIDEO',font=font(22,True),fill='#65dbbf')
    draw.text((984,46),'ISAAC SIMULATION / AUTHORED TASK PASS',font=font(22,True),fill='#f4bf72')
    draw.text((24,73),f"Full source clip: {row['real_info']['duration_s']:.2f} s shown over {seconds:g} s ({row['real_info']['duration_s']/seconds:.2f}x speed)",font=font(16),fill='#c3cfdd')
    draw.text((984,73),f"Measured simulation: {row['sim_duration_s']:.2f} s shown over {seconds:g} s ({row['sim_duration_s']/seconds:.2f}x speed)",font=font(16),fill='#c3cfdd')
    draw.text((24,822),f'Full clips fitted to {seconds:g} seconds for review. Same task ID; motion is not synchronized.',font=font(18),fill='white')
    foot='Source motion and persona remain unvalidated. '+('ID 541: source cupboard interaction has limited visibility.' if row['number']==541 else f"Source: {row['dataset']} | {row['license']}")
    draw.text((24,846),foot,font=font(13),fill='#a7b8cc')
    image.save(path)


def render_pair(item, out, seconds):
    row=dict(item);n=row['number']
    row['real_info']=probe(row['real_path'],True);row['sim_info']=probe(row['sim_path'],True)
    for role in ['real','sim']:
        destination=out/'originals'/f'{n}_{role}.mp4';shutil.copyfile(row[role+'_path'],destination)
        require(sha(destination)==row[role+'_sha256'],'Copied input changed')
        row[role+'_original']=destination.relative_to(out).as_posix()
        row[role+'_timing']=timing(row[role+'_info'],seconds)
    backdrop=out/'metadata'/f'{n}_layout.png';background(row,backdrop,seconds)
    output=out/'videos'/f'{n}_real_vs_sim.mp4';count=round(seconds*FPS)
    filters=[]
    for i,role in enumerate(['real','sim']):
        factor=row[role+'_timing']['pts_multiplier']
        filters.append(f'[{i}:v]setpts={factor:.15g}*(PTS-STARTPTS),fps={FPS},tpad=stop_mode=clone:stop_duration=1,trim=end_frame={count},scale=960:720:force_original_aspect_ratio=decrease:flags=lanczos,pad=960:720:(ow-iw)/2:(oh-ih)/2:color=0x07111c,setsar=1[{role}]')
    filters+=['[real][sim]hstack=inputs=2[pair]','[2:v][pair]overlay=0:96:shortest=1,format=yuv420p[out]']
    cmd=['ffmpeg','-nostdin','-v','error','-threads','2','-i',row['real_path'],'-threads','2','-i',row['sim_path'],
         '-loop','1','-framerate',str(FPS),'-i',str(backdrop),'-filter_complex_threads','2','-filter_complex',';'.join(filters),
         '-map','[out]','-an','-frames:v',str(count),'-c:v','libx264','-preset','fast','-crf','21','-threads','2',
         '-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
    run(cmd,timeout=300)
    info=probe(output,True)
    require((info['width'],info['height'],info['decoded_frames'])==(WIDTH,HEIGHT,count),'Wrong comparison dimensions/frame count')
    require(abs(info['duration_s']-seconds)<1/FPS,'Wrong comparison duration')
    require(Fraction(info['avg_frame_rate'])==FPS,'Wrong output frame rate')
    run(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(output),'-f','null','-'],timeout=120)
    poster=out/'posters'/f'{n}.jpg'
    run(['ffmpeg','-nostdin','-v','error','-ss',str(seconds*.5),'-i',str(output),'-frames:v','1','-q:v','2',str(poster)])
    row.update(video=output.relative_to(out).as_posix(),poster=poster.relative_to(out).as_posix(),
        output_info=info,output_sha256=sha(output),command=cmd,alignment='Normalized clip progress only; no frame/motion alignment',audio='silent')
    write(out/'metadata'/f'{n}.json',row)
    return row


def gallery(rows, out):
    compact=[{k:r[k] for k in ['number','action','dataset','sample_id','video','poster','real_original','sim_original','note']} for r in rows]
    data=json.dumps(compact,ensure_ascii=False).replace('<','\\u003c')
    template='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>B01 — 48 real-world / Isaac comparisons</title><style>
*{box-sizing:border-box}body{margin:0;background:#0b1420;color:#e8eef5;font:16px system-ui,sans-serif}main{max-width:1450px;margin:32px auto;padding:0 24px}h1{font-size:30px;margin:0 0 10px}p{color:#b9c8d8;line-height:1.5}a{color:#65dbbf}button,input,select{font:inherit;background:#152637;color:#e8eef5;border:1px solid #415369;border-radius:6px;padding:10px}button{cursor:pointer}button:disabled{opacity:.4}nav{display:flex;gap:10px;flex-wrap:wrap;margin:20px 0}select{flex:1;min-width:270px}video{width:100%;background:#000;aspect-ratio:20/9}#note{color:#f4bf72}.links{display:flex;flex-wrap:wrap;gap:20px}table{width:100%;border-collapse:collapse;margin-top:24px}td,th{text-align:left;padding:12px;border-bottom:1px solid #273b4d}footer{margin:30px 0;color:#a7b8cc;font-size:14px}</style>
<main><h1>B01: real-world footage beside Isaac simulation</h1>
<p>48 tasks that passed original task criteria on authored fixtures. Left: the matching real-world clip. Right: its recorded Isaac episode. Each full pair is fitted to 12 seconds for inspection; this is a comparison by clip progress, not synchronized or reconstructed human motion. Persona remains N/A. IDs 146 and 160 use proposed criteria and are excluded.</p>
<div class="links"><a href="all_48_real_vs_sim.mp4">Watch all 48 · 9 min 36 sec</a><a href="README.md">Review notes</a><a href="manifest.json">Pairing and timing evidence</a></div>
<nav><input id="search" placeholder="Filter by ID, action or sample" aria-label="Filter tasks"><button id="prev">Previous</button><select id="task" aria-label="Select task"></select><button id="next">Next</button></nav>
<h2 id="title"></h2><p id="note"></p><video id="player" controls playsinline preload="metadata"></video>
<p class="links"><a id="download" download>Download this comparison</a><a id="real">Open real clip at original speed</a><a id="sim">Open original rendered replay</a></p>
<table><thead><tr><th>ID</th><th>Action</th><th>Source sample</th><th>Comparison</th></tr></thead><tbody id="list"></tbody></table>
<footer>Sources: ActionSense (CC BY-NC-SA 4.0) and EPIC-KITCHENS (CC BY-NC 4.0). Credits and original source URLs are retained in manifest.json and CREDITS.md. These local review files do not certify source geometry, motion or persona fidelity.</footer></main>
<script>const rows=__DATA__;const $=s=>document.getElementById(s);let filtered=rows;
function show(n){const r=rows.find(x=>x.number===Number(n));if(!r)return;$('title').textContent=r.number+' · '+r.action+' · '+r.sample_id;$('note').textContent=r.note;$('player').src=r.video;$('player').poster=r.poster;$('download').href=r.video;$('real').href=r.real_original;$('sim').href=r.sim_original;$('task').value=r.number;const i=filtered.indexOf(r);$('prev').disabled=i<=0;$('next').disabled=i<0||i===filtered.length-1;history.replaceState(null,'','#'+r.number);document.documentElement.dataset.selected=r.number;}
function filter(){const q=$('search').value.toLowerCase();filtered=rows.filter(r=>(r.number+' '+r.action+' '+r.sample_id).toLowerCase().includes(q));$('task').replaceChildren();$('list').replaceChildren();for(const r of filtered){const o=new Option(r.number+' · '+r.action+' · '+r.sample_id,r.number);$('task').add(o);const tr=document.createElement('tr');for(const s of [r.number,r.action,r.sample_id]){const td=document.createElement('td');td.textContent=s;tr.append(td)}const td=document.createElement('td');const a=document.createElement('a');a.textContent='Play';a.href='#'+r.number;a.onclick=e=>{e.preventDefault();show(r.number);$('player').scrollIntoView({behavior:'smooth',block:'center'})};td.append(a);tr.append(td);$('list').append(tr)}document.documentElement.dataset.filtered=filtered.length;if(filtered.length)show(filtered.some(r=>r.number===Number(location.hash.slice(1)))?location.hash.slice(1):filtered[0].number);else{$('prev').disabled=true;$('next').disabled=true;}}
$('task').onchange=()=>show($('task').value);$('search').oninput=filter;for(const [id,d] of [['prev',-1],['next',1]])$(id).onclick=()=>{const i=filtered.findIndex(r=>r.number===Number($('task').value));if(filtered[i+d])show(filtered[i+d].number)};$('player').onloadedmetadata=()=>{document.documentElement.dataset.videoReady='true'};filter();
</script></html>'''
    (out/'index.html').write_text(template.replace('__DATA__',data))


def finish(rows,out,ledger_path,seconds):
    rows=sorted(rows,key=lambda r:r['number'])
    concat=out/'metadata/concat.txt'
    concat.write_text(''.join("file '../"+r['video']+"'\n" for r in rows))
    metadata=out/'metadata/chapters.ffmeta'
    metadata.write_text(';FFMETADATA1\n'+''.join(f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={round(i*seconds*1000)}\nEND={round((i+1)*seconds*1000)}\ntitle={r['number']} - {r['action']}\n" for i,r in enumerate(rows)))
    combined=out/'all_48_real_vs_sim.mp4'
    run(['ffmpeg','-nostdin','-v','error','-f','concat','-safe','0','-i',str(concat),'-f','ffmetadata','-i',str(metadata),
         '-map','0:v:0','-map_metadata','1','-map_chapters','1','-c','copy','-movflags','+faststart',str(combined)],timeout=120)
    info=probe(combined,True)
    require(info['decoded_frames']==len(rows)*round(seconds*FPS),'Combined video lost frames')
    require(abs(info['duration_s']-len(rows)*seconds)<1/FPS,'Combined duration differs')
    run(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(combined),'-f','null','-'],timeout=180)
    manifest=dict(status='PASS_SOURCE_ID_HASH_AND_VIDEO_DECODE',created_at_utc=datetime.now(timezone.utc).isoformat(),
        scope='Real source clips beside independently executed authored Isaac tasks; no motion-alignment claim',
        ledger_path=str(ledger_path),ledger_sha256=sha(ledger_path),builder_sha256=sha(__file__),
        source_index_sha256=sha(ROOT/'motion_player/index.json'),
        dataset_manifests={d:sha(ROOT/'manifests'/f'{d}.json') for d in ['actionsense','epic_kitchens']},
        excluded_ids=[146,160],pair_count=len(rows),seconds_per_pair=seconds,output_fps=FPS,
        combined_video=dict(path=combined.name,sha256=sha(combined),**info),rows=rows)
    write(out/'manifest.json',manifest)
    lines=['# B01: 48 real-world / Isaac video comparisons','',
        'Open **index.html** for the task selector, or play **all_48_real_vs_sim.mp4** for the complete 9 min 36 sec reel. Each MP4 has real footage on the left and the matching authored Isaac replay on the right.','',
        'The full supplied clips are fitted to 12 seconds each. Speeds and measured simulation duration are labelled. This aligns clip progress only; events, geometry and human motion are not synchronized. No generated/interpolated source frames are used. Letterboxing preserves the full image. The original local clips are retained under originals/ for normal-speed review.','',
        'Only the 48 original-criteria PASS tasks are included. IDs 146 and 160 have proposed cleaning criteria and are excluded. Persona remains N/A and full source-motion/persona acceptance remains incomplete. ID 541 has limited cupboard visibility in the source clip; its original labelled clip is preserved.','',
        'Source identity and SHA-256 were checked against the dataset manifests; Isaac replay hashes were checked against the prior verified artifacts. Every generated file was fully decoded, dimensions/frame counts were checked, and the combined reel was decoded too. Per-pair metadata records input/output hashes and timing.','',
        '| ID | Action | Source sample | Comparison |','| --- | --- | --- | --- |']
    for row in rows:lines.append(f"| {row['number']} | {row['action']} | {row['sample_id']} | [MP4]({row['video']}) |")
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    (out/'CREDITS.md').write_text('# Source credits\n\nActionSense: DelPreto et al., ActionSense, NeurIPS 2022 Datasets and Benchmarks; CC BY-NC-SA 4.0. EPIC-KITCHENS-100: original released action clips and labels; CC BY-NC 4.0. Existing local clips are downsampled extracts; original source URLs and source hashes are retained in manifest.json. The authored simulation is a separate task adaptation.\n')
    gallery(rows,out)
    from PIL import Image,ImageDraw
    sheet=Image.new('RGB',(4*480,12*216),'#0b1420')
    for i,row in enumerate(rows):sheet.paste(Image.open(out/row['poster']).resize((480,216)),((i%4)*480,(i//4)*216))
    sheet.save(out/'all_48_contact_sheet.jpg')
    write(out/'checksums.json',{p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()})
    print(json.dumps(dict(status=manifest['status'],pairs=len(rows),combined_seconds=info['duration_s'],out=str(out))),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--ledger',type=Path,default=BASE/'execution_results03/results.json')
    p.add_argument('--workers',type=int,default=2);p.add_argument('--seconds',type=float,default=12.)
    p.add_argument('--clips',type=int,nargs='+',help='Preview selected IDs; default is all 48')
    a=p.parse_args();require(a.workers in range(1,5),'Use 1-4 CPU workers');require(a.seconds==12.,'This review layout uses 12 second pairs')
    require(not a.out.exists(),'Use a fresh output directory');rows=catalog(a.ledger)
    if a.clips:
        require(set(a.clips)<={r['number'] for r in rows},'Only original-criteria passes are supported')
        rows=[r for r in rows if r['number'] in a.clips]
    out=a.out.resolve();out.mkdir(parents=True)
    for name in ['videos','originals','metadata','posters']:(out/name).mkdir()
    finished=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(render_pair,row,out,a.seconds):row['number'] for row in rows}
        for future in as_completed(futures):
            finished.append(future.result());print(json.dumps(dict(completed=len(finished),total=len(rows),clip=futures[future])),flush=True)
    if a.clips:write(out/'preview_manifest.json',dict(rows=sorted(finished,key=lambda r:r['number'])))
    else:finish(finished,out,a.ledger,a.seconds)


if __name__=='__main__':main()
