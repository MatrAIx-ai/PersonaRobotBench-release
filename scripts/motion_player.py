"""Numbered local Isaac player. Only published robot bundles are eligible."""
import sys
sys.dont_write_bytecode=True
import argparse, hashlib, html, json, os, shutil, subprocess, tarfile, tempfile, time
os.environ['PYTHONUTF8']='1'
for stream in (sys.stdout,sys.stderr):
    if hasattr(stream,'reconfigure'):stream.reconfigure(encoding='utf-8')
from pathlib import Path, PurePosixPath
from motion_criteria import show_criteria
ROOT=Path(__file__).resolve().parents[1]
INDEX=ROOT/'motion_player/index.json'
REPO=ROOT if (ROOT/'.git').exists() else ROOT/'work/persona-branch-review-20261005'
CACHE=ROOT/'motion_player/bundles'

def validate_bundle(base):
    checks=json.loads((base/'checksums.json').read_text(encoding='utf-8'))['files']
    names=set()
    for item in checks:
        name=item['path']; rel=PurePosixPath(name)
        if rel.is_absolute() or '\\' in name or ':' in name or '..' in rel.parts or name in names:
            raise ValueError('Invalid bundle inventory path')
        names.add(name); path=base.joinpath(*rel.parts)
        if path.is_symlink() or not path.resolve().is_relative_to(base.resolve()):
            raise ValueError('Unsafe bundle path')
        if path.stat().st_size!=item['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('Bundle checksum mismatch: '+name)
    actual={p.relative_to(base).as_posix() for p in base.rglob('*') if p.is_file() and p.name!='checksums.json'}
    if actual!=names:raise ValueError('Unexpected or missing bundle files')

def ensure_bundle(row,commit):
    commit=row['playback'].get('commit',commit)
    name=row['playback']['bundle']
    existing=ROOT/'examples/real_human'/name
    if not (existing/'checksums.json').exists():
        existing=ROOT/'work/persona-branch-review-20261005/examples/real_human'/name
    target=CACHE/name
    if (existing/'checksums.json').exists():
        validate_bundle(existing); return existing
    if target.exists():
        validate_bundle(target); return target
    if name.startswith('ntu_g1_skeleton_cohort'):
        raise FileNotFoundError('NTU source-derived motion is local-only. Provide your authorized local bundle; published authored contact references use a separate replay route.')
    print('首次使用，正在下载完整回放包：'+name,flush=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    prefix='examples/real_human/'+name
    with tempfile.TemporaryDirectory(prefix='download-',dir=CACHE) as temporary:
        temporary=Path(temporary); archive=temporary/'bundle.tar'; staging=temporary/'content'; staging.mkdir()
        subprocess.run(['git','-c','core.autocrlf=false','-c','core.eol=lf','-C',str(REPO),'archive','--format=tar','--output='+str(archive),commit,prefix],check=True)
        with tarfile.open(archive) as tar:
            for member in tar:
                rel=PurePosixPath(member.name)
                if rel.is_absolute() or '..' in rel.parts or '\\' in member.name or ':' in member.name:
                    raise ValueError('Unsafe archive path')
                if member.isdir():continue
                if not member.isfile() or not member.name.startswith(prefix+'/'):
                    raise ValueError('Non-file or unexpected archive member')
                destination=staging.joinpath(*rel.parts)
                destination.parent.mkdir(parents=True,exist_ok=True)
                with tar.extractfile(member) as source,destination.open('wb') as sink:shutil.copyfileobj(source,sink)
        extracted=staging.joinpath(*PurePosixPath(prefix).parts)
        validate_bundle(extracted)
        # The final directory appears only after the complete bundle passes every hash.
        for attempt in range(6):
            try:
                extracted.rename(target)
                break
            except PermissionError:
                if target.exists():
                    validate_bundle(target);break
                if attempt==5:raise
                # OneDrive/antivirus can briefly hold a freshly checked directory.
                time.sleep(.25*(attempt+1))
    print('下载和文件校验完成。',flush=True)
    return target

def list_rows(index,dataset='',query=''):
    for item in index['ranges']:
        print(f"{item['start']:03d}–{item['end']:03d}  {item['dataset']:14s} Isaac 动画 {item['portable_samples']}/100；视频 {item.get('video_samples',0)}")
    if dataset or query:
        for row in index['samples']:
            if dataset and row['dataset']!=dataset:continue
            if query and query.lower() not in (row['key']+' '+row['action']).lower():continue
            mode='缺少回放资源' if not row['playback'] else ('视频回放' if row['playback'].get('kind')=='video' else 'Isaac 动画')
            print(f"{row['number']:03d}  {row['sample_id']} | {row['action']} | "+mode)

def play_video(row,bundle,output,args):
    if args.export_only:
        print('此包只有已渲染视频，没有可导出的 USD。');return False
    video=bundle/'media/replay.mp4'
    probe=subprocess.run(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
        '-show_entries','stream=nb_read_frames,width,height,r_frame_rate','-of','json',str(video)],
        capture_output=True,text=True,check=True)
    stream=json.loads(probe.stdout)['streams'][0]
    if int(stream['nb_read_frames'])!=730:raise ValueError('Published ARCTIC video frame count mismatch')
    report={'sample':row['key'],'playback_kind':'rendered_video','video_decode':'PASS',
        'frames':730,'interactive_isaac_scene':False,'physics_evaluated':False,'primary_metric':'NOT_EVALUATED'}
    (output/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    criteria=(output/'criteria.txt').read_text(encoding='utf-8')
    page='<!doctype html><meta charset="utf-8"><title>动作与判据核查</title><style>body{font:16px sans-serif;background:#f4f6fa}main{display:flex;gap:24px}video{width:52%;align-self:flex-start;position:sticky;top:20px}pre{width:45%;white-space:pre-wrap;line-height:1.5}</style><h2>已渲染运动学视频 · 非交互 Isaac 场景 · 任务成功未评估</h2><main><video controls autoplay loop src="'+html.escape(video.as_uri(),quote=True)+'"></video><pre>'+html.escape(criteria)+'</pre></main>'
    filename=output/'video_review.html';filename.write_text(page,encoding='utf-8')
    if not args.headless:os.startfile(str(filename))
    print('视频与判据页面：'+str(filename),flush=True)
    return True

def play(index,number,args):
    if number<1 or number>len(index['samples']):
        print('编号应为 1–700。');return False
    row=index['samples'][number-1]
    print(f"\n编号 {number:03d} | {row['dataset']} | {row['sample_id']}\n动作：{row['action']}",flush=True)
    output=ROOT/'outputs/numbered_motion_replay'/f'{number:03d}'
    criteria_path=show_criteria(row,output)
    if args.criteria_only:return True
    if getattr(args,'threshold_overlay',False):
        packet=json.loads(criteria_path.read_text(encoding='utf-8'))
        if not packet.get('record'):
            print('此编号没有任务判据，不能打开阈值调节面板。')
            return False
    if not row['playback']:
        print('此样本有编号，但当前分支未提供统一的机器人回放包，不能直接播放。\n可输入 list actionsense、list autsl 或 list wlasl 查看可用编号。')
        return False
    bundle=ensure_bundle(row,index['commit'])
    metadata=json.loads((bundle/row['playback']['metadata']).read_text(encoding='utf-8'))
    kind=row['playback'].get('kind','cohort')
    print('回放状态：'+metadata.get('overall_status',row['playback'].get('status','NOT_EVALUATED'))+'；运动学回放，不代表任务成功。',flush=True)
    if kind=='video':
        return play_video(row,bundle,output,args)
    if args.browser:
        cpu=ROOT/'work/supply-usd312/Scripts/python.exe'
        command=[str(cpu),str(ROOT/'scripts/motion_browser_preview.py'),'--bundle',str(bundle),
                 '--sample',row['key'],'--output',str(output)]
        if kind=='standalone':command.extend(['--standalone','--sample-metadata',row['playback']['metadata']])
        subprocess.run(command,check=True)
        if not args.headless:os.startfile(str(output/'trajectory_review.html'))
        print('已生成浏览器轨迹骨架预览；这是源轨迹检查，不是 Isaac 场景回放。');return True
    cpu_python=ROOT/'work/supply-usd312/Scripts/python.exe'
    python=str(cpu_python) if args.export_only and cpu_python.exists() else sys.executable
    replay_script=ROOT/'scripts/local_motion_replay.py'
    if not replay_script.exists():replay_script=ROOT/'work/local_motion_replay.py'
    command=[python,str(replay_script),'--bundle',str(bundle),
             '--sample',row['key'],'--output',str(output),'--loops',str(args.loops),
             '--criteria',str(criteria_path),'--graphics-api',args.graphics_api]
    task_index=ROOT/'motion_player/task_models/index.json'
    if task_index.exists() and not getattr(args,'without_task_model',False):
        model=next((m for m in json.loads(task_index.read_text(encoding='utf-8'))['samples'] if m['number']==number),None)
        if model:
            command.extend(['--task-model-dir',str(ROOT/model['scene'])])
            print('已加载该任务的共享物体模型；源动作与物体的接触、任务成功仍需单独验证。',flush=True)
    if args.verify_render:command.append('--verify-render')
    if getattr(args,'threshold_overlay',False):command.append('--threshold-overlay')
    if kind=='standalone':command.extend(['--standalone','--sample-metadata',row['playback']['metadata']])
    if args.export_only:command.append('--export-only')
    elif not args.headless:command.append('--gui')
    if not args.export_only:
        print('启动 Isaac Sim。首次着色器预热可能需要数分钟，请等待窗口和画面就绪。',flush=True)
    # Remove an old result only; the selected motion package remains untouched.
    output.mkdir(parents=True,exist_ok=True)
    (output/'verification.json').unlink(missing_ok=True)
    with (output/'engine.log').open('w',encoding='utf-8') as log:
        child_env=os.environ.copy()
        child_env['PYTHONPATH']=''
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=child_env)
    report_path=output/'verification.json'
    report=json.loads(report_path.read_text(encoding='utf-8')) if report_path.exists() else {}
    if report.get('isaac_replay')=='STOPPED_BY_USER':
        print('播放窗口已关闭。',flush=True)
        return True
    okay=result.returncode==0 and report.get('usd_export' if args.export_only else 'isaac_replay')=='PASS'
    print('完成。' if okay else '回放失败，请查看：'+str(output),flush=True)
    return okay

def main():
    p=argparse.ArgumentParser(description='输入统一编号播放机器人动作。')
    p.add_argument('--number',type=int);p.add_argument('--list',action='store_true')
    p.add_argument('--dataset',default='');p.add_argument('--search',default='')
    p.add_argument('--headless',action='store_true');p.add_argument('--export-only',action='store_true')
    p.add_argument('--loops',type=int,default=3)
    p.add_argument('--graphics-api',choices=['vulkan','dx12'],default='dx12' if os.name=='nt' else 'vulkan')
    p.add_argument('--verify-render',action='store_true',help='额外采集三帧图像进行渲染诊断。')
    p.add_argument('--threshold-overlay',action='store_true',help='在 Isaac 窗口显示可调阈值及空间参考界限。')
    p.add_argument('--without-task-model',action='store_true',help='仅回放源机器人，不叠加新补建的任务物体。')
    p.add_argument('--criteria-only',action='store_true',help='只查看编号对应的任务成功判据，不启动 Isaac Sim。')
    p.add_argument('--browser',action='store_true',help='用浏览器预览源机器人链接轨迹，避开本机 Isaac 图形初始化。')
    args=p.parse_args()
    if args.loops<1:p.error('--loops must be positive')
    index=json.loads(INDEX.read_text(encoding='utf-8'))
    if args.list or args.dataset or args.search:list_rows(index,args.dataset,args.search);return 0
    if args.number is not None:return 0 if play(index,args.number,args) else 1
    print('PersonaRobotBench 动作播放器\n编号属于这个播放器；原始样本 ID 保存在编号表中。')
    list_rows(index)
    print('\n输入编号进行 Isaac/视频回放；preview 编号 查看浏览器轨迹；review 编号 只查看判据；list / search / q。')
    while True:
        try:
            value=input('\n动作编号 > ').strip()
            if value.lower() in ('q','quit','exit'):break
            if value.startswith('list'):list_rows(index,value[4:].strip());continue
            if value.startswith('search '):list_rows(index,query=value[7:].strip());continue
            if value.startswith('preview '):
                number=value[8:].strip()
                if not number.isdecimal():print('例如：preview 201');continue
                preview_args=argparse.Namespace(**vars(args));preview_args.browser=True
                play(index,int(number),preview_args);continue
            if value.startswith('review '):
                number=value[7:].strip()
                if not number.isdecimal():print('例如：review 107');continue
                review_args=argparse.Namespace(**vars(args));review_args.criteria_only=True
                play(index,int(number),review_args);continue
            if not value.isdecimal():print('请输入编号，或 list / search / q。');continue
            play(index,int(value),args)
        except (EOFError,KeyboardInterrupt):break
        except Exception as exc:print('无法播放：'+str(exc))
    return 0
if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,subprocess.CalledProcessError) as exc:
        print('无法播放：'+str(exc)+'\n请检查网络、回放包校验和本机运行环境。')
        sys.exit(1)
