"""Collect already-downloaded smoke evidence into current portable packages."""
import argparse,hashlib,html,json,shutil
from pathlib import Path
from scripts.new_interactions.catalog import active_catalogue
ROOT=Path(__file__).resolve().parents[2]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--runs',type=Path,required=True);a=parser.parse_args()
    designs=active_catalogue()
    if not designs:
        print('No interaction designs in the public release; backup evidence and historical documents preserved')
        return
    summary=[];cards=[];runtime_episodes=0
    chinese={
        'album_page_navigation':'相册翻页导航', 'form_privacy_shield':'表单隐私遮挡',
        'rook_strategy_move':'棋局策略演示', 'domino_cascade_start':'骨牌连锁启动',
        'marble_run_routing':'弹珠轨道选择', 'seed_sowing_pattern':'种子播种布局',
        'reusable_case_fastening':'收纳箱锁扣闭合', 'clockwork_winding':'机械上弦',
        'tabletop_bank_shot':'台面反弹击球', 'beam_balance_restoration':'杠杆平衡恢复',
    }
    for c in designs:
        zh=chinese[c['scene_name']]
        slug=c['scene_name'];folder=ROOT / "tasks" / slug;raw=a.runs/slug
        report=json.loads((raw/'runtime_smoke.json').read_text());assert report['status']=='passed'
        runtime_episodes+=len(report['cases'])
        for rel,sha in report['source_sha256'].items():assert digest(ROOT/rel)==sha,(slug,rel)
        artifact={}
        for p in raw.iterdir():
            if not p.is_file() or p.name=='runtime_smoke.json':continue
            target=folder/('previews' if p.suffix=='.png' else 'records')/p.name
            target.parent.mkdir(exist_ok=True);shutil.copyfile(p,target)
            if p.name in report['artifacts']:assert digest(target)==report['artifacts'][p.name],p
            artifact[str(target.relative_to(folder))]=digest(target)
        report['artifacts']=artifact
        (folder/'runtime_smoke.json').write_text(json.dumps(report,indent=2)+'\n')
        doc=(folder/'FOR_DOC.md').read_text();readme=(folder/'README.md').read_text()
        readme=readme.replace('**Status:** Environment implementation. See `validation.json` and `runtime_smoke.json` for completed checks.', '**Status:** USD/semantic validation and actual Isaac Sim 6.0.0.1 reset, joint-action, recording and RGB smoke passed.')
        (folder/'README.md').write_text(readme)
        summary.append(dict(task=slug,title=c['title'],chinese_title=zh,personas=len(c['profiles']),runtime_status='passed',completion_policy_provided=False,reset_difference=report['reset_max_numeric_difference']))
        preview = 'usd_initial.png' if (folder/'previews/usd_initial.png').is_file() else 'initial.png'
        cards.append(f'<article><h2>{c["task_id"]} · {html.escape(zh)}</h2><p>{html.escape(c["title"])}</p><img src="../../tasks/{slug}/previews/{preview}" alt="Rendered initial scene"><p>{html.escape(c["description"])}</p><p class="status">环境/API 检查通过 · 未提供任务完成策略</p><details><summary>复制到 Doc 的文字</summary><textarea readonly rows="7">{html.escape(doc)}</textarea></details><p><a href="../../tasks/{slug}/README.md">说明</a> · <a href="../../tasks/{slug}/FOR_DOC.md">复制文案</a> · <a href="../../tasks/{slug}/runtime_smoke.json">验证记录</a></p></article>')
    d=ROOT/'docs/new_interactions'
    (d/'runtime_summary.json').write_text(json.dumps(dict(status='passed',tasks=len(summary),runtime_episodes=runtime_episodes,scope='Environment/API smoke, not task completion',packages=summary),ensure_ascii=False,indent=2)+'\n')
    shutil.copyfile(a.runs/'logic_tests.txt',d/'logic_tests.txt')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{{TASK_COUNT}} 个交互任务 · 本地审阅</title><style>body{margin:0;background:#f6f5ef;color:#1d3234;font:16px/1.65 system-ui}main{max-width:1240px;margin:auto;padding:28px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:22px}article{border:1px solid #d7ddda;border-radius:14px;background:white;padding:20px}h1{font-size:32px}h2{font-size:23px;margin-bottom:4px}img{width:100%;border-radius:7px}a{color:#066f71}.status{font-size:14px;color:#53625e}textarea{box-sizing:border-box;width:100%;font:14px/1.5 system-ui;padding:12px}summary{cursor:pointer}@media(max-width:800px){.grid{grid-template-columns:1fr}}</style><main><h1>{{TASK_COUNT}} 个机器人交互任务</h1><p>依据 111 项在线设计、最新仓库与 7 项 wetlab 提案逐项核对。当前任务编号以任务索引为准；每项均有独立目录、场景、偏好证据、轨迹评分、接口和实际初始场景渲染截图。</p><p><strong>验证范围：</strong>{{CHECK_COUNT}} 项离线检查、{{CASE_COUNT}} 个偏好配置、{{EPISODE_COUNT}} 次真实环境/API 冒烟运行。没有把合成评分轨迹或静态目标场景当作机器人完成演示；任务完成控制器尚未提供。</p><p><a href="FOR_DOC.md">复制全部 {{TASK_COUNT}} 段文字</a> · <a href="novelty.json">逐项去重依据</a> · <a href="runtime_summary.json">运行汇总</a></p><p><a href="../../retired_tasks/domino_cascade_start/README.md">骨牌设计与原始验证归档</a></p><div class="grid">'''+''.join(cards)+'''</div></main></html>'''
    cases=sum(record['personas'] for record in summary)
    checks=sum(json.loads((ROOT/'tasks'/record['task']/'validation.json').read_text())['check_count'] for record in summary)
    page=(page.replace('{{TASK_COUNT}}',str(len(summary)))
          .replace('{{CHECK_COUNT}}',str(checks))
          .replace('{{CASE_COUNT}}',str(cases))
          .replace('{{EPISODE_COUNT}}',str(runtime_episodes)))
    (d/'review.html').write_text(page)
    print(f'Packaged {len(summary)} environments, {runtime_episodes} smoke records and review page')
if __name__=='__main__':main()
