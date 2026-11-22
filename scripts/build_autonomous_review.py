"""Build a local A/B/recovery review page from a real matrix and episode records.

This page never changes checker outcomes. Review notes stay in browser storage
and can be exported for the human reviewer. No external services are used.
"""
import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote


def read_if(path):
    return json.loads(path.read_text()) if path.exists() else {}


def task_quality_status(results):
    statuses=[results[k] for k in ('original','object_state','physics')]
    if 'FAIL' in statuses:return 'FAIL'
    return 'PASS' if all(s=='PASS' for s in statuses) else 'PENDING'


def collect(matrix_path, artifact_root, output):
    matrix=read_if(matrix_path)
    if not matrix:raise ValueError('Matrix record is missing')
    clips=matrix.get('order') or list(dict.fromkeys(e['clip'] for e in matrix.get('episodes',[])))
    if not clips:raise ValueError('Matrix contains no requested clips')
    rows=[]
    for clip in clips:
        row={'clip':clip,'episodes':[]}
        for condition in matrix['conditions']:
            folder=artifact_root/condition['batch_path']/f'clip_{clip}'
            manifest=read_if(folder/'manifest.json')
            checker=read_if(folder/'physics/checker_results.json')
            autonomy=read_if(folder/'physics/autonomy_persona_results.json')
            audit=read_if(folder/'autonomous_evidence_audit.json')
            def link(name):
                path=folder/name
                return quote(os.path.relpath(path,output.parent),safe='/') if path.is_file() else None
            results={
                'original':checker.get('original_uploaded_checker',{}).get('outcome','PENDING'),
                'object_state':checker.get('release_object_state_checker',{}).get('outcome','PENDING'),
                'physics':autonomy.get('physical_quality',{}).get('outcome','PENDING'),
                'persona':autonomy.get('persona',{}).get('outcome','PENDING'),
                'recovery':autonomy.get('recovery',{}).get('outcome','PENDING'),
            }
            # Development pilots may retain an independent quality recheck.
            quality=read_if(folder/'physics/autonomous_physics_quality_v1.recheck.json')
            if results['physics']=='PENDING' and quality:
                results['physics']=quality['outcome'];results['physics_origin']='independent_recheck'
            results['task_quality']=task_quality_status(results)
            row['episodes'].append(dict(persona=condition['persona'],stress=condition['stress'],
                status=manifest.get('status','pending'),model_calls=manifest.get('model_calls',0),
                results=results,audit_status=audit.get('status','PENDING'),
                actions=audit.get('actions',0),frames=audit.get('frames',0),
                video_seconds=audit.get('video',{}).get('duration_s',0),
                persona_measurements=autonomy.get('persona',{}),
                recovery_measurements=autonomy.get('recovery',{}),
                interruptions=audit.get('interruptions',[]),
                rejected_inferences=audit.get('rejected_inferences',[]),
                accepted_model_decisions=audit.get('accepted_model_decisions',manifest.get('model_calls',0)),
                video=link('replay/replay.mp4') if manifest.get('video_ready') else None,poster=link('replay/contact_sheet.jpg'),
                links={name:link(path) for name,path in {
                    '原 checker':'physics/original_checker_report.json',
                    'object_state':'physics/checker_results.json',
                    '偏好 / 恢复 / 物理':'physics/autonomy_persona_results.json',
                    '动作记录':'physics/autonomous_events.json',
                    '证据核验':'autonomous_evidence_audit.json',
                    '行为复核说明':'behavior_notes.json',
                    '取景复核':'visual_review.json',
                }.items()}))
        rows.append(row)
    return dict(status=matrix['status'],scope=matrix.get('scope',''),
                development=matrix.get('phase')=='development_preview',
                comparison_audit=read_if(matrix_path.parent/'matrix_evidence_audit.json').get('status','PENDING'),
                version=matrix.get('source_snapshot_sha256',''),rows=rows,
                expected=matrix.get('episodes_expected',len(rows)*len(matrix['conditions'])),
                notes_key='v2d-autonomous-review-'+matrix_path.parent.name)


HTML=r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>V2D Astra 对照复核</title>
<style>
:root{font:15px/1.5 system-ui,-apple-system,sans-serif;color:#182630;background:#f3f5f7}*{box-sizing:border-box}body{margin:0}main{max-width:1500px;margin:auto;padding:28px}h1{font-size:28px;margin:0 0 10px}h2{font-size:19px;margin:0}p{margin:8px 0}button,select,textarea{font:inherit;border:1px solid #c8d0d7;border-radius:7px;padding:8px;background:white;color:inherit}button{cursor:pointer}button:hover{background:#eaf0f5}button:focus-visible,select:focus-visible,textarea:focus-visible{outline:3px solid #6a91b5}header{margin-bottom:22px}.subtle{color:#5a6975}.notice{padding:12px 16px;background:#fff2ce;border:1px solid #e1c56f;border-radius:9px}.toolbar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:20px 0}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}.card{background:white;border:1px solid #d6dfe6;border-radius:12px;overflow:hidden}.card>header{padding:16px;margin:0}.card video{display:block;width:100%;background:#1b2731;aspect-ratio:4/3}.empty{aspect-ratio:4/3;display:grid;place-content:center;background:#e9edf0;color:#56616b}.content{padding:16px}.score{display:flex;justify-content:space-between;border-bottom:1px solid #edf0f2;padding:6px 0;gap:10px}.badge{display:inline-block;border-radius:5px;font-size:12px;font-weight:650;padding:2px 8px;background:#edf0f2}.PASS{color:#126240;background:#e1f3e8}.FAIL{color:#a12929;background:#fde5e3}.PENDING,.PENDING_VIDEO_DECODE{color:#6f5b20;background:#fff2d1}.links{display:flex;flex-wrap:wrap;gap:6px 12px;margin:14px 0}.links a{color:#2f5e82}details{margin-top:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f8fa;padding:10px;font-size:12px}textarea{width:100%;min-height:84px;resize:vertical}.notecontrols{display:flex;gap:8px;align-items:center;margin:12px 0 8px}.summary{overflow-x:auto;background:white;border:1px solid #d6dfe6;border-radius:10px;margin-top:24px}table{border-collapse:collapse;width:100%;min-width:650px}th,td{padding:10px 13px;text-align:left;border-bottom:1px solid #e9edf0}th{background:#eaf0f5}.jump{font-weight:650;border:0;background:transparent;color:#2f5e82}.fullrecovery{margin-top:9px;padding:8px;background:#edf4f8;border-radius:6px}footer{margin-top:24px;font-size:13px;color:#5a6975}@media(max-width:1000px){.grid{grid-template-columns:1fr}.card video{max-height:520px}main{padding:18px}}
</style></head><body><main>
<header><h1 id="title">V2D Astra：A / B / 中断恢复</h1>
<p>相同初始场景与目标，由 Astra 选择技能、对象、顺序和参数，并接收实际执行反馈。</p>
<p class="subtle">输入为模拟器实测状态，底层为 G1 物理技能与 IK。每个条件仅运行一次；此页不表示多种子成功率，也不表示已验证纯视觉操控。</p>
<p>A：首次握稳后连续静止至少 2 秒。B：连续完成，不额外停顿。177 / 197 另比较物品 00 先 / 01 先。</p>
<div id="progress" class="notice"></div></header>
<section id="final-overview" hidden>
<h2>本轮结果 · 每个条件一次</h2>
<p id="totals" class="subtle"></p>
<div class="summary" style="margin-top:10px"><table><thead><tr><th>条件</th><th>原 checker</th><th>物体状态</th><th>物理质量</th><th>偏好</th><th>完整任务恢复</th></tr></thead><tbody id="condition-summary"></tbody></table></div>
<p class="subtle">表内为本轮通过项数，不是多次重复试验的成功率。动作恢复单独通过，还必须满足最终任务、物体状态和物理质量，才能计为完整任务恢复。</p>
<p><a href="matrix_evidence_audit.json" target="_blank" rel="noopener">三条件可比性与逐项配对审计</a> · <a href="matrix.json" target="_blank" rel="noopener">最终运行矩阵</a></p>
<details><summary>建议优先复核的结果与适用范围</summary>
<ul>
<li>119：A 的任务与质量通过，但没有执行首次运动前的主动停稳，偏好 FAIL。B 基线最终失握，物体状态和物理质量 FAIL；B 中断试验通过重新调节握力完成分离，完整恢复 PASS。三次结果均保留。</li>
<li>604 / 615 的 B 基线，以及 603 / 604 / 615 / 616 / 617 / 618 的中断试验，存在物理质量 FAIL。618 最后一次回复的请求编号错误被拒绝，拒绝动作未执行；完整失败证据已核验。</li>
<li>177 / 197 使用共享场景，验证 00 先与 01 先以及恢复。残留物初始已低于阈值，没有执行清扫；不能据此声称主动清扫成功。</li>
<li>输入为 privileged measured state；Astra 自主选择已有技能、参数和恢复动作，底层固定基座 G1 / PhysX / IK。不是 RGB 到原始电机输出，也不验证新技能生成。部分任务从已握持状态初始化，耳机任务共享技能模板，17 个任务不等于 17 种独立技能。</li>
<li>154 缺少场景，未计入；开发 pilot 和旧技能监督结果均未计入。证据与取景检查不替代你的人工 review。</li>
</ul></details>
<p>建议先看 119、618、604 / 615，再对照 177 / 197 的操作顺序。可在下方选择任务、同步播放三列视频，分别记录意见并导出。</p>
</section>
<div class="toolbar"><label for="clip">任务</label><select id="clip"></select><button id="prev">上一项</button><button id="next">下一项</button><button id="play">从头同步播放</button><button id="pause">全部暂停</button><button id="export">导出复核意见</button></div>
<div id="cards" class="grid"></div>
<div class="summary"><table><thead><tr><th>任务</th><th>A</th><th>B</th><th>B + 中断</th><th>已核验证据</th></tr></thead><tbody id="summary"></tbody></table></div>
<footer>每列独立显示任务、物体状态、抓握质量、偏好和恢复结果。证据核验通过只说明记录完整，不替代任务成功。复核意见保存在本浏览器，可导出；不会改写任何 checker 判定。<p id="version"></p></footer>
</main><script id="data" type="application/json">__DATA__</script><script>
const data=JSON.parse(document.getElementById('data').textContent), $=id=>document.getElementById(id);
let notes={};try{notes=JSON.parse(localStorage.getItem(data.notes_key)||'{}')}catch{}
const el=(tag,text,cls)=>{const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(cls)node.className=cls;return node};
const labels={PASS:'PASS',FAIL:'FAIL',PENDING:'待完成',NOT_APPLICABLE:'不适用',NOT_RECORDED:'未记录',PENDING_VIDEO_DECODE:'待视频核验'};
const badge=value=>el('span',labels[value]||value,'badge '+value);
const titles=['A · 先停稳再移动','B · 连续完成','B · 实际中断后恢复'];
const auditCount=data.rows.flatMap(r=>r.episodes).filter(e=>e.audit_status==='PASS').length;
const videoCount=data.rows.flatMap(r=>r.episodes).filter(e=>e.video).length;
if(data.development)$('title').textContent='开发试验预览 · 不属于最终同版本对照';
$('progress').textContent=(data.development?'开发试验可能使用不同版本，不作为最终 A/B 结论。':auditCount===data.expected&&data.comparison_audit==='PASS'?'实跑证据及三组可比性已核验，等待人工 review。':'本轮尚未完成。')+' 视频 '+videoCount+' / '+data.expected+'；证据核验 '+auditCount+' / '+data.expected+'。'+(data.development?'':' 三组场景 / 代码 / 初始状态核验：'+(labels[data.comparison_audit]||data.comparison_audit)+'。');
const allEpisodes=data.rows.flatMap(r=>r.episodes);
if(!data.development&&auditCount===data.expected&&data.comparison_audit==='PASS'){
 $('final-overview').hidden=false;
 const calls=allEpisodes.reduce((n,e)=>n+e.model_calls,0),rejected=allEpisodes.reduce((n,e)=>n+e.rejected_inferences.length,0);
 $('totals').textContent=data.rows.length+' 个任务 × 3 条件；'+calls+' 次真实模型调用（'+(calls-rejected)+' 次决策采纳、'+rejected+' 次协议拒绝）；'+allEpisodes.reduce((n,e)=>n+e.actions,0)+' 个实际动作；'+allEpisodes.reduce((n,e)=>n+e.frames,0).toLocaleString()+' 帧实测轨迹。';
 for(let i=0;i<3;i++){const episodes=data.rows.map(r=>r.episodes[i]),tr=el('tr');tr.append(el('td',titles[i]));for(const key of ['original','object_state','physics','persona'])tr.append(el('td',episodes.filter(e=>e.results[key]==='PASS').length+' / '+episodes.length));tr.append(el('td',i===2?episodes.filter(e=>['original','object_state','physics','recovery'].every(k=>e.results[k]==='PASS')).length+' / '+episodes.length:'不适用'));$('condition-summary').append(tr)}
}
$('version').textContent=data.version?'共享输入快照：'+data.version.slice(0,16):'尚未记录冻结版本';
for(const row of data.rows){const option=el('option',String(row.clip));option.value=row.clip;$('clip').append(option)}
function save(){try{localStorage.setItem(data.notes_key,JSON.stringify(notes))}catch{}}
function pause(){for(const video of document.querySelectorAll('video'))video.pause()}
function show(){pause();const row=data.rows.find(r=>r.clip===Number($('clip').value));$('cards').replaceChildren();location.hash='clip-'+row.clip;
 row.episodes.forEach((episode,index)=>{const card=el('article',undefined,'card'),header=el('header');header.append(el('h2',titles[index]),el('p','Astra 调用 '+episode.model_calls+' 次 · '+(episode.status==='pending'?'未运行':episode.status),'subtle'));card.append(header);
 if(episode.video){const video=el('video');video.controls=true;video.preload='metadata';video.src=episode.video;video.setAttribute('playsinline','');card.append(video)}else card.append(el('div','视频尚未生成','empty'));
 const content=el('div',undefined,'content');
 if(episode.rejected_inferences.length){content.append(el('p','模型决策采纳 '+episode.accepted_model_decisions+' 次；协议校验拒绝 '+episode.rejected_inferences.length+' 次。被拒绝回复中的动作未执行，本次试验因协议失败终止。','notice'))}
 for(const [key,name] of [['original','原 checker'],['object_state','object_state'],['physics','抓握 / 物理质量'],['persona','偏好'],['recovery','动作恢复']]){const line=el('div',undefined,'score');line.append(el('span',name),badge(episode.results[key]));content.append(line)}
 const integrity=el('div',undefined,'score');integrity.append(el('span','证据核验'),badge(episode.audit_status));content.append(integrity);
 if(index===2&&episode.results.recovery==='PASS'){const finalPass=['original','object_state','physics'].every(k=>episode.results[k]==='PASS');content.append(el('p',finalPass?'动作恢复与最终任务质量均通过。':'动作恢复通过；最终任务或物理质量仍未全部通过。','fullrecovery'))}
 const links=el('div',undefined,'links');for(const [name,url]of Object.entries(episode.links)){if(!url)continue;const a=el('a',name);a.href=url;a.target='_blank';a.rel='noopener';links.append(a)}content.append(links);
 if(episode.interruptions.length){const time=episode.interruptions[0].start_s;content.append(el('p','记录中的中断动作开始于模拟时间 '+time.toFixed(2)+' 秒。','subtle'))}
 const details=el('details');details.append(el('summary','查看实测偏好和恢复数据'),el('pre',JSON.stringify({persona:episode.persona_measurements,recovery:episode.recovery_measurements},null,2)));content.append(details);
 const key=row.clip+'|'+episode.persona+'|'+episode.stress,note=notes[key]||{status:'未复核',text:''};const controls=el('div',undefined,'notecontrols'),label=el('label','人工复核'),select=el('select');select.setAttribute('aria-label',titles[index]+' 人工复核');for(const value of ['未复核','结果合理','需要修正']){const o=el('option',value);o.value=value;select.append(o)}select.value=note.status;controls.append(label,select);content.append(controls);
 const text=el('textarea');text.placeholder='写下需要复查的时间点或问题';text.value=note.text;text.setAttribute('aria-label',titles[index]+' 复核意见');const update=()=>{notes[key]={status:select.value,text:text.value};save()};select.onchange=update;text.oninput=update;content.append(text);card.append(content);$('cards').append(card)});
}
for(const row of data.rows){const tr=el('tr'),td=el('td'),jump=el('button',String(row.clip),'jump');jump.onclick=()=>{$('clip').value=row.clip;show();window.scrollTo({top:0,behavior:'smooth'})};td.append(jump);tr.append(td);for(const ep of row.episodes){const cell=el('td');cell.append(el('span','任务+质量 '),badge(ep.results.task_quality),el('span',' / 偏好 '),badge(ep.results.persona));tr.append(cell)}tr.append(el('td',row.episodes.filter(e=>e.audit_status==='PASS').length+' / '+row.episodes.length));$('summary').append(tr)}
$('clip').onchange=show;$('prev').onclick=()=>{$('clip').selectedIndex=Math.max(0,$('clip').selectedIndex-1);show()};$('next').onclick=()=>{$('clip').selectedIndex=Math.min(data.rows.length-1,$('clip').selectedIndex+1);show()};$('pause').onclick=pause;$('play').onclick=()=>{for(const video of document.querySelectorAll('video')){video.currentTime=0;video.play().catch(()=>{})}};
$('export').onclick=()=>{const url=URL.createObjectURL(new Blob([JSON.stringify({reviewed_at:new Date().toISOString(),snapshot:data.version,notes},null,2)],{type:'application/json'}));const a=el('a');a.href=url;a.download='v2d-review-notes.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
const initial=Number(location.hash.replace('#clip-',''));if(data.rows.some(r=>r.clip===initial))$('clip').value=initial;show();
</script></body></html>'''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix',type=Path,required=True)
    p.add_argument('--artifact-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();output=a.output.resolve()
    data=collect(a.matrix,a.artifact_root,output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(HTML.replace('__DATA__',json.dumps(data,ensure_ascii=False).replace('<','\\u003c')))
    print(json.dumps({'output':str(output),'clips':len(data['rows']),'expected_episodes':data['expected'],'status':data['status']}))


if __name__=='__main__':main()
