"""CPU-only source-history direction-consistency pilot for the exact saved505.

This new DEVELOPMENT proxy never replaces original task/persona metrics. It
measures a model-selectable route, not identity, handedness or task completion.
"""
from __future__ import annotations
import argparse
import ast
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'reports/v2d_persona_small_pilot_20261114/epic'
CRITERION_SHA='2fa58b25615bc4d891bea85a895a3aa80b55942b1ede0c4d8b42ea4b667d7989'
CATALOG_SHA='aabc07924c968d18b71e418a228ee1a391c29659c9c72a2ed942f102eaf0ba78'
SNAPSHOT=ROOT/'reports/v2d_paused_summary_20261114/sample_status_700.csv'
CATALOG=ROOT/'reports/v2d_offline_persona_20261114/criteria_evidence_final.json'


def sha(raw):return hashlib.sha256(raw).hexdigest()


class Inputs:
    def __init__(self):self.hashes={}
    def raw(self,path,expected):
        path=Path(path).resolve();raw=path.read_bytes()
        if not expected or sha(raw)!=expected:raise ValueError('Evidence hash mismatch: '+str(path))
        if str(path)in self.hashes and self.hashes[str(path)]!=expected:raise ValueError('Evidence changed')
        self.hashes[str(path)]=expected;return raw
    def json(self,path,expected):return json.loads(self.raw(path,expected))
    def verify(self):
        for p,h in self.hashes.items():
            if sha(Path(p).read_bytes())!=h:raise ValueError('Evidence changed after evaluation: '+p)


def substantial_reversals(positions,fraction,minimum_progress):
    """Count hysteresis drawdowns; tiny numerical jiggle cannot accumulate."""
    if len(positions)<2 or any(type(x)not in(int,float)or not math.isfinite(x)for x in positions):
        raise ValueError('Finite measured positions required')
    if not 0<fraction<1 or not math.isfinite(minimum_progress)or minimum_progress<=0:
        raise ValueError('Positive predeclared resolution and progress required')
    span=max(positions)-positions[0]
    if span<minimum_progress:return dict(status='UNMEASURABLE_INSUFFICIENT_PROGRESS',count=None,opening_span_m=span)
    delta=fraction*span;peak=trough=positions[0];falling=False;events=[];max_drawdown=0.
    for i,q in enumerate(positions[1:],1):
        if not falling:
            peak=max(peak,q);max_drawdown=max(max_drawdown,peak-q)
            if peak-q>=delta:
                events.append(dict(index=i,preceding_peak_m=peak,first_threshold_crossing_m=q))
                falling=True;trough=q
        else:
            trough=min(trough,q);max_drawdown=max(max_drawdown,peak-trough)
            if q-trough>=delta:falling=False;peak=q
    return dict(status='MEASURED',count=len(events),events=events,opening_span_m=span,
                detector_fraction=fraction,detector_m=delta,max_drawdown_m=max_drawdown,
                max_drawdown_fraction=max_drawdown/span)


def persona_score(positions,events,criterion,minimum_progress):
    accepted=[e for e in events if e.get('result',{}).get('status')=='success']
    closing=[e['index']for e in accepted if e['action']['skill']=='close_step']
    measured=substantial_reversals(positions,criterion['reverse_excursion_fraction'],minimum_progress)
    if measured['count']is None:passed=None
    else:passed=measured['count']==criterion['expected_macro_reverse_strokes'] and not closing
    return dict(persona_constraints_pass=passed,accepted_close_step_indices=closing,measured=measured,
                sensitivity=[substantial_reversals(positions,f,minimum_progress)for f in criterion['detector_sensitivity_fractions']])


def original_task_checks(raw,config,data):
    """Run only original assertion functions on the original saved final window."""
    target=config['target_rules']['scene_relation']['joint_position']
    initial=data['initial']['measurements']['joint_position']
    final=[r['measurements']['joint_position']for r in data['final_window']]
    if any(x.get('unit')!='m'or x.get('valid')is not True for x in [initial,*final]):raise ValueError('Invalid measured drawer unit')
    if target['direction']!='increase':raise ValueError('Expected exact opening criterion')
    positions=[x['value']for x in final]
    state=SimpleNamespace(positions=positions,changes=[q-initial['value']for q in positions],target_min=target['target_min'],target_max=target['target_max'],minimum_change=target['min_change'],maximum_variation=target['max_range'])
    checks={}
    for node in ast.parse(raw).body:
        if isinstance(node,ast.FunctionDef)and node.name.startswith('test_'):
            ns={};exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'pinned_original_drawer_rule','exec'),ns)
            try:ns[node.name](state);checks[node.name]=True
            except AssertionError:checks[node.name]=False
    if set(checks)!={'test_reaches_target','test_changes_enough','test_stays_stable'}:raise ValueError('Unexpected original checks')
    return checks


def validate_annotation(criterion,annotation,manifest):
    if criterion['clip_id']!=505 or criterion['source_sample_id']!='P01_12_1'or criterion['user_id']!='P01':raise ValueError('Foreign pilot source')
    records={s['sample_id']:s for s in manifest['samples']};query=records['P01_12_1'];seen=set()
    if annotation['query']['query_video_used']or annotation['query']['query_robot_trace_read_before_annotation']:raise ValueError('Query-dependent annotation')
    if {s['sample_id']for s in annotation['supports']}!={'P01_15_19','P01_14_28'}:raise ValueError('Unexpected history set')
    for support in annotation['supports']:
        s=records[support['sample_id']]
        h=sha(json.dumps(s,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode())
        if h!=support['source_record_sha256']or s['user_id']!=query['user_id']or s['source_video_id']==query['source_video_id']or s['source_video_id']in seen:raise ValueError('History source/recording mismatch')
        if support['observed_substantial_closing_phases']!=criterion['expected_macro_reverse_strokes']:raise ValueError('Criterion contradicts annotated evidence')
        seen.add(s['source_video_id'])


def evaluate(out):
    out=Path(out)
    if out.exists():raise FileExistsError('Fresh output required')
    inputs=Inputs();criterion=inputs.json(BASE/'criterion_v1.json',CRITERION_SHA)
    annotation=inputs.json(criterion['annotation_path'],criterion['annotation_sha256'])
    manifest=inputs.json(annotation['source_manifest']['path'],annotation['source_manifest']['sha256'])
    validate_annotation(criterion,annotation,manifest)
    inputs.json(annotation['media_receipt']['path'],annotation['media_receipt']['sha256'])
    for s in annotation['supports']:
        inputs.raw(s['video_path'],s['video_sha256']);inputs.raw(s['contact_sheet'],s['contact_sheet_sha256'])
    catalog=inputs.json(CATALOG,CATALOG_SHA);snapshot=inputs.raw(SNAPSHOT,catalog['snapshot_sha256'])
    source=next(r for r in csv.DictReader(io.StringIO(snapshot.decode()))if r['clip_id']=='505')
    if source['valid']!='True'or source['dataset']!='epic_kitchens':raise ValueError('Exact saved valid505 required')
    entry=next(r for r in catalog['rows']if r['clip_id']==505);a=entry['archives'][0]
    archive=inputs.json(a['manifest'],a['manifest_sha256']);runpath=Path(source['report']);runroot=runpath.parent
    if archive['clip_id']!=505 or Path(archive['source_run_dir']).resolve()!=runroot.resolve():raise ValueError('Foreign historical archive')
    hashes={str(Path(x['original_path']).resolve()):x['source_sha256']for x in archive['files']}
    def raw(p):return inputs.raw(p,hashes[str(Path(p).resolve())])
    def read(p):return json.loads(raw(p))
    run=inputs.json(runpath,source['run_sha256']);job=runroot/'job';evidence=job/'evidence'
    ver=read(evidence/'verification.json');scene=read(evidence/'scene.json');events=read(evidence/'execution_events.json');config=read(evidence/'checker_config.json');data=read(evidence/'checker_input.json');prepared=read(job/'prepared.json');mechanism=read(run['evidence']['native_articulated_mechanism_audit'])
    for value in (ver['source_sample'],scene['source_sample'],prepared['source_sample']):
        if value['sample_id']!='P01_12_1'or value['user_id']!='P01':raise ValueError('Foreign native source')
    if config['sample']!={'dataset':'epic_kitchens','sample_id':'P01_12_1'}or scene['unit']!='m':raise ValueError('Foreign checker or units')
    if events!=ver['loop']['events']:raise ValueError('Executed events differ from native verification')
    issued={(d['request_id'],json.dumps(a,sort_keys=True))for d in ver['astra_decisions']for a in d['actions']}
    if any((e['request_id'],json.dumps(e['action'],sort_keys=True))not in issued for e in events):raise ValueError('Unrequested execution event')
    if mechanism['status']!='PASS'or not all(mechanism['checks'].values()):raise ValueError('Original physical qualification missing')
    for name,h in mechanism['input_sha256'].items():
        if hashes[str((evidence/name).resolve())]!=h:raise ValueError('Original raw physical audit binding mismatch')
    original_rule='success_check/rules/test_joint_position.py'
    rule=inputs.raw(job/original_rule,prepared['source_files'][original_rule])
    checks=original_task_checks(rule,config,data);stored={c['name']:c['passed']for c in ver['task_checker']['checks']}
    if checks!=stored or all(checks.values())!=run['task_success']:raise ValueError('Original task parity failed')
    compressed=raw(evidence/'native_steps.jsonl.gz');positions=[float(scene['initial_q'])];times=[0.];phase=[]
    with gzip.GzipFile(fileobj=io.BytesIO(compressed))as stream:
        for line in stream:
            row=json.loads(line)
            if row['kind']!='step':continue
            if row['step']!=len(positions)or not math.isfinite(row['furniture_position'])or abs(row['t']-times[-1]-1/480)>1e-8:raise ValueError('Incomplete full-rate measured drawer trace')
            positions.append(row['furniture_position']);times.append(row['t']);phase.append(row['phase'])
    if len(phase)!=mechanism['full_rate_samples']or abs(times[-1]-ver['final_sim_seconds'])>1e-8:raise ValueError('Truncated native clock')
    delta=config['target_rules']['scene_relation']['joint_position']['min_change']
    score=persona_score(positions,events,criterion,delta)
    inputs.verify();out.mkdir(parents=True)
    result=dict(schema='epic_persona_pilot.saved_score.v1',clip_id=505,source_sample_id='P01_12_1',user_id='P01',status='SCORED'if score['persona_constraints_pass']is not None else'UNMEASURABLE',criterion_version=criterion['version'],criterion_sha256=CRITERION_SHA,original_run=str(runpath),original_run_sha256=source['run_sha256'],original_task_success=run['task_success'],original_task_checks_reproduced=checks,original_physical_quality=run['physical_quality'],original_persona_success=run['persona_success'],development_persona_constraints_pass=score['persona_constraints_pass'],development_joint_task_persona_success=(run['task_success']and score['persona_constraints_pass'])if score['persona_constraints_pass']is not None else None,score=score,full_rate_samples=len(phase),measurement_hz=480,final_drawer_m=positions[-1],final_sim_seconds=times[-1],original_model_calls=len(ver['astra_decisions']),executed_skills=[e['action']['skill']for e in events],source_history_recordings=2,new_prompt_used_by_saved_actor=False,causal_personalization_demonstrated=False,identifying_or_stable_preference_claim=False,scope='Retrospective DEVELOPMENT consistency with a coarsely observed source-history route; not original benchmark persona completion.',input_sha256=inputs.hashes,scorer_sha256=sha(Path(__file__).read_bytes()),new_model_calls=0,simulations=0,replays=0,new_trials=0,original_outputs_modified=False)
    (out/'score.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    # Small derived projection only; original full native state remains in place.
    with(out/'drawer_coordinate.csv').open('w')as f:
        w=csv.writer(f);w.writerow(['t_s','drawer_m','phase'])
        w.writerow([times[0],positions[0],'authored_reset'])
        w.writerows(zip(times[1:],positions[1:],phase))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=evaluate(a.out);print(json.dumps({k:v for k,v in result.items()if k!='input_sha256'},indent=2))
