"""Bounded post-hoc common-distance-factor analysis of saved official actions.

Zero inference, simulation or replay. Stop at the first measured Task rate below
40%, or after six additional halvings. All curve points, original scores and
numeric thresholds remain visible; no source-specific threshold selection.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import types

from v2d_task_precision import ROOT, ArchiveInputs, load_policy, metric
from v2d_action_archive import load_archive


def sha(raw):return hashlib.sha256(raw).hexdigest()

def write(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


class Cached:
    def __init__(self,inputs):self.inputs=inputs;self.values={}
    @property
    def hashes(self):return self.inputs.hashes
    def read(self,path,expected=None,historical=False):
        key=(str(path),expected,historical)
        if key not in self.values:self.values[key]=self.inputs.read(path,expected,historical)
        return self.values[key]
    def raw(self,*a,**kw):return self.inputs.raw(*a,**kw)
    def verify(self):self.inputs.verify()


class Refs:
    def __init__(self,inputs):self.inputs=inputs
    def read(self,ref):return self.inputs.read(ref['path'],ref['sha256'])


def captured_json(path,expected=None):
    p=Path(path);raw=p.read_bytes()
    if expected is not None and sha(raw)!=expected:raise ValueError('Changed bound input: '+str(p))
    return json.loads(raw),dict(path=str(p.resolve()),sha256=sha(raw))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=ROOT/'manifests/v2d_release/official_v2d_20261114.json')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv);out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    release,release_ref=captured_json(a.manifest)
    policy,_,helper=load_policy('v2d_task_precision32_v1')
    historical,_=captured_json(ROOT/policy['calibration_manifest'],policy['calibration_manifest_sha256'])
    historical={(r['clip_id'],r['source_run_sha256']):r for r in historical['rows']}
    modules=[];source_refs={}
    for name in ('v2d_task_extra_distance_v2','v2d_task_extra_material_distance_v2'):
        path=ROOT/'scripts'/f'{name}.py';raw=path.read_bytes();source_refs[str(path.relative_to(ROOT))]=sha(raw)
        module=types.ModuleType(name);module.__file__=str(path);exec(compile(raw,str(path),'exec'),module.__dict__)
        module.configure(helper,.5);modules.append(module)
    rows=[]
    for entry in release['rows']:
        old=entry['metrics'];run=None;inputs=None;adapter=old.get('adapter');module=helper
        if entry['dataset']=='arctic':
            inputs=Cached(helper.Inputs());module=modules[1];adapter='arctic_translation'
        elif old.get('archive'):
            archive=load_archive(old['archive']);inputs=Cached(ArchiveInputs(archive,helper));run=json.loads(archive.read_bytes('run.json'))
            if sha(archive.read_bytes('run.json'))!=old['source_run_sha256']:raise ValueError('Foreign archive episode')
        elif adapter:
            inputs=Cached(helper.Inputs(old['precision_input_sha256']));ref=entry['reference']['source_run'];run=inputs.read(ref['path'],ref['sha256'])
        elif (entry['clip_id'],old.get('source_run_sha256')) in historical:
            candidates=[(path,h)for path,h in historical[(entry['clip_id'],old['source_run_sha256'])]['input_sha256'].items()if path.endswith('/manifest.json')]
            if len(candidates)!=1:raise ValueError('Ambiguous historical archive')
            path,h=candidates[0];captured_json(path,h);archive=load_archive(Path(path).parent)
            inputs=Cached(ArchiveInputs(archive,helper));raw=archive.read_bytes('run.json')
            if sha(raw)!=old['source_run_sha256']:raise ValueError('Foreign historical run')
            run=json.loads(raw)
        if not adapter and run is not None:
            adapter=modules[0].extra_adapter(run,inputs,entry['dataset']);module=modules[0]
        rows.append(dict(entry=entry,run=run,inputs=inputs,adapter=adapter,module=module))
    previous,_=captured_json(ROOT/'reports/v2d_distance_half_20261114/task02/sample_results.json')
    previous={r['clip_id']:r for r in previous}
    curves=[];last=None
    for exponent in range(1,8):
        factor=2.**-exponent;helper.FACTOR=factor/16
        for m in modules:m.configure(helper,factor)
        scored=[]
        for item in rows:
            entry=item['entry'];old=entry['metrics'];adapter=item['adapter'];detail=None;error=None
            value=old['task_success_original']
            try:
                if adapter:
                    detail=(item['module'].rescore_official_row(entry,Refs(item['inputs']))if entry['dataset']=='arctic'
                            else getattr(item['module'],adapter)(item['run'],item['inputs']))
                    value=old['task_success_original'] and detail['modified_checker_success']
            except (OSError,ValueError,KeyError,TypeError,IndexError,StopIteration) as exc:
                value=False if old['task_success_original'] is False else None;error=str(exc)
            if exponent==1 and previous[entry['clip_id']]['task_success'] is not None and value is not previous[entry['clip_id']]['task_success']:
                raise ValueError('Fixed previous extra policy changed for '+str(entry['clip_id']))
            scored.append(dict(clip_id=entry['clip_id'],dataset=entry['dataset'],source_run_sha256=old.get('source_run_sha256'),
                task_success_original=old['task_success_original'],task_success_previous=old['task_success'],
                task_success=value,adapter=adapter,precision_checks=detail,status='PRECISION_UNAVAILABLE'if error else'PRECISION_EVALUATED'if adapter else'ORIGINAL_UNCHANGED',reason=error,
                policy_factor_relative_to_previous=factor,original_four_factor=factor/16,
                extra_original_factor=factor,precision_input_sha256=dict(item['inputs'].hashes)if item['inputs']else{}))
        summary=dict(factor_relative_to_previous=factor,original_four_multiplier=factor/16,extra_multiplier=factor,
            total_rows=len(scored),primary=metric(scored,'task_success'),
            by_dataset={ds:metric([r for r in scored if r['dataset']==ds],'task_success')for ds in sorted(release['dataset_counts'])},
            unknown_ids=[r['clip_id']for r in scored if r['task_success'] is None],
            changed_vs_previous_ids=[r['clip_id']for r in scored if r['task_success'] is not r['task_success_previous']],
            numeric_precision_warning='Thresholds below measurement resolution are not independently qualified. Numeric thresholds for every applicable source are retained; no physical-feasibility claim.',
            parameter_search=True,new_model_calls=0,new_simulations=0,new_replays=0)
        write(out/f'factor_{exponent:02d}_rows.json',scored);write(out/f'factor_{exponent:02d}_summary.json',summary)
        curves.append(summary);last=scored
        print(json.dumps({'factor':factor,'primary':summary['primary'],'unknown':summary['unknown_ids']}),flush=True)
        if summary['primary']['evaluated']==170 and summary['primary']['rate_percent']<40:break
    for item in rows:
        if item['inputs']:item['inputs'].verify()
    selected=curves[-1];reached=selected['primary']['evaluated']==170 and selected['primary']['rate_percent']<40
    result=dict(status='TARGET_REACHED_POSTHOC_DEVELOPMENT_ONLY'if reached else'TARGET_NOT_REACHED_WITHIN_BOUNDED_FACTORS',
        manifest=release_ref,curve=curves,selected_factor=selected['factor_relative_to_previous'],selected_primary=selected['primary'],
        selected_rows=f'factor_{len(curves):02d}_rows.json',parameter_search=True,per_sample_tuning=False,
        held_out_performance=False,threshold_search_requested=True,source_sha256=source_refs,
        new_model_calls=0,new_simulations=0,new_replays=0,original_artifacts_modified=False,
        code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    result['source_sha256']['scripts/analyze_v2d_task_distance_sensitivity.py']=sha(Path(__file__).read_bytes())
    write(out/'summary.json',result)
    return 0

if __name__=='__main__':raise SystemExit(main())
