"""Create the sole authorized 433→410 cohort revision after own410 P/F/F.

This CPU-only adapter preserves every other source's frozen criterion/public
bytes and every actual result. It never chooses sources by model outcomes.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess

import arctic_persona_pilot as common

ROOT = Path(__file__).resolve().parents[1]
NATIVE = Path('/home/haichao/code/PersonaRobotBench-arctic410-primary-immutable-producer-20261114')
NATIVE_COMMIT = '55de25c5edc05cde9b60f78aaa1f2e42e42eb3d4'
PYTHON = '/home/haichao/code/PersonaRobotBench/.venv-isaac6-v2d/bin/python'
OLD_IDS = [401,406,411,412,413,414,416,418,421,425,426,432,433,439,440,447,448,456,457,465]
NEW_IDS = sorted(set(OLD_IDS) - {433} | {410})


def eligible(original, prospective, dispatch, limit, actual_root):
    """Reject speculative, foreign or outcome-selected replacement before writes."""
    common.require([r['clip_id'] for r in original['rows']] == OLD_IDS,
                   'Original frozen20 differs; no model-failure exclusion permitted')
    common.require(len(prospective['rows']) == 1 and prospective['rows'][0]['clip_id'] == 410
                   and prospective['selected20_count_changed'] is False,
                   'Exact prospective410 history contract required')
    common.require(limit['source'] == 433 and
                   limit['status'] == 'BLOCKED_UNRESOLVED_SOURCE_VS_UPSTREAM_SIMULATION_LIMIT'
                   and limit['criteria_or_limit_changed'] is False,
                   'Replacement requires retained original433 source/asset incompatibility')
    common.require(dispatch['status'] == 'PASS_FRESH_SOURCE_SPECIFIC_CONTROLS'
                   and dispatch['physical_gate'] == 'PASS_SOURCE_SPECIFIC_PHYSICAL_CONTROLS',
                   'Own410 complete native positive and matched negatives required')
    package = json.loads(common.verify(dispatch['package']).read_text())
    common.require(package['exact_source']['identity']['number'] == 410,
                   'Native qualification belongs to another source')
    common.require(not list(actual_root.glob('source410_*')) and
                   not list(actual_root.glob('source433_*')),
                   'Replacement must precede either source model attempt')
    return package


def create(original_root, prospective_root, dispatch_path, limit_path, actual_root, out):
    common.require(not out.exists(), 'Fresh output required; original selection remains immutable')
    original = json.loads((original_root/'summary.json').read_text())
    prospective = json.loads((prospective_root/'summary.json').read_text())
    dispatch = json.loads(dispatch_path.read_text())
    limit = json.loads(limit_path.read_text())
    package = eligible(original, prospective, dispatch, limit, actual_root)
    inputs = {}
    for folder in (original_root, prospective_root):
        for name in ('summary.json', 'selection.json', 'input_closure.json'):
            ref = common.artifact(folder/name); inputs[ref['path']] = ref
        for ref in json.loads((folder/'input_closure.json').read_text())['inputs']:
            common.verify(ref); inputs[ref['path']] = ref
    for ref in limit['inputs']: common.verify(ref); inputs[ref['path']] = ref
    for row in original['rows'] + prospective['rows']:
        for key in ('criterion', 'public_input'):
            common.verify(row[key]); inputs[row[key]['path']] = row[key]
    producer = subprocess.check_output(['git','rev-parse','HEAD'],cwd=NATIVE,text=True).strip()
    common.require(producer == NATIVE_COMMIT and
                   not subprocess.check_output(['git','status','--porcelain'],cwd=NATIVE),
                   'Own410 native producer must remain clean and immutable')
    controls = dispatch_path.parent/'controls_manifest.json'
    refs = json.loads(controls.read_text())
    common.require(len(refs) == 3 and {Path(x['job']).resolve() for x in refs} ==
                   {Path(x).resolve() for x in package['jobs'].values()},
                   'Control manifest differs from qualified410 package')
    for path in (dispatch_path, limit_path, controls, Path(__file__)):
        ref = common.artifact(path); inputs[ref['path']] = ref
    out.mkdir(parents=True)
    try:
        # Original native CPU scorer recomputes all P/F/F raw traces. No SDK app
        # is constructed, no physics/replay/model is invoked.
        code = ('import json,sys; from pathlib import Path; '
                'from arctic_g1_astra_policy import gate_controls; '
                'v=gate_controls(json.loads(Path(sys.argv[1]).read_text())); '
                'Path(sys.argv[2]).write_text(json.dumps(v,indent=2,allow_nan=False)+"\\n")')
        env = dict(os.environ, PYTHONPATH=str(NATIVE/'scripts')+':'+str(NATIVE),
                   PRB_ARCTIC_REGISTRY_B05='1', PRB_ARCTIC_REGISTRY_PRIMARY410='1',
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   PYTHONDONTWRITEBYTECODE='1')
        with (out/'native_cpu_gate.log').open('x') as log:
            result = subprocess.run([PYTHON,'-B','-c',code,str(controls),str(out/'native_cpu_gate.json')],
                cwd=NATIVE,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=300)
        common.require(result.returncode == 0, 'Own410 raw P/F/F recomputation failed')
        gate = json.loads((out/'native_cpu_gate.json').read_text())
        common.require(gate['status'] == 'PASS_SOURCE_SPECIFIC_PHYSICAL_CONTROLS' and
                       {r['number'] for r in gate['controls']} == {410}, 'Foreign raw control gate')
        for ref in gate['evidence']: common.verify(ref); inputs[ref['path']] = ref
        rows = [copy.deepcopy(r) for r in original['rows'] if r['clip_id'] != 433]
        rows.append(copy.deepcopy(prospective['rows'][0])); rows.sort(key=lambda r:r['clip_id'])
        for row in rows:
            folder = out/f"clip{row['clip_id']}"; folder.mkdir()
            for key, name in (('criterion','criterion.private.json'),('public_input','public_input.json')):
                previous = row[key]; shutil.copyfile(common.verify(previous),folder/name)
                row[key] = common.artifact(folder/name)
                common.require(row[key]['sha256'] == previous['sha256'], 'Frozen criterion/public bytes changed')
            source = prospective_root if row['clip_id'] == 410 else original_root
            shutil.copyfile(source/f"clip{row['clip_id']}"/'prompt.txt',folder/'prompt.txt')
            row['selection_origin'] = 'SOURCE_ELIGIBILITY_REPLACEMENT' if row['clip_id'] == 410 else 'UNCHANGED_ORIGINAL20'
        selection = {'schema':'arctic.persona20.source_selection/2','source_selection_changed':True,
            'selected_clip_ids':NEW_IDS,'original_selection':common.artifact(original_root/'selection.json'),
            'replacement':{'removed':433,'added':410,'selection_uses_model_outcomes':False,
                'reason':'Original433 raw articulation exceeds inherited upstream asset limit; exact410 recording identity and own native P/F/F now qualify a prospective route.',
                'retained433_blockage':common.artifact(limit_path),
                'own_native_controls':common.artifact(dispatch_path),
                'fresh_cpu_control_recomputation':common.artifact(out/'native_cpu_gate.json')},
            'retained_other19_criterion_and_public_bytes':True,'original_results_modified':False,
            'new_model_calls':0,'new_simulations':0}
        common.write(out/'selection.json',selection)
        common.write(out/'input_closure.json',{'inputs':list(inputs.values()),'verified':True})
        common.write(out/'summary.json',{'schema':'arctic.persona20.history_geometry/2','rows':rows,
            'candidate_count':20,'criteria_ready':20,'selection':common.artifact(out/'selection.json'),
            'input_closure':common.artifact(out/'input_closure.json'),'new_model_calls':0,'new_simulations':0,
            'outcomes_are_not_recomputed_by_selection':True})
    except BaseException as exc:
        common.write(out/'preparation_error.json',{'status':'ERROR_NO_SELECTION_PROMOTION',
            'error':type(exc).__name__+': '+str(exc),'new_model_calls':0,'new_simulations':0})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('original','prospective','control-dispatch','limit-proof','actual-root','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args()
    create(a.original.resolve(),a.prospective.resolve(),a.control_dispatch.resolve(),
           a.limit_proof.resolve(),a.actual_root.resolve(),a.out.resolve())
