"""CPU-only middle/thumb fit for the original unassigned406 contact task.

The longer middle finger is an explicit new contact binding. No native module,
physics parameter or acceptance threshold is changed by this geometry search.
"""
import argparse
import copy
import json
from pathlib import Path
import types
from pxr import Usd
import arctic_persona_pilot as common
import arctic_g1_kinematics as ik
import arctic_native_pad_fit as pads


def middle_pair_fit(*args,**kwargs):
    # The existing pure CPU least-squares function is parameterized in an
    # isolated globals dictionary. Imported modules and native runtime remain
    # unchanged. The bound/source of the function is retained in the receipt.
    context=dict(pads.fit_native_pad_pair.__globals__)
    context['FINGER_VARIABLES']=tuple(n.replace('right_index_','right_middle_') for n in pads.FINGER_VARIABLES)
    fit=types.FunctionType(pads.fit_native_pad_pair.__code__,context,'middle_pair_fit',pads.fit_native_pad_pair.__defaults__)
    fit.__kwdefaults__=dict(pads.fit_native_pad_pair.__kwdefaults__)
    return fit(*args,**kwargs)


def search(index_geometry,out):
    original=json.loads(index_geometry.read_text())
    common.require(original['number']==406,'Exact406 baseline only')
    for key in ('source_candidate','source_scene','measured_raw_trace','original_measured_raw_trace','search_evidence'):common.verify(original[key])
    candidate=Path(original['source_candidate']['path']).parent;model,spec=ik.load_candidate(candidate)
    checker=json.loads(Path(spec['original_checker']['path']).read_text())
    common.require(set(checker['target_rules'])=={'_unassigned'},'Original task requires an explicit other contact identity')
    stage=Usd.Stage.Open(str(candidate/spec['scene']))
    features=pads.native_pad_features(stage,spec,selected='right_middle_elastomer')
    seed={n:v for n,v in spec['initial_joint_positions_rad'].items() if n.startswith('right_') and spec['joints'][n]['group']=='hand'}
    for finger in ('index','ring','pinky'):
        seed[f'right_{finger}_PIP']=1.2;seed[f'right_{finger}_DIP']=.7
    out.mkdir(parents=True,exist_ok=False);results=[]
    for row in original['results']:
        fit=middle_pair_fit(model,spec,features,row['pair']['points'],row['pair']['normals'],seed=seed,
            max_nfev=450,position_tolerance_m=.0002,normal_tolerance_rad=.025)
        results.append({**{k:copy.deepcopy(row[k]) for k in ('pair','facet_index','underside_facet','facet_area_m2')},'features':features,'fit':fit})
    receipt={'schema':'arctic.persona20.middle_thumb_cpu_fit/1','source':406,'status':'CPU_ONLY_NOT_NATIVE_QUALIFIED',
        'selected_contact_link':'right_middle_elastomer','opposing_contact_link':'right_thumb_elastomer',
        'original_task_target_unassigned':True,'original_native_limits_materials_and_checker_thresholds_unchanged':True,
        'original_module_global_mutations':False,'inputs':[common.artifact(p) for p in (index_geometry,Path(__file__),Path(pads.__file__),Path(ik.__file__))],
        'native_simulations':0,'model_calls':0,'results':results}
    common.write(out/'cpu_fit.json',receipt)
    print(json.dumps({'fits':len(results),'successes':sum(r['fit']['success'] for r in results),
                      'residuals':[(r['fit']['position_error_max_m'],r['fit']['normal_error_max_rad']) for r in results]}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();search(a.geometry.resolve(),a.out.resolve())
