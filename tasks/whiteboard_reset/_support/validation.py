"""Offline composition and cross-persona evaluator validation; never physics evidence."""
import importlib
import json
from pxr import Usd, UsdGeom
from .fixtures import history
from .package_checks import checks_for


def validate_package(folder):
    m=importlib.import_module(folder+'.task_logic'); checks={}
    stage=Usd.Stage.Open(str(m.ROOT/'scenes'/f'{folder}.usda'))
    checks['scene_opens']=bool(stage)
    for n,c in m.CONFIG['objects'].items():
        prim=stage.GetPrimAtPath(c['prim_path']); checks['object_'+n]=bool(prim)
        if prim:
            pos=UsdGeom.XformCache().GetLocalToWorldTransform(prim).ExtractTranslation()
            checks['initial_'+n]=max(abs(pos[i]-c['initial_position'][i]) for i in range(3))<1e-6
    for p in m.PERSONAS:
        r=m.evaluate(history(m.ROOT),p);checks['no_action_'+p]=not r['success'] and r['metrics']['progress']==0
        goal=Usd.Stage.Open(str(m.ROOT/'scenes'/f'goal_{p}.usda'));checks['goal_opens_'+p]=bool(goal)
        for q in m.PERSONAS:
            r=m.evaluate(history(m.ROOT,p),q);checks['cross_'+p+'_'+q]=r['success']==(p==q) and r['metrics']['progress']==1
    checks.update(checks_for(m))
    report={'scope':'offline USD composition and synthetic evaluator fixtures only','checks':checks,
            'passed':sum(checks.values()),'failed':sum(not v for v in checks.values()),'runtime':'Isaac/G1 unvalidated'}
    (m.ROOT/'validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
    if not all(checks.values()): raise AssertionError(report)
    print(folder+': '+str(report['passed'])+' offline checks passed')
    return report
