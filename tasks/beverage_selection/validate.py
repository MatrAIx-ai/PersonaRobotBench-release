"""Check scene composition, bottle geometry, selection and asset portability."""
import hashlib
import json
import sys
import unittest
from pathlib import Path
from pxr import Usd, UsdGeom

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.validate_persona_task import validate
from task_logic import CONFIG


def main():
    suite = unittest.defaultTestLoader.discover(str(ROOT), pattern='test_task.py')
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    validate(ROOT)
    report_path = ROOT / 'validation_report.json'
    report = json.loads(report_path.read_text())
    checks = report['checks']
    for layout in ('beverage_selection', 'beverage_selection_g1', 'goal_A', 'goal_B'):
        stage = Usd.Stage.Open(str(ROOT / 'scenes' / (layout + '.usda')))
        bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'])
        for name, cfg in CONFIG['objects'].items():
            prim = stage.GetPrimAtPath(cfg['prim_path'])
            size = bbox.ComputeWorldBound(prim).ComputeAlignedRange().GetSize()
            checks[layout + '_' + name + '_bounds_match'] = all(abs(size[i] - cfg['size'][i]) < .001 for i in range(3))
            texture = stage.GetPrimAtPath('/World/Looks/Label_' + name + '/Texture')
            asset = texture.GetAttribute('inputs:file').Get()
            checks[layout + '_' + name + '_label_resolves'] = bool(asset.resolvedPath) and Path(asset.resolvedPath).is_file()
        receiver = bbox.ComputeWorldBound(stage.GetPrimAtPath('/World/Receiver/Pad')).ComputeAlignedRange()
        region = CONFIG['regions']['receiver']
        checks[layout + '_receiver_matches_region'] = all(
            abs(receiver.GetMin()[i] - region['min_xy'][i]) < 1e-6 and
            abs(receiver.GetMax()[i] - region['max_xy'][i]) < 1e-6 for i in range(2)
        ) and abs(receiver.GetMax()[2] - region['surface_z']) < 1e-6
        for layer in stage.GetUsedLayers():
            if layer.realPath:
                checks[layout + '_local_' + Path(layer.realPath).name] = Path(layer.realPath).resolve().is_relative_to(ROOT)
    if not all(checks.values()):
        raise AssertionError([key for key, passed in checks.items() if not passed])
    report['passed'] = len(checks)
    report['selection_tests'] = result.testsRun
    report['scene_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT / 'scenes').glob('*.usda'))}
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    print('Passed', len(checks), 'scene checks and', result.testsRun, 'selection tests.')


if __name__ == '__main__':
    main()
