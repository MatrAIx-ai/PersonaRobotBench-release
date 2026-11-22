"""CPU boundaries for465: no test launches a simulator or inference."""
import copy
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import b07_v2dfix_grab465 as c


BUNDLE = c.FIX / 'controls/grab465_wrong_goal_01'
PLAN = BUNDLE / 'plan_v2.private.json'


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.p = c.read(PLAN)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def check_mutation_rejected(self, mutate):
        mutate(self.p)
        path = Path(self.tmp.name) / 'plan.json'
        path.write_text(json.dumps(self.p))
        with self.assertRaises((ValueError, KeyError, FileNotFoundError)):
            c.validate(path, c.sha(path))

    def test_valid_closure(self):
        self.assertEqual(c.validate(PLAN, c.sha(PLAN))['id'], 465)

    def test_wrong_plan_pin(self):
        with self.assertRaises(ValueError):
            c.validate(PLAN, '0' * 64)

    def test_wrong_clock_rejected(self):
        self.check_mutation_rejected(lambda p: p.update(physics_hz=480))

    def test_wrong_budget_rejected(self):
        self.check_mutation_rejected(lambda p: p.update(recorded_frames=8000))

    def test_wrong_gpu_argv_rejected(self):
        self.check_mutation_rejected(lambda p: p['argv'].__setitem__(p['argv'].index('--gpu') + 1, '0'))

    def test_duplicate_flag_rejected(self):
        self.check_mutation_rejected(lambda p: p['argv'].extend(['--gpu', '6']))

    def test_missing_calibration_sidecar_rejected(self):
        runtime = Path(self.tmp.name) / 'runtime'
        import shutil
        shutil.copytree(self.p['runtime'], runtime)
        (runtime / 'calibration/calibration_snapshot.py').unlink()
        self.check_mutation_rejected(lambda p: p.update(runtime=str(runtime)))

    def test_completed_claim_without_full_artifacts_rejected(self):
        out = Path(self.tmp.name) / 'actual'
        out.mkdir()
        (out / 'episode.json').write_text(json.dumps(dict(status='MEASURED_AUXILIARY_CONTROL', id=465, model_calls=0)))
        self.p['output'] = str(out)
        with self.assertRaises((ValueError, KeyError, FileNotFoundError)):
            c.terminal(self.p)

    def test_retained_actual_positive_is_not_a_wrong_goal(self):
        out = Path(self.p['reference_episode']).parent
        e = c.read(out / 'episode.json')
        self.p['output'] = str(out)
        self.p['runtime_files']['scripts/probe_v2d_bimanual_grasp.py'] = e['driver_sha256']
        self.p['runtime_files']['scripts/run_native_audited_grab.py'] = c.sha(out / 'native_observer_entrypoint.py')
        result = c.terminal(self.p)
        self.assertEqual(result['status'], 'TECHNICALLY_COMPLETE_NOT_CONTROL_QUALIFICATION')
        self.assertFalse(result['intended_predicates_match'])

    def test_actual_owned_import_closure_without_sdk(self):
        runtime = Path(self.p['runtime'])
        sys.path[:0] = [str(runtime / 'scripts'), str(runtime)]
        try:
            for name, digest in c.read(self.p['reference_episode'])['dependency_sha256'].items():
                module = importlib.import_module(name)
                self.assertEqual(c.sha(module.__file__), digest)
            importlib.import_module('native_actuation_audit')
            self.assertNotIn('isaacsim', sys.modules)
        finally:
            del sys.path[:2]


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(BoundaryTests))
    c.save(BUNDLE / 'cpu_guard_tests.private.json', dict(
        schema='b07_v2dfix_grab465_guard_tests.v1', tests_run=result.testsRun,
        successful=result.wasSuccessful(), failures=len(result.failures), errors=len(result.errors),
        actual_old_positive_used_only_for_technical_validator=True,
        new_model_calls=0, SimulationApp_started=False, new_physics_steps=0,
        wrapper_sha256=c.sha(c.__file__), test_source_sha256=c.sha(__file__), plan_sha256=c.sha(PLAN)))
    raise SystemExit(0 if result.wasSuccessful() else 1)
