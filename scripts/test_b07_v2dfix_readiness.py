"""Boundary regressions: evaluation delivery must never grant data readiness."""
import copy
import hashlib
import pathlib
import tempfile
import unittest
from b07_v2dfix_readiness import ACTUAL, GATES, derive


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = pathlib.Path(self.tmp.name) / 'review.json'
        p.write_text('test fixture, not actual benchmark acceptance')
        self.ref = {'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
        self.row = {'persona_status': 'N/A', 'persona_reason_codes': ['NO_CRITERIA'],
                    'persona_specific_reason_ref': self.ref,
                    'historical_model_outcomes': {'Task': 'FAIL', 'PhysicalQuality': 'FAIL'},
                    'historical_evaluation_delivery_complete': True,
                    'gates': {k: {'status': 'PASS', 'reviewer': 'schema-test-only',
                                  'scope': 'fixture only', 'evidence': [self.ref],
                                  'actual_measurement_qualified': True,
                                  'source_or_model_success_claimed': False} for k in GATES}}

    def test_task_fail_does_not_reject_reviewed_task_data(self):
        self.assertEqual(derive(self.row)['data_status'], 'READY_TASK_ONLY')

    def test_any_missing_gate_blocks_ready_despite_delivery_and_na(self):
        for key in GATES:
            row = copy.deepcopy(self.row)
            del row['gates'][key]
            self.assertEqual(derive(row)['data_status'], 'NEEDS_EVIDENCE', key)

    def test_control_claim_requires_actual_role_qualification(self):
        for key in ACTUAL:
            for field, value in [('actual_measurement_qualified', False),
                                 ('source_or_model_success_claimed', True)]:
                row = copy.deepcopy(self.row)
                row['gates'][key][field] = value
                self.assertEqual(derive(row)['data_status'], 'NEEDS_EVIDENCE')

    def test_changed_artifact_revokes_ready(self):
        pathlib.Path(self.ref['path']).write_text('changed')
        self.assertEqual(derive(self.row)['data_status'], 'NEEDS_EVIDENCE')

    def test_persona_na_needs_reasons(self):
        self.row['persona_reason_codes'] = []
        self.assertEqual(derive(self.row)['data_status'], 'NEEDS_EVIDENCE')

    def test_personalized_needs_behavioral_review(self):
        self.row['persona_status'] = 'QUALIFIED'
        self.assertEqual(derive(self.row)['data_status'], 'NEEDS_EVIDENCE')

    def test_personalized_count_and_scope_cannot_be_faked(self):
        self.row['persona_status'] = 'QUALIFIED'
        review = {'reviewed': True, 'reviewer': 'schema-test-only',
                  'scope': 'fixture only', 'qualified_criteria_count': 1,
                  'evidence': self.ref}
        self.row['persona_behavioral_qualification_review'] = review
        self.assertEqual(derive(self.row)['data_status'], 'READY_PERSONALIZED')
        for invalid in [True, 1.5, float('nan'), '1', None, 0, -1]:
            review['qualified_criteria_count'] = invalid
            self.assertEqual(derive(self.row)['data_status'], 'NEEDS_EVIDENCE')
        review['qualified_criteria_count'] = 1
        del review['scope']
        self.assertEqual(derive(self.row)['data_status'], 'NEEDS_EVIDENCE')

    def test_explicit_data_problem_is_not_hidden_as_model_fail(self):
        self.row['gates']['scene_asset_and_interface']['status'] = 'NEEDS_REPAIR'
        self.assertEqual(derive(self.row)['data_status'], 'NEEDS_REPAIR')


if __name__ == '__main__':
    unittest.main()
