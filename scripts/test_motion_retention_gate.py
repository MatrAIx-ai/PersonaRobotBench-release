import copy,unittest
from motion_retention_gate import evaluate

class RetentionTests(unittest.TestCase):
    def row(self):return {'status':'COMPARED','duration_ratio':1.1,
        'normalized_phase':{'upper_body':{'within_10deg_percent':90.,'rmse_deg':10.},'wrist_fk':{'rms_distance_cm':5.}},
        'original_clock_overlap':{'upper_body':{'rmse_deg':10.}}}
    def test_boundary_and_no_success_claim(self):
        r=evaluate(self.row());self.assertEqual(r['decision'],'KEEP_BODY_MOTION')
        self.assertTrue(r['task_success_required_separately']);self.assertEqual(r['finger_similarity'],'NOT_MEASURED')
    def test_retimed_copy_rejected(self):
        r=self.row();r['duration_ratio']=4.;self.assertEqual(evaluate(r)['decision'],'BELOW_RETENTION_GATE')
    def test_phase_similarity_cannot_hide_clock_error(self):
        r=self.row();r['original_clock_overlap']['upper_body']['rmse_deg']=30.
        self.assertFalse(evaluate(r)['checks']['original_clock'])
    def test_nonfinite_and_missing_never_pass(self):
        r=self.row();r['normalized_phase']['upper_body']['rmse_deg']=float('nan')
        self.assertEqual(evaluate(r)['decision'],'BELOW_RETENTION_GATE')
        self.assertEqual(evaluate({'status':'MISSING'})['decision'],'NOT_MEASURED')
if __name__=='__main__':unittest.main()
