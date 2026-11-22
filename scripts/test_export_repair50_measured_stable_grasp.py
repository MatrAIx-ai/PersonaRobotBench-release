"""Metric software fixtures only: these are not physical positive controls."""
from pathlib import Path
import hashlib, json, tempfile, unittest
import numpy as np
from scipy.spatial.transform import Rotation
from export_repair50_measured_stable_grasp import export


class MeasuredGraspExportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        t=(np.arange(180)+1)/240;count=len(t);r=Rotation.from_rotvec(np.c_[np.zeros(count),np.zeros(count),t*.5])
        palm=np.c_[t,t*t,np.zeros(count)];center=palm+r.apply(np.tile([.1,0,.3],(count,1)))
        q=r.as_quat()[:,[3,0,1,2]]
        hand_q=np.tile([1.,0,0,0],(count,2,1));hand_q[:,1]=q
        hand_force=np.zeros((count,2,2));hand_force[1:,0,1]=2.
        observed=np.zeros((count,2,2),bool);observed[1:,0,1]=True
        self.arrays=dict(time=t,object_names=np.array(['bottom','top']),
            hand_palm_position=np.repeat(palm[:,None,:],2,axis=1),hand_palm_quaternion_wxyz=hand_q,
            position=np.repeat(center[:,None,:],2,axis=1),quaternion_wxyz=np.repeat(q[:,None,:],2,axis=1),
            hand_force=hand_force,contact_slip_observed=observed,contact_slip_speed_m_s=np.zeros((count,2,2)),
            support_clearance_m=np.full((count,2),.1),support_clearance_observed=np.ones((count,2),bool),support_force=np.zeros((count,2)))
        (self.root/'driver_snapshot.py').write_text('# Synthetic metric fixture, not a simulator run')
        self.report=dict(id=457,sample_id='synthetic_metric_fixture',status='MEASURED_PHYSICAL_CONTACT_REPLAY',
            measurement_schema='arctic_physical_state_v3',object_runtime_pose_commands=0,object_runtime_velocity_commands=0,
            external_object_forces=0,hand_object_constraints=0,collision_enabled_count=2,collision_disabled_count=0,
            driver_sha256=hashlib.sha256((self.root/'driver_snapshot.py').read_bytes()).hexdigest())
        self.binding=dict(id=457,sample_id='synthetic_metric_fixture',status='SOURCE_WINDOW_AND_OBJECT_HAND_BINDING_CANDIDATE',
            physical_outcomes_or_rewards_used=False,hand='right',logical_target='test_relation',start_seconds=.1,end_seconds=.6)
        (self.root/'binding.json').write_text(json.dumps(self.binding));self.save()

    def tearDown(self):self.temp.cleanup()

    def save(self):
        np.savez_compressed(self.root/'private_measured_trace.npz',**self.arrays)
        self.report['measured_trace_sha256']=hashlib.sha256((self.root/'private_measured_trace.npz').read_bytes()).hexdigest()
        (self.root/'report.json').write_text(json.dumps(self.report))

    def result(self):return export(self.root/'report.json',self.root/'binding.json')

    def test_common_world_translation_and_rotation_have_zero_relative_drift(self):
        result=self.result();self.assertEqual(len(result['final_window']),121)
        for snapshot in result['final_window']:
            values=snapshot['measurements']
            self.assertLess(values['hand_object_translation_drift']['value'],1e-12)
            self.assertLess(values['hand_object_rotation_drift']['value'],1e-12)
            self.assertTrue(values['contact_slip_speed']['valid'])
            self.assertEqual({v['entity_id'] for v in values.values()},{'test_relation'})

    def test_missing_active_contact_slip_remains_invalid(self):
        self.arrays['contact_slip_observed'][30,0,1]=False;self.save()
        self.assertTrue(any(not x['measurements']['contact_slip_speed']['valid'] for x in self.result()['final_window']))

    def test_object_pose_controller_cannot_claim_contact_dynamics(self):
        self.report['object_runtime_pose_commands']=1;self.save()
        with self.assertRaises(AssertionError):self.result()

    def test_corrupted_trace_is_rejected(self):
        with (self.root/'private_measured_trace.npz').open('ab') as stream:stream.write(b'corruption')
        with self.assertRaises(AssertionError):self.result()

    def test_v4_requires_matching_contact_observer_snapshot(self):
        helper=self.root/'contact_observer_snapshot.py'
        helper.write_text('# Synthetic observer fixture')
        self.report.update(measurement_schema='arctic_physical_state_v4',
            contact_observer_sha256=hashlib.sha256(helper.read_bytes()).hexdigest())
        self.save()
        self.assertEqual(len(self.result()['final_window']),121)
        helper.write_text('# Altered observer must be rejected')
        with self.assertRaises(AssertionError):self.result()


if __name__=='__main__':unittest.main()
