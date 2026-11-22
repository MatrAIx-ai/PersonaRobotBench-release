import copy,unittest
import numpy as np
from source_object_conditions import score_source_objects,transformed_spec

class SourceObjectConditionsTests(unittest.TestCase):
    def fixture(self):
        obj={'kind':'box','size':[.02,.02,.02]};region=lambda x:{'min':[x-.05,-.05,-.05],'max':[x+.05,.05,.05]}
        spec={'objects':{'box':obj},'goals':{'box':{'initial_region':'source','final_region':'goal','support_id':'table'}},'regions':{'source':region(0),'goal':region(.25)},'config':{'time_window_rules':{'hold_s':.5,'max_gap_s':.1},'task_rules':{}}}
        times=np.linspace(0,1,21);frames=[{'t':float(t),'positions_m':[[0 if t==0 else .25,0,0]],'quaternions_wxyz':[[1,0,0,0]],'velocities':[[0]*6]} for t in times]
        contacts=[{'t':float(t),'support_contact_force_N':{'table':[1.]},'hand_contact_force_N':[0.]} for t in times[1:]]
        case={'object_scene_spec':spec};arrays={'target_times_seconds':times}
        return spec,case,{'paths':['/Objects/box'],'frames':frames},{'frames':contacts},arrays
    def test_support_force_is_required(self):
        args=self.fixture();self.assertEqual(score_source_objects(*args)['task_outcome'],'PASS')
        for f in args[3]['frames']:f['support_contact_force_N']['table']=[0.]
        self.assertEqual(score_source_objects(*args)['task_outcome'],'FAIL')
    def test_no_motion_and_wrong_clock_fail(self):
        args=self.fixture()
        for f in args[2]['frames']:f['positions_m']=[[0,0,0]]
        self.assertEqual(score_source_objects(*args)['task_outcome'],'FAIL')
        args=self.fixture();args[4]['target_times_seconds']=args[4]['target_times_seconds']+.001
        self.assertEqual(score_source_objects(*args)['task_outcome'],'FAIL')
    def test_missing_measurements_cannot_pass(self):
        args=self.fixture()
        for f in args[3]['frames']:f['support_contact_force_N']={}
        self.assertEqual(score_source_objects(*args)['task_outcome'],'NOT_EVALUABLE')
    def test_scene_rotation_preserves_oriented_region(self):
        spec={'regions':{'r':{'min':[-1,-2,-3],'max':[1,2,3],'frame_origin':[1,0,0],'frame_quaternion_wxyz':[1,0,0,0]}}};m=np.eye(4);m[:2,:2]=[[0,-1],[1,0]];m[:3,3]=[3,4,5]
        out=transformed_spec(spec,{'scene_only_transform':m.tolist()})
        np.testing.assert_allclose(out['regions']['r']['frame_origin'],[3,5,5]);self.assertEqual(spec['regions']['r']['frame_origin'],[1,0,0])
        legacy=transformed_spec(spec,{'scene_only_translation_m':[3,4,5]});np.testing.assert_allclose(legacy['regions']['r']['frame_origin'],[4,4,5])

if __name__=='__main__':unittest.main()
