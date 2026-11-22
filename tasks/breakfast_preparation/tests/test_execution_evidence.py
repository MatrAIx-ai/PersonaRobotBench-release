import copy
import unittest
from tasks.breakfast_preparation.task_logic import initial_state, reference_state
from tasks.breakfast_preparation.execution_evidence import summarize_execution

class ExecutionEvidenceTests(unittest.TestCase):
    def trace(self):
        initial=initial_state(); lifted=copy.deepcopy(initial)
        lifted['muffin']['position'][2]+=.10
        events=[{'actors':['/World/Objects/muffin', '/World/Robot/left_hand/left_hand_'+finger+'_link'], 'impulse_Ns':.01}
                for finger in ['thumb_2','index_1']]
        return [{'step':0,'objects':initial,'contacts':[]}] + [
            {'step':i+1,'objects':{**copy.deepcopy(lifted), 'muffin':{**copy.deepcopy(lifted['muffin']), 'position':[-.22+i*.012, .04-i*.012, lifted['muffin']['position'][2]]}},'contacts':copy.deepcopy(events)} for i in range(20)
        ] + [{'step':21,'objects':reference_state('A'),'contacts':[]}]

    def test_lift_then_push_rejected(self):
        rows=self.trace()
        for row in rows[1:-1]:
            row['objects']['muffin']['position'][:2]=rows[0]['objects']['muffin']['position'][:2]
        self.assertFalse(summarize_execution(rows,'muffin',1/120)['physical_transfer_verified'])

    def test_native_lift_and_delivery(self):
        result=summarize_execution(self.trace(),'muffin',1/120)
        self.assertTrue(result['physical_transfer_verified'])
        self.assertGreater(result['max_bottom_lift_m'],.09)

    def test_goal_fixture_does_not_prove_execution(self):
        rows=[{'step':0,'objects':reference_state('A'),'contacts':[]}]
        self.assertFalse(summarize_execution(rows,'muffin',1/120)['physical_transfer_verified'])

    def test_push_without_thumb_is_not_grasp(self):
        rows=self.trace()
        for row in rows:row['contacts']=[e for e in row['contacts'] if 'thumb' not in str(e)]
        self.assertFalse(summarize_execution(rows,'muffin',1/120)['physical_transfer_verified'])

    def test_missing_physics_steps_rejected(self):
        rows=self.trace();rows[5]['step']=8
        with self.assertRaises(ValueError):summarize_execution(rows,'muffin',1/120)

if __name__=='__main__':unittest.main()
