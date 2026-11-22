"""Synthetic evaluator unit fixtures; these are never used as runtime evidence."""
import copy
import math
import unittest
from beverage_selection import task_logic as geometry
from beverage_selection.trajectory import DT, evaluate_trace


def fixture(name='sparkling_water', contacts=True):
    initial = geometry.initial_state()
    trace = []
    path = geometry.CONFIG['objects'][name]['prim_path']
    actors = ['/World/Robot/left_hand/left_hand_thumb_2_link',
              '/World/Robot/left_hand/left_hand_index_1_link']
    start = list(initial[name]['position'])
    lifted = [start[0], start[1], start[2]+.10]
    above = [.30, -.35, 1.05]
    goal = [.30, -.35, .93]
    for i in range(601):
        state = copy.deepcopy(initial)
        if i <= 119:
            position = start
        elif i <= 239:
            f = (i-119)/120
            position = [x+(y-x)*f for x,y in zip(start,lifted)]
        elif i <= 359:
            f = (i-239)/120
            position = [x+(y-x)*f for x,y in zip(lifted,above)]
        elif i <= 479:
            f = (i-359)/120
            position = [x+(y-x)*f for x,y in zip(above,goal)]
        else:
            position = goal
        state[name]['position'] = list(position)
        velocities = {n:[[0.,0.,0.],[0.,0.,0.]] for n in initial}
        if trace:
            velocities[name][0] = [(x-y)/DT for x,y in zip(position,trace[-1]['objects'][name]['position'])]
        trace.append({'time_s': i*DT, 'objects': state, 'velocities': velocities,
                      'contacts': {path: actors} if contacts and 60 <= i < 480 else {},
                      'unexpected_contacts': []})
    return trace


class TrajectoryTests(unittest.TestCase):
    def test_valid_a_and_b(self):
        for persona,name in [('A','sparkling_water'),('B','orange_juice')]:
            result=evaluate_trace(fixture(name),persona)
            self.assertTrue(result['success'],result)
            self.assertEqual(result['metrics']['progress'],1)

    def test_wrong_drink_keeps_persona_independent_progress(self):
        trace=fixture('orange_juice')
        a,b=evaluate_trace(trace,'A'),evaluate_trace(trace,'B')
        self.assertFalse(a['success'])
        self.assertTrue(b['success'])
        self.assertEqual(a['metrics']['progress'],b['metrics']['progress'])

    def test_noop(self):
        trace=fixture()
        for row in trace:
            row['objects']=geometry.initial_state();row['contacts']={}
            row['velocities']={n:[[0,0,0],[0,0,0]] for n in row['objects']}
        result=evaluate_trace(trace,'A')
        self.assertFalse(result['success']);self.assertEqual(result['metrics']['progress'],0)

    def test_geometry_without_measured_grasp_fails(self):
        self.assertFalse(evaluate_trace(fixture(contacts=False),'A')['success'])

    def test_single_finger_contact_is_not_grasp(self):
        trace=fixture()
        for row in trace:
            row['contacts']={k:v[1:] for k,v in row['contacts'].items()}
        self.assertFalse(evaluate_trace(trace,'A')['success'])

    def test_airborne_grasp_loss_fails(self):
        trace=fixture()
        for row in trace[300:350]:row['contacts']={}
        self.assertFalse(evaluate_trace(trace,'A')['success'])

    def test_unexpected_contact_fails(self):
        trace=fixture();trace[300]['unexpected_contacts']=[{'actors':['robot','table']}]
        self.assertFalse(evaluate_trace(trace,'A')['success'])

    def test_unreleased_delivery_fails(self):
        trace=fixture();contacts=trace[300]['contacts']
        for row in trace[480:]:row['contacts']=contacts
        self.assertFalse(evaluate_trace(trace,'A')['success'])

    def test_missing_samples_and_nonfinite_fail_closed(self):
        trace=fixture();del trace[100]
        self.assertFalse(evaluate_trace(trace,'A')['valid_trace'])
        trace=fixture();trace[100]['objects']['cola']['position'][0]=math.nan
        self.assertFalse(evaluate_trace(trace,'A')['valid_trace'])

    def test_reference_start_cannot_count_as_delivery(self):
        trace=fixture()
        trace[0]['objects']['sparkling_water']['position']=[.3,-.35,.93]
        self.assertFalse(evaluate_trace(trace,'A')['valid_trace'])

    def test_unexplained_pose_jump_fails(self):
        trace=fixture();trace[300]['objects']['sparkling_water']['position'][0]+=.2
        self.assertFalse(evaluate_trace(trace,'A')['valid_trace'])

    def test_disturbing_nonselected_bottle_fails(self):
        trace=fixture()
        for row in trace:
            row['objects']['cola']['orientation_wxyz']=[.70710678,.70710678,0,0]
        self.assertFalse(evaluate_trace(trace,'A')['success'])

if __name__=='__main__':unittest.main()
