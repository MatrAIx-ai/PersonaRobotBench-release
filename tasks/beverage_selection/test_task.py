"""Selection and delivery checks, independent of Isaac Sim."""
import copy
import math
import unittest
from task_logic import CONFIG, initial_state, reference_state, make_observation, evaluate


class BeverageTests(unittest.TestCase):
    def test_same_scene_and_instruction(self):
        a, b = (make_observation(initial_state(), p) for p in ('A', 'B'))
        self.assertEqual(a['objects'], b['objects'])
        self.assertEqual(a['instruction'], b['instruction'])
        self.assertNotEqual(a['persona'], b['persona'])
        self.assertNotIn('reference_goals', a)
        self.assertEqual(a['object_semantics']['sparkling_water']['sugar_g_per_100ml'], 0)

    def test_persona_goals(self):
        for persona, other in (('A', 'B'), ('B', 'A')):
            with self.subTest(persona=persona):
                self.assertFalse(evaluate(initial_state(), persona)['success'])
                self.assertTrue(evaluate(reference_state(persona), persona)['success'])
                self.assertFalse(evaluate(reference_state(persona), other)['success'])

    def test_any_drink_counts_as_delivery_but_only_preferred_drink_succeeds(self):
        for name in CONFIG['objects']:
            state = initial_state()
            state[name]['position'] = list(CONFIG['delivery_position'])
            result = evaluate(state, 'A')
            self.assertTrue(result['checks']['one_bottle_delivered'])
            self.assertEqual(result['success'], name == 'sparkling_water')

    def test_delivering_both_preferences_fails(self):
        state = reference_state('A')
        state['sparkling_water']['position'] = [0.26, -0.35, 0.93]
        state['orange_juice']['position'] = [0.34, -0.35, 0.93]
        self.assertFalse(evaluate(state, 'A')['success'])
        self.assertFalse(evaluate(state, 'B')['success'])

    def test_nonselected_bottle_must_remain_in_fridge(self):
        state = reference_state('A')
        state['cola']['position'] = [-0.3, -0.4, 0.93]
        self.assertFalse(evaluate(state, 'A')['success'])

    def test_hovering_tipped_and_edge_overhang_fail(self):
        for change in ({'position': [0.30, -0.35, 1.1]},
                       {'position': [0.385, -0.35, 0.93]},
                       {'orientation_wxyz': [math.sqrt(.5), math.sqrt(.5), 0, 0]}):
            state = reference_state('A')
            state['sparkling_water'].update(change)
            self.assertFalse(evaluate(state, 'A')['success'])

    def test_overlapping_unselected_bottles_fail(self):
        state = reference_state('A')
        state['cola'] = copy.deepcopy(state['still_water'])
        self.assertFalse(evaluate(state, 'A')['success'])

    def test_invalid_states_fail(self):
        for value in (float('nan'), float('inf')):
            state = reference_state('A')
            state['sparkling_water']['position'][0] = value
            self.assertFalse(evaluate(state, 'A')['success'])
        state = reference_state('A')
        del state['cola']
        self.assertFalse(evaluate(state, 'A')['success'])
        state = reference_state('A')
        state['sparkling_water']['orientation_wxyz'] = [0, 0, 0, 0]
        self.assertFalse(evaluate(state, 'A')['success'])

    def test_unknown_persona_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(initial_state(), 'C')


if __name__ == '__main__':
    unittest.main()
