"""Synthetic arithmetic fixtures only; never real-human motion replacements."""
import copy,unittest
from merge_repair50_wrist_windows import merge_records,NAMES

class MergeTests(unittest.TestCase):
    def baseline(self):return dict(schema='inferred-g1-wrists-native-times-v1',number=606,observed=False,source_motion_sha256='source',original_timestamp_sha256='clock',times_seconds=[i/30 for i in range(8)],wrist_positions_rad={name:[0.]*8 for name in NAMES})
    def fragment(self,base,window,value):
        adapter=copy.deepcopy(base)
        for i in window:adapter['wrist_positions_rad'][NAMES[0]][i]=value
        adapter['continuous_clearance_projection']=dict(window=window,fixed_finger_adapter_sha256='fixed-fingers')
        report=dict(number=606,window=window,source_arrays_or_timestamps_modified=False,untouched_nonwrist_joints=23,inferred_finger_references_unchanged=True,bounds_valid=True,rate_valid=True,source_motion_sha256='source',original_clock_sha256='clock',overlap_step_count=1,remaining_source_intervals=[6])
        return adapter,report
    def test_disjoint_native_windows_preserve_every_other_value_and_clock(self):
        b=self.baseline();merged=merge_records(b,[self.fragment(b,[1,2],.1),self.fragment(b,[5],-.1)],606)
        self.assertEqual(merged['wrist_positions_rad'][NAMES[0]],[0,.1,.1,0,0,-.1,0,0]);self.assertEqual(b['wrist_positions_rad'][NAMES[0]],[0.]*8);self.assertEqual(merged['times_seconds'],b['times_seconds'])
    def test_hidden_outside_window_edit_rejected(self):
        b=self.baseline();f=self.fragment(b,[1],.1);f[0]['wrist_positions_rad'][NAMES[1]][7]=.05
        with self.assertRaises(AssertionError):merge_records(b,[f],606)
    def test_overlapping_fragments_rejected(self):
        b=self.baseline()
        with self.assertRaises(AssertionError):merge_records(b,[self.fragment(b,[1,2],.1),self.fragment(b,[2,3],.1)],606)
    def test_clock_or_join_rate_change_rejected(self):
        b=self.baseline();f=self.fragment(b,[1],.3)
        with self.assertRaises(AssertionError):merge_records(b,[f],606)
        f=self.fragment(b,[1],.1);f[0]['times_seconds'][1]=.04
        with self.assertRaises(AssertionError):merge_records(b,[f],606)

if __name__=='__main__':unittest.main()
