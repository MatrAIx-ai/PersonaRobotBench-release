import copy
import unittest
from tasks.product_photography.task_logic import initial_state,reference_state,CONFIG
from tasks.product_photography.execution_evidence import bilateral,summarize_execution

class CameraExecutionTests(unittest.TestCase):
    def trace(self):
        first=initial_state();goal=reference_state('A');rows=[];dt=CONFIG['physics_dt']
        for step in range(181):
            state=copy.deepcopy(first);f=min(1,step/60)
            state['camera']['position']=[a+f*(b-a) for a,b in zip(first['camera']['position'],goal['camera']['position'])]
            state['camera']['orientation_wxyz']=goal['camera']['orientation_wxyz'] if step else first['camera']['orientation_wxyz']
            events=[{'actors':['/World/Objects/camera',f'/World/Robot/left_hand/left_hand_{finger}_1_link'],'impulse_Ns':.01} for finger in ('thumb','index')] if step else []
            velocity=[(b-a)/(60*dt) for a,b in zip(first['camera']['position'],goal['camera']['position'])] if step<60 else [0,0,0]
            rows.append({'step':step,'objects':state,'contacts':events,'contact_events':[{**e,'type':'persist','colliders':['camera',e['actors'][1]]} for e in events],'runtime':{'camera':{'linear_velocity':velocity,'angular_velocity':[0,0,0]}}})
        return rows
    def jitter_trace(self,lin_range,ang_range,spike_steps=(),spike_lin=.3,seed=7):
        """Held-at-target hold whose per-step speeds replay the recorded PhysX
        grasp-jitter scale (native task019_C s0100 trace: held-camera per-step
        linear median 0.0264 m/s / p90 0.0453, angular median 0.176 rad/s /
        p90 0.396; the object stays on target while never settling)."""
        import random,math
        rng=random.Random(seed);rows=self.trace();dt=CONFIG['physics_dt']
        goal=rows[60]['objects']['camera'];gw=goal['orientation_wxyz']
        for row in rows[70:]:
            step=row['step'];sign=1 if step%2 else -1
            lin=spike_lin if step in spike_steps else rng.uniform(*lin_range)
            ang=rng.uniform(*ang_range)
            # Alternating half-amplitudes make measured per-step speeds match the draws.
            offset=sign*lin*dt/2
            row['objects']['camera']['position']=[goal['position'][0]+offset,*goal['position'][1:]]
            c,s=math.cos(sign*ang*dt/4),math.sin(sign*ang*dt/4)
            w,x,y,z=gw;row['objects']['camera']['orientation_wxyz']=[c*w-s*y,c*x-s*z,c*y+s*w,c*z+s*x]
        return rows
    def drift_tail(self,speed):
        """Parked-at-target hold that then drifts monotonically at `speed` m/s
        for the final 0.5 s. Total wander stays inside the pose-success ball
        (0.025 m/s * 0.5 s = 12.5 mm < position_tolerance_m), so readiness
        holds and the displacement budget is what must reject the drift."""
        rows=self.trace();dt=CONFIG['physics_dt']
        for row in rows[120:]:
            row['objects']['camera']['position'][1]+=speed*(row['step']-120)*dt
        return rows
    def drop_tail(self):
        """Established hold, then the camera is dropped: free fall from the
        held pose (monotonic displacement, speeds quickly transport-scale)."""
        rows=self.trace();dt=CONFIG['physics_dt']
        for row in rows[120:]:
            t=(row['step']-120)*dt
            row['objects']['camera']['position'][2]-=4.905*t*t
        return rows
    def tilt_tail(self,rate):
        """Parked hold that then tilts monotonically at `rate` rad/s about the
        world z axis for the final 0.5 s. The tilt stays inside the aim
        tolerance, so readiness holds; the 0.5 s rotation must exceed the
        angular hold budget to fail."""
        import math
        rows=self.trace();dt=CONFIG['physics_dt']
        for row in rows[120:]:
            ang=rate*(row['step']-120)*dt
            w,x,y,z=row['objects']['camera']['orientation_wxyz']
            c,s=math.cos(ang/2),math.sin(ang/2)
            row['objects']['camera']['orientation_wxyz']=[c*w-s*z,c*x-s*y,c*y+s*x,c*z+s*w]
        return rows
    def test_recorded_jitter_scale_hold(self):
        """A bilaterally grasped, lifted, on-target camera jittering exactly at the
        measured native grasp scale must still verify the 0.5 s hold."""
        rows=self.jitter_trace((.02,.055),(.15,.65),spike_steps=(71,),spike_lin=.065)
        self.assertTrue(summarize_execution(rows,'A',CONFIG['physics_dt'])['physical_hold_verified'])
    def test_slow_drift_within_pose_tolerance_is_not_a_hold(self):
        """0.025 m/s drift for the last 0.5 s wanders 12.5 mm — inside the
        15 mm pose-success ball, outside the 0.5 s displacement budget
        (linear_speed_limit_m_s * hold_duration_s = 10 mm)."""
        rows=self.drift_tail(.025)
        self.assertFalse(summarize_execution(rows,'A',CONFIG['physics_dt'])['physical_hold_verified'])
    def test_steer3_slow_drift_0p06_is_not_a_hold(self):
        """STEER-3 case: 0.06 m/s drift = 30 mm over the 0.5 s hold."""
        rows=self.drift_tail(.06)
        self.assertFalse(summarize_execution(rows,'A',CONFIG['physics_dt'])['physical_hold_verified'])
    def test_drop_is_not_a_hold(self):
        rows=self.drop_tail()
        self.assertFalse(summarize_execution(rows,'A',CONFIG['physics_dt'])['physical_hold_verified'])
    def test_slow_tilt_within_pose_tolerance_is_not_a_hold(self):
        """0.16 rad/s tilt for the last 0.5 s turns 4.59 deg — inside the
        aim tolerance, outside the angular hold budget
        (angular_speed_limit_rad_s * hold_duration_s = 0.075 rad)."""
        rows=self.tilt_tail(.16)
        self.assertFalse(summarize_execution(rows,'A',CONFIG['physics_dt'])['physical_hold_verified'])
    def test_measured_pickup_and_hold(self):
        self.assertTrue(summarize_execution(self.trace(),'A',CONFIG['physics_dt'])['physical_hold_verified'])
    def test_sleeping_grasp_remains_until_lost(self):
        rows=self.trace()
        for row in rows[100:]:
            row['contacts']=[];row['contact_events']=[]
        self.assertTrue(summarize_execution(rows,'A',CONFIG['physics_dt'])['physical_hold_verified'])
    def test_hold_duration_counts_intervals(self):
        # Original strict timing: the transit leg is gross motion, so the
        # first settled sample is step 61; the 0.5 s hold (61 samples) then
        # completes at step 121 -> 121 fails, 122 passes (unchanged boundary).
        rows=self.trace();dt=CONFIG['physics_dt']
        self.assertFalse(summarize_execution(rows[:121],'A',dt)['physical_hold_verified'])
        self.assertTrue(summarize_execution(rows[:122],'A',dt)['physical_hold_verified'])
    def test_contact_lifecycle_without_load_is_not_pickup(self):
        rows=self.trace()
        for row in rows:row['contacts']=[]
        self.assertFalse(summarize_execution(rows,'A',CONFIG['physics_dt'])['physical_hold_verified'])
    def test_thumb_loss_breaks_sleeping_hold(self):
        rows=self.trace()
        rows[100]['contact_events']=[{**rows[100]['contact_events'][0],'type':'lost'}]
        for row in rows[101:]:
            row['contacts']=[];row['contact_events']=[]
        self.assertFalse(summarize_execution(rows,'A',CONFIG['physics_dt'])['physical_hold_verified'])
    def test_losing_one_collider_keeps_other_contact(self):
        from tasks.product_photography.contacts import CameraContactPairs
        pairs=CameraContactPairs();events=self.trace()[1]['contact_events']
        extra={**events[0],'colliders':['camera_lens',events[0]['actors'][1]]}
        pairs.update([*events,extra]);self.assertTrue(pairs.grasped())
        pairs.update([{**events[0],'type':'lost'}]);self.assertTrue(pairs.grasped())
        pairs.update([{**extra,'type':'lost'}]);self.assertFalse(pairs.grasped())
    def test_reported_zero_velocity_cannot_hide_motion(self):
        rows=self.trace()
        for row in rows[100:]:
            row['objects']['camera']['position'][0]+=.005 if row['step']%2 else -.005
            row['runtime']['camera']['linear_velocity']=[0,0,0]
        self.assertFalse(summarize_execution(rows,'A',CONFIG['physics_dt'])['physical_hold_verified'])
    def test_velocity_is_derived_from_pose(self):
        import math
        from tasks.product_photography.execution_evidence import measured_velocities
        a=initial_state();b=copy.deepcopy(a)
        b['camera']['position'][0]+=.1
        b['camera']['orientation_wxyz']=[math.cos(.1),0,0,math.sin(.1)]
        v,w=measured_velocities(a,b,.1)
        self.assertAlmostEqual(v[0],1.)
        self.assertAlmostEqual(w[2],2.)
        b['camera']['orientation_wxyz']=[-x for x in b['camera']['orientation_wxyz']]
        self.assertAlmostEqual(measured_velocities(a,b,.1)[1][2],2.)
    def test_reported_zero_angular_velocity_cannot_hide_rotation(self):
        import math
        rows=self.trace()
        for row in rows[100:]:
            w,x,y,z=row['objects']['camera']['orientation_wxyz']
            a=.01 if row['step']%2 else -.01
            c,s=math.cos(a/2),math.sin(a/2)
            row['objects']['camera']['orientation_wxyz']=[c*w-s*z,c*x-s*y,c*y+s*x,c*z+s*w]
            row['runtime']['camera']['angular_velocity']=[0,0,0]
        self.assertFalse(summarize_execution(rows,'A',CONFIG['physics_dt'])['physical_hold_verified'])
    def test_wrong_view_rejected(self):
        self.assertFalse(summarize_execution(self.trace(),'B',CONFIG['physics_dt'])['physical_hold_verified'])
    def test_release_breaks_final_hold(self):
        rows=self.trace();rows[-1]['contacts']=[];rows[-1]['contact_events']=[{**e,'type':'lost'} for e in rows[-1]['contact_events']]
        self.assertFalse(summarize_execution(rows,'A',CONFIG['physics_dt'])['physical_hold_verified'])
    def test_missing_steps_rejected(self):
        rows=self.trace();del rows[30]
        with self.assertRaises(ValueError):summarize_execution(rows,'A',CONFIG['physics_dt'])
    def test_pose_fixture_is_not_pickup(self):
        rows=self.trace()
        for row in rows:row['objects']=reference_state('A')
        self.assertFalse(summarize_execution(rows,'A',CONFIG['physics_dt'])['physical_hold_verified'])
    def test_both_fingers_same_hand_and_positive_load(self):
        events=self.trace()[1]['contacts'];self.assertTrue(bilateral(events))
        events[0]['actors'][1]=events[0]['actors'][1].replace('left','right')
        self.assertFalse(bilateral(events))
        events[0]['actors'][1]=events[0]['actors'][1].replace('right','left');events[0]['impulse_Ns']=0
        self.assertFalse(bilateral(events))

if __name__=='__main__':unittest.main()
