import copy,unittest
from pathlib import Path
from scripts.new_interactions.catalog import catalogue
from scripts.new_interactions.logic import InteractionLogic
from scripts.repository_paths import repository_path
from scripts.new_interactions.fixtures import episode
ROOT=Path(__file__).resolve().parents[2]

class TaskSemantics(unittest.TestCase):
    def test_all_preference_cases_and_cross_persona_negatives(self):
        for c in catalogue():
            logic=InteractionLogic(repository_path('tasks/'+c['scene_name'], ROOT))
            for p in logic.personas:
                with self.subTest(task=c['scene_name'],persona=p):
                    trace,events=episode(logic,p);r=logic.score_trace(trace,events,p)
                    self.assertTrue(r['success'],r)
                    self.assertEqual(r['progress'],1.)
                    self.assertEqual(sum(r['per_persona'].values()),1,r)
    def test_initial_poses_and_endpoint_only_are_not_completion(self):
        for c in catalogue():
            logic=InteractionLogic(repository_path('tasks/'+c['scene_name'], ROOT));initial=logic.initial_state()
            trace=[dict(time_s=i/120,state=copy.deepcopy(initial)) for i in range(121)]
            self.assertFalse(logic.score_trace(trace,[],'A')['success'],c['scene_name'])
            for p in logic.personas:
                trace,events=episode(logic,p)
                self.assertFalse(logic.score_trace(trace,[],p)['success'])
                self.assertFalse(logic.score_trace([trace[-1]],events,p)['success'])
    def test_privacy_cannot_be_repaired_after_early_exposure(self):
        logic=InteractionLogic(repository_path('tasks/form_privacy_shield', ROOT));trace,events=episode(logic,'A')
        trace[50]['state']['cover']['joint_position']=-1.4
        self.assertFalse(logic.score_trace(trace,events,'A')['success'])
    def test_unselected_domino_violation_cannot_be_repaired(self):
        logic=InteractionLogic(repository_path('tasks/domino_cascade_start', ROOT));trace,events=episode(logic,'A')
        trace[150]['state']['d1_0']['orientation_wxyz']=[.707,-.707,0,0]
        self.assertFalse(logic.score_trace(trace,events,'A')['success'])
    def test_wrong_wall_does_not_count_as_a_bank(self):
        logic=InteractionLogic(repository_path('tasks/tabletop_bank_shot', ROOT));trace,events=episode(logic,'B')
        for e in events:e['actors']=[v.replace('/World/Left','/World/Right') for v in e['actors']]
        self.assertFalse(logic.score_trace(trace,events,'B')['success'])
    def test_extra_turn_is_not_hidden_by_identical_endpoint(self):
        logic=InteractionLogic(repository_path('tasks/clockwork_winding', ROOT));trace,events=episode(logic,'C')
        self.assertFalse(logic.score_trace(trace,events,'A')['success'])
    def test_nonfinite_or_sparse_history_fails(self):
        logic=InteractionLogic(repository_path('tasks/seed_sowing_pattern', ROOT));trace,events=episode(logic,'A')
        trace[100]['state']['seed0']['position'][0]=float('nan')
        self.assertFalse(logic.score_trace(trace,events,'A')['success'])
        trace,events=episode(logic,'A');trace[100]['time_s']+=.1
        self.assertFalse(logic.score_trace(trace,events,'A')['success'])
    def test_policy_observation_does_not_reveal_private_identity(self):
        for c in catalogue():
            logic=InteractionLogic(repository_path('tasks/'+c['scene_name'], ROOT));state=logic.initial_state();obs=logic.make_observation(state,'A')
            self.assertFalse({'persona','current_user','target','evaluator'}&set(obs))
            obs['evidence']['history'][0]['accepted']=False
            self.assertTrue(logic.personas['A']['history'][0]['accepted'])

    def test_bank_requires_causal_target_contact_not_endpoint(self):
        logic=InteractionLogic(repository_path('tasks/tabletop_bank_shot', ROOT))
        for p in logic.personas:
            trace,events=episode(logic,p)
            target=next(e for e in events if '/World/Front' in e['actors'])
            self.assertFalse(logic.score_trace(trace,[e for e in events if e is not target],p)['success'])
            for bad_time in (0.,float('nan'),trace[-1]['time_s']+1):
                bad=copy.deepcopy(events);next(e for e in bad if '/World/Front' in e['actors'])['time_s']=bad_time
                self.assertFalse(logic.score_trace(trace,bad,p)['success'])
            # Post-target side-wall rebounds do not change the completed route.
            later=copy.deepcopy(target);later.update(time_s=6.,actors=[logic.config['objects']['puck']['prim_path'],'/World/Right' if p=='B' else '/World/Left'])
            self.assertTrue(logic.score_trace(trace,events+[later],p)['success'])
            # A bank after (or simultaneous with) the target must not count.
            if p!='A':
                for t in (target['time_s'],target['time_s']+.1):
                    bad=copy.deepcopy(events);next(e for e in bad if '/World/'+logic.config['profiles'][p]['wall'] in e['actors'])['time_s']=t
                    self.assertFalse(logic.score_trace(trace,bad,p)['success'])
            # Contact target followed by resting elsewhere on the rink is valid.
            for i in range(521,len(trace)):
                trace[i]['state']['puck']['position'][1]=.3135-min(.4,(i-520)*.0015)
            self.assertTrue(logic.score_trace(trace,events,p)['success'])

    def test_bank_rejects_continuous_push_or_recontact(self):
        logic=InteractionLogic(repository_path('tasks/tabletop_bank_shot', ROOT));trace,events=episode(logic,'A')
        strike=next(e for e in events if '/World/Robot/right_hand_palm_link' in e['actors'])
        for t in (strike['time_s']+.3,6.):
            extra=copy.deepcopy(strike);extra['time_s']=t
            self.assertFalse(logic.score_trace(trace,events+[extra],'A')['success'])

    def test_revised_collision_geometry_and_beam_hinge(self):
        import math
        from pxr import Usd,UsdPhysics,UsdGeom
        bank=Usd.Stage.Open(str(repository_path('tasks/tabletop_bank_shot/scenes/tabletop_bank_shot.usda', ROOT)))
        self.assertFalse(bank.GetPrimAtPath('/World/Goal'))
        self.assertTrue(bank.GetPrimAtPath('/World/Front').HasAPI(UsdPhysics.CollisionAPI))
        beam=Usd.Stage.Open(str(repository_path('tasks/beam_balance_restoration/scenes/beam_balance_restoration.usda', ROOT)))
        c=InteractionLogic(repository_path('tasks/beam_balance_restoration', ROOT)).config;f=c['fixtures']['beam']
        j=UsdPhysics.RevoluteJoint(beam.GetPrimAtPath(f['joint_path']))
        self.assertEqual(list(map(str,j.GetBody0Rel().GetTargets())),['/World/Fixtures/beam/Anchor'])
        self.assertTrue(beam.GetPrimAtPath('/World/Fixtures/beam/AnchorJoint').IsA(UsdPhysics.FixedJoint))
        # Beam corners clear the table even at both travel limits.
        for a in f['limits']:
            bottom=f['link_initial_position'][2]-f['size'][0]/2*abs(math.sin(math.radians(a)))-f['size'][2]/2*math.cos(math.radians(a))
            self.assertGreater(bottom,c['table_height']+.005)
        for n in ('heavy','light'):
            scale=beam.GetPrimAtPath(c['objects'][n]['prim_path']+'/Shape').GetAttribute('xformOp:scale').Get()
            for got,want in zip(scale,c['objects'][n]['size']):self.assertAlmostEqual(got,want,places=6)

    def test_balance_different_sizes_have_correct_support_and_torque(self):
        import math
        logic=InteractionLogic(repository_path('tasks/beam_balance_restoration', ROOT));c=logic.config
        self.assertEqual(c['objects']['heavy']['size'],[.08]*3)
        self.assertEqual(c['objects']['light']['size'],[.05]*3)
        self.assertEqual(c['objects']['heavy']['mass'],2*c['objects']['light']['mass'])
        for n in ('heavy','light'):
            o=c['objects'][n];x,y,z=o['initial_position'];a=math.radians(c['fixtures']['beam']['initial'])
            self.assertAlmostEqual(x*math.sin(a)+(z-c['fixtures']['beam']['link_initial_position'][2])*math.cos(a)-o['size'][2]/2,c['fixtures']['beam']['size'][2]/2)
        for p in logic.personas:
            trace,events=episode(logic,p);goal=logic.read_config('reference_goals.json')[p]
            self.assertAlmostEqual(sum(c['objects'][n]['mass']*goal[n]['position'][0] for n in ('heavy','light')),0.)
            for n in ('heavy','light'):
                for dz in (-.03,.03):
                    bad=copy.deepcopy(trace);bad[-1]['state'][n]['position'][2]+=dz
                    score=logic.score_trace(bad,events,p)
                    self.assertFalse(score['checks']['both_weights_supported'])
                    self.assertFalse(score['success'])
            keep='light' if c['profiles'][p]['move']=='heavy' else 'heavy'
            trace[120]['state'][keep]['position'][0]+=.04
            self.assertFalse(logic.score_trace(trace,events,p)['checks']['preferred_ornament_preserved'])

if __name__=='__main__':unittest.main()
