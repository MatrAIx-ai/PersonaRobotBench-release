"""Install authored, explicitly reviewable object criteria for 24 sports clips."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'motion_player/task_models'


def configs():
    common=dict(schema_version='sports_object_criteria_v1',threshold_origin='AUTHORED_REVIEWABLE_V1',
                max_sample_gap_s=1/60,hand_contact_N=.005,floor_contact_N=.005,
                support_contact_N=.005,min_hand_contact_s=.02,
                semantics_validated_by_human=False,upstream_success_criterion_available=False)
    specifics={
        'shoot_at_basket':dict(objects=['basketball'],ball_radius_m=.105,
                              hoop_center_m=[2.30,0,3.05],hoop_inner_radius_m=.216,
                              rim_margin_m=.005,min_shot_ascent_m=.10),
        'bounce_ball':dict(objects=['basketball'],ball_radius_m=.105,min_bounces=3,
                           min_rebound_height_m=.20,min_downward_speed_m_s=.20,
                           min_upward_speed_m_s=.20,max_cycle_s=2.),
        'tennis_bat_swing':dict(objects=['tennis_racket','tennis_ball'],
                                racket_head_local_m=[0,.13,0],min_grip_s=.30,
                                min_head_excursion_m=.35,min_rotation_rad=1.0471975512,
                                min_head_speed_m_s=.8,end_hold_s=.15,end_speed_m_s=.15,end_angular_speed_rad_s=.5,
                                requires_ball_hit=False),
        'juggle_table_tennis':dict(objects=['pingpong_ball_0','pingpong_ball_1','pingpong_ball_2'],
                                   min_catches_per_ball=2,min_airborne_s=.15,
                                   min_throw_ascent_m=.06,max_flight_s=2.,max_catch_gap_s=2.,min_airborne_overlap_s=.03),
    }
    return {g:dict(common,task_group=g,**s) for g,s in specifics.items()}


def main():
    index=json.loads((BASE/'index.json').read_text())
    for group,cfg in configs().items():
        scene=BASE/'groups'/group
        rel=f'motion_player/task_models/groups/{group}/object_success.json'
        (scene/'object_success.json').write_text(json.dumps(cfg,indent=2)+'\n',newline='\n')
        spec=json.loads((scene/'scene.json').read_text())
        spec.update(object_scoring_config=rel,object_criteria_available=True,
                    object_criteria_origin='AUTHORED_REVIEWABLE_V1')
        (scene/'scene.json').write_text(json.dumps(spec,indent=2)+'\n',newline='\n')
        for row in index['samples']:
            if row['task_group']!=group:continue
            file=BASE/'clips'/f"{row['number']:03d}"/'criteria_binding.json'
            binding=json.loads(file.read_text())
            binding.update(status='AUTHORED_OBJECT_CRITERIA',criteria_source='authored object-state scorer v1',
                           object_scoring_config=rel,evaluator='scripts/sports_object_scoring.py',
                           required_observations=['dynamic object poses and velocities','measured per-hand, floor and support contact forces',
                                                  'racket Grip-specific contact forces for tennis'],
                           note='New authored thresholds require human semantic review. Kinematic overlays are not evaluable. Physical replay is scored separately.')
            file.write_text(json.dumps(binding,indent=2)+'\n',newline='\n')
            row.update(object_criteria_available=True,object_scoring_config=rel)
    (BASE/'index.json').write_text(json.dumps(index,indent=2)+'\n',newline='\n')
    bindings=json.loads((BASE/'criteria_bindings.json').read_text())
    for row in bindings['bindings']:
        file=BASE/'clips'/f"{row['number']:03d}"/'criteria_binding.json'
        row['status']=json.loads(file.read_text())['status']
    (BASE/'criteria_bindings.json').write_text(json.dumps(bindings,indent=2)+'\n',newline='\n')
    print('Configured 4 task groups / 24 clips; no task success claim')


if __name__=='__main__':main()
