"""Synthetic scorer regression fixtures, never robot motion demonstrations."""
import copy,json
from test_sports_object_scoring import fixture,blank,velocity
from sports_object_scoring import score as old_score
from sports_shot_release_v255 import score

def main():
    cases=[]
    def check(name,x,c,expected):
        before=copy.deepcopy(c);result=score(x,c);assert result['task_outcome']==expected,(name,result);assert c==before;cases.append(dict(case=name,expected=expected,actual=result['task_outcome']))
    x,c=fixture('shoot_at_basket');check('ordinary_qualified_shot',x,c,'PASS')
    transient=(abs(x['time']-.3125)).argmin();x['hand_force'][transient,0,0]=1
    assert old_score(x,c)['task_outcome']=='FAIL','Fixture must expose the old truncated release window'
    check('shot_after_brief_fingertip_recontact',x,c,'PASS')
    y=copy.deepcopy(x);y['floor_force'][transient-1,0]=1;check('floor_impact_resets_prior_hold',y,c,'FAIL')
    y=copy.deepcopy(x);y['support_force'][transient-1,0]=1;check('equipment_contact_resets_prior_hold',y,c,'FAIL')
    y=copy.deepcopy(x);y['hand_force'][:]=0;y['hand_force'][transient,0,0]=1;check('brief_touch_without_prior_sustained_hold',y,c,'FAIL')
    y=copy.deepcopy(x);y['hand_force'][:,0,0]=1;check('never_released',y,c,'FAIL')
    y=copy.deepcopy(x);y['position'][:,0,2]=4.-y['time'];velocity(y);check('downward_drop_is_not_upward_shot',y,c,'FAIL')
    y=copy.deepcopy(x);y['position'][:,0,0]+=.13;check('whole_ball_rim_clearance_still_required',y,c,'FAIL')
    y=copy.deepcopy(x);del y['floor_force'];check('missing_telemetry_still_not_evaluable',y,c,'NOT_EVALUABLE')
    y=copy.deepcopy(x);bad=copy.deepcopy(c);del bad['task_group'];check('missing_task_group_still_not_evaluable',y,bad,'NOT_EVALUABLE')
    y=copy.deepcopy(x);bad=copy.deepcopy(c);del bad['min_shot_ascent_m'];check('missing_late_path_ascent_criterion',y,bad,'NOT_EVALUABLE')
    y=copy.deepcopy(x);bad=copy.deepcopy(c);bad['hoop_center_m']=[0,0,float('nan')];check('nonfinite_hoop_center',y,bad,'NOT_EVALUABLE')
    print(json.dumps(dict(status='PASS_SYNTHETIC_SCORER_REGRESSIONS_ONLY',cases=cases,physical_robot_success_claimed=False)))
if __name__=='__main__':main()
