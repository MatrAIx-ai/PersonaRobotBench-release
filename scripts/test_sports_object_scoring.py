"""Synthetic regression fixtures, explicitly not successful robot demonstrations."""
import copy
import json
import numpy as np
from scipy.spatial.transform import Rotation
from configure_sports_object_criteria import configs
from sports_object_scoring import score


def blank(group, seconds=4):
    c=configs()[group];t=np.arange(0,seconds,1/240);n=len(c['objects'])
    x=dict(time=t,names=np.array(c['objects']),position=np.zeros((len(t),n,3)),
           quaternion_wxyz=np.tile([1.,0,0,0],(len(t),n,1)),
           linear_velocity=np.zeros((len(t),n,3)),angular_velocity=np.zeros((len(t),n,3)),
           hand_force=np.zeros((len(t),n,2)),grip_force=np.zeros((len(t),n,2)),
           floor_force=np.zeros((len(t),n)),support_force=np.zeros((len(t),n)))
    x['position'][:,:,2]=.9
    return x,c


def velocity(x):
    x['linear_velocity']=np.gradient(x['position'],x['time'],axis=0)


def fixture(group):
    x,c=blank(group);t=x['time']
    if group=='shoot_at_basket':
        x['position'][:,0,0]=2.30
        x['position'][:,0,2]=3.+3.*(t-.3)-4.905*(t-.3)**2
        x['hand_force'][t<.3,0,0]=1
    elif group=='bounce_ball':
        x['position'][:,0,2]=.9
        for impact in [.6,1.6,2.6]:
            push=(t>=impact-.30)&(t<impact-.20)
            x['hand_force'][push,0,0]=1
            fall=(t>=impact-.2)&(t<impact)
            x['position'][fall,0,2]=.105+.6*(impact-t[fall])/.2
            hit=(t>=impact)&(t<impact+.025)
            x['floor_force'][hit,0]=1;x['position'][hit,0,2]=.105
            rise=(t>=impact+.025)&(t<impact+.225)
            x['position'][rise,0,2]=.105+.6*(t[rise]-impact-.025)/.2
            catch=(t>=impact+.225)&(t<impact+.40)
            x['position'][catch,0,2]=.705;x['hand_force'][catch,0,0]=1
    elif group=='tennis_bat_swing':
        x['grip_force'][:,0,0]=1;x['hand_force'][:,0,0]=1
        angle=np.clip((t-.3)/.5,0,1)*1.4
        x['quaternion_wxyz'][:,0]=Rotation.from_euler('z',angle[:,None]).as_quat()[:,[3,0,1,2]]
        x['position'][:,0,0]=np.clip((t-.3)/.5,0,1)*.5
    else:
        for j in range(3):
            for turn in range(3):
                start=.1+j*.15+turn*.9
                hold=(t>=start)&(t<start+.10)
                x['hand_force'][hold,j,(turn+j)%2]=1
                if turn<2:
                    flight=(t>=start+.10)&(t<start+.9)
                    u=(t[flight]-start-.10)/.8
                    x['position'][flight,j,2]=.9+.5*4*u*(1-u)
    velocity(x);return x,c


def main():
    results=[]
    def check(name,x,c,expected):
        got=score(x,c);assert got['task_outcome']==expected,(name,got)
        results.append(dict(case=name,expected=expected,observed=got['task_outcome']))
    for group in configs():
        x,c=fixture(group);check(group+'_positive_synthetic',x,c,'PASS')
        z,k=blank(group);check(group+'_no_action',z,k,'FAIL')
        z=copy.deepcopy(x);z['hand_force'][:]=0;z['grip_force'][:]=0
        check(group+'_no_measured_hand_contact',z,c,'FAIL')
        z=copy.deepcopy(x);del z['floor_force'];check(group+'_missing_force',z,c,'NOT_EVALUABLE')
        z=copy.deepcopy(x);z['position'][0,0,0]=np.nan;check(group+'_nan',z,c,'NOT_EVALUABLE')
        z=copy.deepcopy(x);z['time'][1]=z['time'][0];check(group+'_bad_clock',z,c,'NOT_EVALUABLE')
    x,c=fixture('shoot_at_basket');x['position'][:,0,0]+=.13
    check('shot_center_inside_but_ball_clips_rim',x,c,'FAIL')
    x,c=fixture('shoot_at_basket');x['position'][:,0,2]=2.5+x['time'];velocity(x)
    check('shot_upward_only',x,c,'FAIL')
    x,c=fixture('shoot_at_basket');x['hand_force'][:,0,0]=1
    check('shot_ball_never_released',x,c,'FAIL')
    x,c=fixture('bounce_ball');x['hand_force'][x['time']>.5]=0
    check('uncontrolled_drop_and_rebound',x,c,'FAIL')
    x,c=fixture('bounce_ball');x['floor_force'][:]=0
    check('bounce_trajectory_without_floor_contact',x,c,'FAIL')
    x,c=fixture('tennis_bat_swing');x['grip_force'][:]=0
    check('racket_frame_contact_is_not_grip',x,c,'FAIL')
    x,c=fixture('tennis_bat_swing');x['quaternion_wxyz'][:]=[1,0,0,0]
    check('racket_translation_without_swing',x,c,'FAIL')
    x,c=fixture('tennis_bat_swing');x['support_force'][:,0]=1
    check('racket_stays_on_stand',x,c,'FAIL')
    x,c=fixture('tennis_bat_swing');x['grip_force'][x['time']>2,0]=0
    check('racket_released_after_swing',x,c,'FAIL')
    x,c=fixture('juggle_table_tennis');x['hand_force'][:,:,0]+=x['hand_force'][:,:,1];x['hand_force'][:,:,1]=0
    check('juggle_same_hand_only',x,c,'FAIL')
    x,c=fixture('juggle_table_tennis');x['hand_force'][:,2]=0
    check('juggle_only_two_balls',x,c,'FAIL')
    x,c=fixture('juggle_table_tennis');x['floor_force'][500,1]=1
    check('juggle_dropped_ball',x,c,'FAIL')
    return dict(status='PASS',scope='Synthetic scorer regression; not physical success evidence',cases=results)


if __name__=='__main__': print(json.dumps(main(),indent=2))
