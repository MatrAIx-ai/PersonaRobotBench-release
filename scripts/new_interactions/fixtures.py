"""Synthetic scoring fixtures only: never submit these as physics rollouts."""
import copy,math

def episode(logic,persona,steps=900):
    c=logic.config;p=c['profiles'][persona];dt=c['physics_dt'];initial=logic.initial_state()
    states=[copy.deepcopy(initial) for _ in range(steps+1)];events=[]
    def contact(n,step=100,other='/World/Robot/right_hand_palm_link'):
        item=c['objects'].get(n,c['fixtures'].get(n));body=item.get('link_path',item.get('prim_path'))
        events.append(dict(time_s=step*dt,actors=[body,other],impulse_Ns=.01))
    def move(n,target,start=100,end=220):
        before=copy.deepcopy(states[start][n])
        for i in range(start,len(states)):
            u=min(1,(i-start)/max(1,end-start))
            for k,b in target.items():
                a=before[k]
                if isinstance(b,list):
                    v=[x+(y-x)*u for x,y in zip(a,b)]
                    if k=='orientation_wxyz':
                        norm=sum(x*x for x in v)**.5;v=[x/norm for x in v]
                else:v=a+(b-a)*u
                states[i][n][k]=v
    goals=logic.read_config('reference_goals.json')[persona];kind=c['kind']
    if kind=='album':
        for i in range(p['count']):move(f'leaf{i}',goals[f'leaf{i}'],100+i*100,180+i*100);contact(f'leaf{i}',120+i*100)
    elif kind=='privacy':
        for n in p['private']:move(n,goals[n],80,150);contact(n,100)
        move('cover',goals['cover'],220,320);contact('cover',240)
    elif kind=='strategy':
        if p['capture']:move('opponent',goals['opponent'],80,160);contact('opponent',100)
        move('rook',goals['rook'],220,320);contact('rook',240)
    elif kind=='domino':
        for i in range(5):
            n=f'd{p["lane"]}_{i}';move(n,goals[n],100+i*40,140+i*40)
            if i:contact(n,110+i*40,c['objects'][f'd{p["lane"]}_{i-1}']['prim_path'])
        contact(f'd{p["lane"]}_0',100)
    elif kind=='marble':
        move('deflector',goals['deflector'],80,140)
        if p['deflector']:contact('deflector',100)
        move('release',goals['release'],220,300);contact('release',240)
        move('marble',goals['marble'],270,520)
    elif kind=='seeds':
        for i in range(6):move(f'seed{i}',goals[f'seed{i}'],80+i*65,130+i*65);contact(f'seed{i}',100+i*65)
    elif kind=='case':
        move('lid',goals['lid'],80,180);contact('lid',100)
        for n in p['bolts']:move(n,goals[n],260,320);contact(n,280)
    elif kind=='winding':move('crank',goals['crank'],80,720);contact('crank',100)
    elif kind=='bank':
        if p['wall']:
            move('puck',{'position':[-.399 if p['wall']=='Left' else .399,.02,.752]},80,240)
            move('puck',goals['puck'],240,520);contact('puck',240,'/World/'+p['wall'])
        else:move('puck',goals['puck'],80,520)
        contact('puck',80);contact('puck',520,c['target_wall'])
    elif kind=='balance':
        for i in range(len(states)):
            u=min(1,max(0,(i-80)/320));a=math.radians(20)*(1-u);states[i]['beam']['joint_position']=a
            for n,x0 in [('heavy',.1),('light',.2)]:
                x=x0+(p[n]-x0)*u;z=c['fixtures']['beam']['size'][2]/2+c['objects'][n]['size'][2]/2
                states[i][n]=dict(position=[x*math.cos(a)+z*math.sin(a),0,c['fixtures']['beam']['link_initial_position'][2]-x*math.sin(a)+z*math.cos(a)],orientation_wxyz=[math.cos(a/2),0,math.sin(a/2),0])
        contact(p['move'],100)
    return [dict(time_s=i*dt,state=s) for i,s in enumerate(states)],events
