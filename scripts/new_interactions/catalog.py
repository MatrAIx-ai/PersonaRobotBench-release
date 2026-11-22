"""Historical interaction designs and the currently registered subset.

``catalogue`` preserves all ten designs for archived evidence and semantic tests;
operational commands use ``active_catalogue`` to avoid recreating retired tasks.
"""
from copy import deepcopy
from math import pi, sin, cos

ROBOT_ASSET='../../lamp_dimmer/assets/vendor/Isaac/Robots/Unitree/G1/g1.usd'

def obj(name,pos,size,color='teal',kind='box',mass=.06,**kw):
    return dict(prim_path='/World/Objects/'+name,initial_position=pos,
                initial_orientation_wxyz=[1,0,0,0],size=size,color=color,shape=kind,mass=mass,movable=True,**kw)
def joint(name,pos,size,axis,limits,initial=0,kind='revolute',offset=None,color='teal',**kw):
    return dict(prim_path='/World/Fixtures/'+name,link_path='/World/Fixtures/'+name+'/Link',
                joint_path='/World/Fixtures/'+name+'/Joint',type=kind,axis=axis,limits=limits,
                initial=initial,unit='rad' if kind=='revolute' else 'm',link_initial_position=pos,
                size=size,offset=offset or [0,0,0],color=color,mass=.08,friction=.10,damping=.10) | kw
def pose(p,q=None):return dict(position=p,orientation_wxyz=q or [1,0,0,0])
def jpose(v):return dict(joint_position=v)

def definition(number,slug,title,instruction,kind,description,novelty,profiles):
    return dict(task_id=number,task_type=slug,scene_name=slug,title=title,instruction=instruction,kind=kind,
        description=description,novelty=novelty,numbering='Shared Google Doc task number (Qisen), verified 2026-10-05',
        robot_asset=ROBOT_ASSET,physics_dt=1/120,robot_mount=dict(position=[0,-.70,.79],orientation_wxyz=[2**-.5,0,0,2**-.5]),
        preview_camera=dict(position=[1.65,-1.85,1.85],target=[0,0,.76],focal_length_mm=28),
        topdown_camera=dict(center_xy=[0,0],height_m=2),floor=dict(size_xy=[3,3]),fixed_base=True,
        objects={},fixtures={},regions={},profiles=profiles,goals={},table_height=.72,
        scope='Isaac Sim task environment with fixed-base G1; primitive assets; structured preference histories. No learned policy or human-video inference.')

def catalogue():
    tasks=[]
    c=definition(121,'album_page_navigation','Personalized Album Page Navigation','Turn to the page I want.','album',
        'A rigid-leaf photo album starts at its cover. Previous browsing records indicate whether the user wants the first, second or third spread. The robot turns the required leaves in order and leaves later leaves untouched.',
        'Task 13 organizes books and Task 65 arranges a reading corner. This task opens a selected spread through an ordered sequence of hinged page turns, with later-page protection.',
        {'A':dict(preference='first spread',count=1),'B':dict(preference='second spread',count=2),'C':dict(preference='third spread',count=3)})
    for i in range(3):c['fixtures'][f'leaf{i}']=joint(f'leaf{i}',[0,0,.756+(2-i)*.008],[.28,.32,.004],'Y',[-180,0],offset=[.14,0,0],color=['cream','teal','orange'][i],friction=.16)
    c['goals']={p:{f'leaf{i}':jpose(-pi if i<v['count'] else 0) for i in range(3)} for p,v in c['profiles'].items()};tasks.append(c)

    c=definition(122,'form_privacy_shield','Personalized Form Privacy Shielding','Show this form to the visitor.','privacy',
        'A form remains behind a closed presentation cover. The user history identifies address, account number, or both as private. The robot slides opaque masks over those fields before opening the cover; the name and non-private fields remain visible.',
        'Task 96 sets room curtains; Task 102 places a document for a camera. This task enforces field-specific non-disclosure throughout a masking-before-exposure sequence.',
        {'A':dict(preference='hide address',private=['address']),'B':dict(preference='hide account number',private=['account']),'C':dict(preference='hide both fields',private=['address','account'])})
    for name,y in [('address',-.08),('account',.08)]:c['fixtures'][name]=joint(name,[-.26,y,.754],[.22,.10,.012],'X',[0,.30],kind='prismatic',color='metal',friction=.08)
    c['fixtures']['cover']=joint('cover',[0,.23,.88],[.62,.42,.012],'X',[-100,0],offset=[0,-.21,0],color='blue',friction=.5)
    c['goals']={p:{**{n:jpose(.30 if n in v['private'] else 0) for n in ('address','account')},'cover':jpose(-pi/2)} for p,v in c['profiles'].items()};tasks.append(c)

    c=definition(123,'rook_strategy_move','Personalized Rook Strategy Demonstration','Show me your next move.','strategy',
        'A small strategy board has one movable blue rook, an opponent target and fixed context pieces. Demonstrated play style determines whether the robot makes a legal orthogonal capture, occupies the guard square, or advances. Captured pieces must be removed before the rook occupies their square.',
        'Task 109 varies how much of a guided tile puzzle is completed. Here one game move is always made; legality, capture handling and strategic objective determine the action.',
        {'A':dict(preference='capture the opponent',square=[.16,0],capture=True),'B':dict(preference='guard the approach',square=[0,-.16],capture=False),'C':dict(preference='advance toward the flag',square=[0,.16],capture=False)})
    c['objects']={'rook':obj('rook',[0,0,.772],[.045,.045,.064],'blue',kind='cylinder'),'opponent':obj('opponent',[.16,0,.762],[.043,.043,.044],'red',kind='cylinder')}
    c['goals']={p:{'rook':pose([*v['square'],.772]),'opponent':pose([.40,.23,.762] if v['capture'] else [.16,0,.762])} for p,v in c['profiles'].items()};tasks.append(c)

    c=definition(14,'domino_cascade_start','Personalized Domino Cascade','Start the domino show.','domino',
        'Three five-domino lanes start upright. Past choices indicate the user\'s preferred colored sequence. The robot tips only that lane\'s first domino; the remaining falls must propagate through domino-to-domino collisions, while the other lanes stay upright.',
        'Task 24 draws a pattern and Task 109 moves selected guided tiles. This task triggers an irreversible collision cascade and forbids directly knocking downstream pieces.',
        {'A':dict(preference='blue sequence',lane=0),'B':dict(preference='orange sequence',lane=1),'C':dict(preference='green sequence',lane=2)})
    for lane,x in enumerate([-.26,0,.26]):
        for i in range(5):c['objects'][f'd{lane}_{i}']=obj(f'd{lane}_{i}',[x,-.24+i*.095,.78],[.065,.014,.12],['blue','orange','green'][lane],mass=.025)
    c['goals']={p:{n:pose([o['initial_position'][0],o['initial_position'][1]+.046,.727],[2**-.5,-2**-.5,0,0]) if n.startswith(f'd{v["lane"]}_') else pose(o['initial_position']) for n,o in c['objects'].items()} for p,v in c['profiles'].items()};tasks.append(c)

    c=definition(125,'marble_run_routing','Personalized Marble Run Routing','Send the marble through my preferred route.','marble',
        'A marble waits behind a release gate above a sloped branching track. Prior play records indicate the left, middle or right collecting cup. The robot sets the physical deflector before lifting the release gate; gravity transports the marble and direct robot contact with it is forbidden.',
        'Task 66 evaluates a robot-carried object route. This task uses indirect manipulation: configure a passive track, then let gravity and contacts route an untouched marble.',
        {'A':dict(preference='left cup',deflector=.55,cup=-.23),'B':dict(preference='middle cup',deflector=0.,cup=0.),'C':dict(preference='right cup',deflector=-.55,cup=.23)})
    c['objects']['marble']=obj('marble',[0,-.235,.884],[.026,.026,.026],'orange',kind='sphere',mass=.012)
    c['fixtures']['release']=joint('release',[0,-.18,.856],[.14,.016,.06],'Z',[0,.085],kind='prismatic',color='red',friction=.12)
    c['fixtures']['deflector']=joint('deflector',[0,.03,.783],[.012,.17,.065],'Z',[-40,40],offset=[0,.03,0],color='teal',friction=.1)
    c['goals']={p:{'release':jpose(.08),'deflector':jpose(v['deflector']),'marble':pose([v['cup'],.29,.737])} for p,v in c['profiles'].items()};tasks.append(c)

    c=definition(126,'seed_sowing_pattern','Personalized Seed Sowing','Sow these seeds for me.','seeds',
        'Six rigid seed pellets and a twelve-cell planting tray are shared. The robot infers the preferred planting plan from previous trays: two spaced rows, three paired clusters, or a staggered layout. Every seed must be released into a distinct permitted cell; no seeds may be omitted or doubled in a cell.',
        'Tasks 48 and 57 place whole potted plants. This task places individual seed pellets into soil cells with occupancy, depth, release and no-double-sowing checks.',
        {'A':dict(preference='two spaced rows',cells=[0,3,4,7,8,11]),'B':dict(preference='three paired clusters',cells=[1,2,5,6,9,10]),'C':dict(preference='staggered planting',cells=[0,2,5,7,8,10])})
    c['cells']=[[x,y,.755] for x in [0,.16,.32] for y in [-.24,-.08,.08,.24]]
    for i in range(6):c['objects'][f'seed{i}']=obj(f'seed{i}',[-.34+(i%2)*.05,-.13+(i//2)*.10,.752],[.02,.02,.02],'cream',kind='sphere',mass=.006)
    c['goals']={p:{f'seed{i}':pose(c['cells'][cell]) for i,cell in enumerate(v['cells'])} for p,v in c['profiles'].items()};tasks.append(c)

    c=definition(127,'reusable_case_fastening','Personalized Reusable Case Fastening','Close the case for me.','case',
        'A rigid reusable mailer contains a protected payload and begins with its lid open and two bolts withdrawn. One user secures both bolts for transport; another uses only the left bolt for quick reopening. The lid must close before any bolt engages, and the payload must remain inside.',
        'Task 35 assists passage through a door and Task 91 varies cabinet closing speed. This task evaluates a multi-part fastening sequence and alternative retained lock states, not closing speed.',
        {'A':dict(preference='both transport bolts',bolts=['left','right']),'B':dict(preference='left bolt only for quick reopening',bolts=['left'])})
    c['objects']['payload']=obj('payload',[0,0,.767],[.16,.12,.05],'cream',mass=.10)
    c['fixtures']['lid']=joint('lid',[0,.18,.80],[.46,.35,.012],'X',[-105,0],initial=-100,offset=[0,-.175,0],color='blue',friction=.6)
    for n,x in [('left',-.17),('right',.17)]:c['fixtures'][n]=joint(n,[x,-.22,.818],[.025,.09,.018],'Y',[0,.06],kind='prismatic',color='orange',friction=.1)
    c['goals']={p:{'lid':jpose(0),**{n:jpose(.055 if n in v['bolts'] else 0) for n in ('left','right')},'payload':pose([0,0,.767])} for p,v in c['profiles'].items()};tasks.append(c)

    c=definition(128,'clockwork_winding','Personalized Clockwork Winding','Wind the mechanism for me.','winding',
        'A tabletop winding trainer starts at its index mark. Previous accepted sessions indicate one, two or three complete clockwise turns. The robot turns the crank through that many full revolutions and stops at the index; identical final crank orientation alone cannot establish completion.',
        'Task 50 scores a dimmer endpoint and Task 108 counts button presses. This task scores signed continuous revolutions, rejects reverse unwinding, and distinguishes histories with the same final orientation.',
        {'A':dict(preference='one complete turn',turns=1),'B':dict(preference='two complete turns',turns=2),'C':dict(preference='three complete turns',turns=3)})
    c['fixtures']['crank']=joint('crank',[.06,.02,.94],[.02,.02,.02],'Y',[-20,1150],color='orange',friction=.04,damping=.015)
    c['goals']={p:{'crank':jpose(2*pi*v['turns'])} for p,v in c['profiles'].items()};tasks.append(c)

    c=definition(129,'tabletop_bank_shot','Personalized Tabletop Bank Shot','Strike the puck once so it touches the yellow far wall, using my preferred route.','bank',
        'The same puck and yellow far boundary are shared on a bounded tabletop rink. Practice history indicates a direct shot, a left-wall bank or a right-wall bank. The robot supplies one brief strike and disengages. Success requires measured contact with the far wall; the side-wall contacts before that first hit determine the preferred route.',
        'Task 14 concerns returning table-tennis balls; Task 66 carries an object along a route. This is one-shot impulse control with enforced disengagement and measured bank-wall contact, not continuous transport.',
        {'A':dict(preference='direct shot',wall=None),'B':dict(preference='left bank',wall='Left'),'C':dict(preference='right bank',wall='Right')})
    c['objects']['puck']=obj('puck',[0,-.23,.752],[.045,.045,.018],'orange',kind='cylinder',mass=.025)
    c['task_revision']=2; c['target_wall']='/World/Front'
    c['goals']={p:{'puck':pose([0,.3135,.752])} for p in c['profiles']};tasks.append(c)

    c=definition(130,'beam_balance_restoration','Personalized Beam Balance Restoration','Balance this display for me. The large orange block is 200 g; the small teal block is 100 g.','balance',
        'A large orange 200 g block (8 cm cube) and a small teal 100 g block (5 cm cube) start on the same side of a tilted balance beam. One user preserves the small ornament\'s beam-relative position and moves the heavy counterweight; another preserves the heavy ornament and moves the small one. The beam must settle level with both weights genuinely supported.',
        'Task 26 arranges a serving tray around its center of mass. This task restores a freely pivoted beam to measured torque equilibrium while preserving a selected beam-relative placement throughout.',
        {'A':dict(preference='keep the small ornament fixed',move='heavy',heavy=-.10,light=.20),'B':dict(preference='keep the heavy ornament fixed',move='light',heavy=.10,light=-.20)})
    c['fixtures']['beam']=joint('beam',[0,0,.89],[.74,.17,.035],'Y',[-22,22],initial=20,color='wood',friction=.002,damping=.08,mass=.25)
    a=20*pi/180
    for n,x,m in [('heavy',.10,.20),('light',.20,.10)]:
        side=.08 if n=='heavy' else .05
        z=c['fixtures']['beam']['size'][2]/2+side/2
        c['objects'][n]=obj(n,[x*cos(a)+z*sin(a),0,c['fixtures']['beam']['link_initial_position'][2]-x*sin(a)+z*cos(a)],[side]*3,'orange' if n=='heavy' else 'teal',mass=m)
        c['objects'][n]['initial_orientation_wxyz']=[cos(a/2),0,sin(a/2),0]
    c['task_revision']=2
    c['goals']={p:{'beam':jpose(0),**{n:pose([v[n],0,c['fixtures']['beam']['link_initial_position'][2]+c['fixtures']['beam']['size'][2]/2+c['objects'][n]['size'][2]/2]) for n in ('heavy','light')}} for p,v in c['profiles'].items()};tasks.append(c)
    return deepcopy(tasks)


def active_catalogue():
    """Return registered designs with their current public task numbers."""
    from scripts.task_registry import ALL_TASKS

    numbers = {folder: number for number, _, folder in ALL_TASKS}
    active = []
    for config in catalogue():
        folder = config['scene_name']
        if folder in numbers:
            config['task_id'] = numbers[folder]
            active.append(config)
    return active
