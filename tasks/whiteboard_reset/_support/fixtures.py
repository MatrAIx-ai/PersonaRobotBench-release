"""Synthetic kinematic fixtures ONLY. No controller imports this module.

Transitions are authored snapshots, not dynamically feasible robot rollouts.
They exercise measurement predicates and must never enter execution datasets.
"""
import copy
from .common import initial, read


def sample(config, time=0.):
    state=initial(config)
    for n,c in config['objects'].items(): state[n]['dimensions_m']=c['size'][:]
    s={'time_s':time,'objects':state,'contacts':[]}
    if 'mark_cells' in config: s['opacity']={n:[1.]*len(v) for n,v in config['mark_cells'].items()}
    return s


def touch(s,body,other,force=1.,point=None,normal=(0,0,1)):
    s['contacts'].append({'body':body,'other':other,'force_n':force,
                          'point':list(point or s['objects'][body]['position']),'normal':list(normal)})


def history(root,persona=None,units=None):
    config=read(root,'task.json'); goals=read(root,'reference_goals.json')
    s=sample(config); trace=[copy.deepcopy(s)]
    def emit():
        s['time_s']=round(len(trace)*.05,8); trace.append(copy.deepcopy(s))
    if persona is None:
        for _ in range(12): emit()
        return trace
    keep=config['arrangements'][persona]; targets=[n for n in config['mark_cells'] if n not in ('header',keep)]
    for n in targets[:3 if units is None else min(units,3)]:
        for i,p in enumerate(config['mark_cells'][n]):
            s['objects']['eraser']['position']=p[:]; s['contacts']=[]; touch(s,'eraser','board',point=p)
            s['opacity'][n][i]=0.; emit()
    s['contacts']=[]
    if units is None or units==4:
        s['objects']['eraser']['position']=config['regions']['holder']['center']; touch(s,'eraser','holder')
    for _ in range(9): emit()
    return trace
