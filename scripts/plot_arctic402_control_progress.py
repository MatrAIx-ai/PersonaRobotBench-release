"""Plot hash-bound native control measurements without adding model trials."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(record):
    path = Path(record['path'])
    if path.stat().st_size != record['bytes'] or sha(path) != record['sha256']:
        raise ValueError('Changed measured evidence: '+str(path))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--terminal',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(); terminal=json.loads(args.terminal.read_text())
    if (terminal['original_task_outcome']!='PASS' or terminal['model_calls']!=0
            or terminal['qualified_model_route'] is not False):
        raise ValueError('Expected the explicitly auxiliary402 control receipt')
    trace=checked(terminal['trace'])
    diagnosis_path=checked(terminal['independent_replay'])
    diagnosis=json.loads(diagnosis_path.read_text())
    ledger=checked(diagnosis['feedback_ledger'])
    with gzip.open(trace,'rt') as stream:
        rows=[json.loads(line) for line in stream]
    if len(rows)!=10536 or any(not r['valid'] or any(r['object_sleep_states'].values()) for r in rows):
        raise ValueError('Expected the complete measured run08 trace')
    feedback=[x for x in map(json.loads,ledger.read_text().splitlines()) if x.get('kind')=='measured_contact_feedback']
    t=np.array([r['t'] for r in rows]);q=np.array([r['q_rad'] for r in rows]);v=np.array([r['qdot_rad_s'] for r in rows])
    ft=np.array([r['time_s'] for r in feedback]);reference=np.array([r['reference']['angle_rad'] for r in feedback]);force=np.array([r['selected_normal_force_N'] for r in feedback])
    if not all(np.isfinite(x).all() for x in (t,q,v,ft,reference,force)) or np.any(np.diff(t)<=0):
        raise ValueError('Nonfinite or unordered measured plot data')
    args.out.mkdir(parents=True,exist_ok=False)
    fig,axes=plt.subplots(3,1,figsize=(13,8),sharex=True,layout='constrained')
    fig.suptitle('ARCTIC402: continuous-contact controller completes the open–hold–close goal\nAuxiliary control PASS · 0 model calls · Astra interface still under development',fontsize=14)
    axes[0].plot(t,q,color='#235c96',label='Measured hinge angle')
    axes[0].plot(ft,reference,'--',color='#596675',label='Authored controller target')
    axes[0].axhline(np.pi/2,color='#7a8792',ls=':',label='Original open threshold')
    axes[0].axhline(np.pi/20,color='#b0b8bf',ls=':',label='Original closed threshold')
    for stage in terminal['raw_score']['stages']:
        axes[0].axvspan(stage['start_s'],stage['end_s'],color='#319978',alpha=.18)
    axes[0].set_ylabel('Hinge angle (rad)');axes[0].legend(loc='upper left',ncol=2,fontsize=9)
    axes[1].plot(ft,force,color='#218367',label='Measured selected pad/lid normal force')
    axes[1].axhline(.5,color='#7a8792',ls=':',label='Original transition contact threshold')
    axes[1].set_ylabel('Normal force (N)');axes[1].legend(loc='upper left',fontsize=9)
    axes[2].plot(t,v,color='#9b5939',label='Measured hinge speed')
    axes[2].axhline(0,color='#bac1c8',lw=.7);axes[2].set_ylabel('Hinge speed (rad/s)')
    axes[2].set_xlabel('Simulation time (s)');axes[2].legend(loc='upper left',fontsize=9)
    for ax in axes:ax.grid(alpha=.17);ax.set_xlim(0,44)
    fig.supxlabel('10,536 native callbacks retained. Shaded bands: checker hold windows.\nNo source-persona, source-use semantics or complete body-contact certification.',fontsize=10)
    png=args.out/'arctic402-positive.png';svg=args.out/'arctic402-positive.svg'
    fig.savefig(png,dpi=180);fig.savefig(svg);plt.close(fig)
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    receipt=dict(schema='v2d.auxiliary_control_figure.v1',status='HASH_BOUND_AUXILIARY_PASS_FIGURE',
        terminal_sha256=sha(args.terminal),trace_sha256=sha(trace),feedback_sha256=sha(ledger),
        producer_sha256=sha(__file__),model_calls=0,new_simulations=0,valid_model_executions=0,
        auxiliary_executions=1,original_task_outcome='PASS',frames=len(rows),
        png=dict(path=str(png.resolve()),bytes=png.stat().st_size,sha256=sha(png)),
        svg=dict(path=str(svg.resolve()),bytes=svg.stat().st_size,sha256=sha(svg)))
    (args.out/'figure.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(args.out/'figure.json')


if __name__=='__main__':main()
