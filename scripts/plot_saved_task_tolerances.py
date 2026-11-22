#!/usr/bin/env python3
"""Plot raw saved-action sensitivity and disclose the unchanged-case denominator."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    args=p.parse_args();summary=json.loads((args.run/'summary.json').read_text())
    curve=summary['curve'];total=summary['original_all_valid_executions']
    original_total=summary['original_all_valid_task_pass']
    unchanged_count=total-curve[0]['evaluated']
    unchanged_passes=original_total-curve[0]['passed']
    rows=[dict(halvings=r['halvings'],factor=r['factor'],eligible_pass=r['passed'],eligible_count=r['evaluated'],
               eligible_rate_percent=r['rate_percent'],unchanged_other_pass=unchanged_passes,unchanged_other_count=unchanged_count,
               hypothetical_partial_adoption_pass=r['passed']+unchanged_passes,total_count=total,
               hypothetical_partial_adoption_rate_percent=100*(r['passed']+unchanged_passes)/total) for r in curve]
    with (args.run/'cohort_comparison.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    diagnosis=dict(unchanged_other_cases=unchanged_count,unchanged_other_passes=unchanged_passes,
        absolute_full_cohort_floor_if_other_cases_unchanged_percent=100*unchanged_passes/total,
        full_cohort_can_reach_38_to_42_percent_without_changing_other_cases=100*unchanged_passes/total<=42,
        partial_adoption_scope='Hypothetical hybrid only: selected 202 use scaled distances, other201 keep original scores. Not an all-cases-stricter or adopted primary metric.')
    with (args.run/'cohort_diagnosis.json').open('x') as f:json.dump(diagnosis,f,indent=2);f.write('\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    x=[r['halvings'] for r in curve]
    axes[0].plot(x,[r['rate_percent'] for r in curve],'o-',label='202 eligible saved executions')
    axes[0].plot(x,[r['hypothetical_partial_adoption_rate_percent'] for r in rows],'s--',label='403 hybrid; other 201 unchanged')
    axes[0].axhline(40,color='#666666',lw=1,ls=':',label='Requested 40% (diagnostic only)')
    axes[0].set_title('Raw tolerance sensitivity; no new actions')
    hit=summary['target_diagnosis']['first_within_band']
    if hit:
        axes[0].annotate(f"1/{2**hit['halvings']}: {hit['rate_percent']:.2f}%\n({hit['passed']}/{hit['evaluated']})",
                         (hit['halvings'],hit['rate_percent']),xytext=(hit['halvings']+1,hit['rate_percent']+12),
                         arrowprops=dict(arrowstyle='->',color='#444444'))
    for dataset in sorted({g['dataset'] for g in curve[0]['by_dataset']}):
        data=[next(g for g in r['by_dataset'] if g['dataset']==dataset) for r in curve]
        axes[1].plot(x,[g['rate_percent'] for g in data],marker='.',label=f"{dataset} (n={data[0]['evaluated']})")
    axes[1].set_title('Per-dataset eligible cohorts')
    for ax in axes:
        ax.set(xlabel='Number of halvings k (multiplier = 2⁻ᵏ)',ylabel='Task pass rate (%)',ylim=(-3,103),xticks=range(0,13,2))
        ax.grid(alpha=.2);ax.legend(fontsize=8,loc='best')
    fig.suptitle('Exploratory threshold tuning — no validated benchmark standard selected',fontsize=12)
    fig.savefig(args.run/'tolerance_curve.svg');fig.savefig(args.run/'tolerance_curve.png',dpi=180)
    svg=args.run/'tolerance_curve.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')


if __name__=='__main__':main()
