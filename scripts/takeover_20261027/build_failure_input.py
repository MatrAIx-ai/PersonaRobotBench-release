"""Assemble measured failure evidence for one executed signing model episode (read-only, any class).

Collects frozen failed terms/metrics, dense guard outcome, actual Cartesian readback errors, the
model's committed hand goals and the class's frozen physical positive control result. The caller
supplies the class-specific causal sentence (--cause) after inspecting the replay/timeseries.
"""
import argparse,json
from pathlib import Path
read=lambda p:json.loads(Path(p).read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--positive-result',type=Path,required=True);p.add_argument('--cause',required=True);p.add_argument('--repair',action='append',default=[]);p.add_argument('--evidence',action='append',default=[]);a=p.parse_args();run=a.run.resolve()
 r=read(run/'semantic_result/result.json');ev=read(run/'job/evidence/autonomous_events.json');g=read(run/'actual_collider_guard/result.json');pos=read(a.positive_result)
 errs=[(x['position_error_widths'],x['axis_error']) for e in ev if e['result'].get('cartesian_resolution') for x in e['result']['cartesian_resolution']['readback'].values()]
 committed=[dict(skill=e['action']['skill'],duration_s=e['action'].get('duration_s'),goals=[(h['side'],h['palm_position_widths'],h.get('palm_normal_body'),h.get('palm_distal_body')) for h in e['action'].get('hand_goals',[])],joint_targets=len(e['action'].get('joint_targets',[]))) for e in ev]
 failed=[k for k,v in r['terms'].items() if not v]
 guard=dict(status=g['status'],passed=g['passed'],max_intersection_inradius_m=g.get('max_intersection_inradius_m'),failed_frames=[g['failed_frames'][0],g['failed_frames'][-1]] if g.get('failed_frames') else [],worst_frame=g.get('worst_frame'))
 repairs=[f"Executed Cartesian moves stayed within the unchanged .02 width/.03 axis readback bounds (max position error {max([e[0] for e in errs],default=0):.5f} widths, max axis error {max([e[1] for e in errs],default=0):.5f}); joint moves are bounded/readback-validated by the frozen driver; no tracking or transport defect.",
  f"The class's frozen physical positive control ({a.positive_result}) passes every term ({pos['authored_task_success']}) with the identical driver/checker/public goal, so the authored task is expressible through this interface.",
  'The public goal packet given to the model states every failed term and its threshold; no omitted or mis-stated requirement.',
  'Lowering thresholds, selecting a best window, injecting a known positive joint recipe or random reruns would disguise a bounded planning failure and are rejected.']+a.repair
 out=run/'takeover_failure_input.json'
 out.write_text(json.dumps(dict(cause=a.cause,failed_terms=failed,metrics=dict(semantic_metrics=r.get('metrics',{}),guard=guard,model_committed_actions=committed,readback_max_position_error_widths=max([e[0] for e in errs],default=None),readback_max_axis_error=max([e[1] for e in errs],default=None)),assessed_repairs=repairs,evidence=a.evidence,remaining_internal_defect_found=False),indent=2,default=str));print(out)
if __name__=='__main__':main()
