"""Explicit saved-state control reanalysis; never a fresh rollout or model trial."""
import json,os,sys
from pathlib import Path
from signing_book_v7 import evaluate
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/claims/full_plan_20261022'
def main():
 out=BASE/'book_v7/control_evidence';out.mkdir(exist_ok=True);mapping={n:BASE/f'book_v6/controls01/{n}_attempt01' for n in ['single_open','repeated','reverse_order','wrong_thumb','mcp_folded_fingers','one_hand','wrong_path','wrong_location']}
 mapping.update(positive=BASE/'book_v7/geometry04/clearance_positive_attempt01',crossed_hands=BASE/'book_v7/geometry04/crossed_hands_attempt01',deep_overlap=BASE/'book_v6/geometry02/book_hinge_attempt01')
 for name,source in mapping.items():
  target=out/f'{name}_attempt01';target.mkdir(exist_ok=True)
  for f in ['verification.json','trace.json','replay.mp4']:
   link=target/f
   if not link.exists():link.symlink_to(os.path.relpath(source/f,target))
  if not (target/'semantic_result').exists():
   r=evaluate(target,target/'semantic_result');print(name,r['authored_task_success'],flush=True)
 (out/'reuse_manifest.json').write_text(json.dumps(dict(scope='Saved physical controls rescored under corrected BOOK7; not new model trials',sources={k:str(v) for k,v in mapping.items()}),indent=2))
if __name__=='__main__':main()
