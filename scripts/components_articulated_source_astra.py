"""Source-authoritative model wrapper over unchanged505 native mechanics."""
import argparse
from pathlib import Path

from components_articulated_g1_astra import ModelEnvironment,public_spec,run_model
import native_articulated_source_equivalence as equivalent
from native_articulated505_qualification import read


class SourceEnvironment(ModelEnvironment):
    def check(self):
        from interaction_scoring import score
        view=public_spec(self.spec,self.args.clip)
        return score(view,view['config'],self.initial,self.frames)

    def observe(self):
        value=super().observe()
        value.update(source_clip_id=self.args.clip,mechanics_template_clip_id=505)
        if value['clip_id']!=self.args.clip or value['source_sample']['number']!=self.args.clip:raise ValueError('Source identity leaked across template boundary')
        return value


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--clip',type=int,choices=sorted(equivalent.SIBLINGS),required=True)
    parser.add_argument('--mode',choices=['astra'],required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--planner-spool',type=Path,required=True);parser.add_argument('--max-decisions',type=int,default=12)
    parser.add_argument('--qualification',type=Path,required=True);args=parser.parse_args();job=Path(__file__).resolve().parents[1]
    if args.qualification.resolve()!=job/'native_articulated_qualification.json':raise ValueError('Use the job-bound anchor qualification')
    proof,value=equivalent.verify_job(job,number=args.clip);source=value['target']['source_sample']
    spec=equivalent.controller_spec(proof,source,read(job/'task_config.json'))
    return run_model(args,{**proof,'source_sample':source},spec,SourceEnvironment,equivalent.EXTRAS)


if __name__=='__main__':raise SystemExit(main())
