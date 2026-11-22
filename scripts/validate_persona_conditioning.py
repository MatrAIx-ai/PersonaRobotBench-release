#!/usr/bin/env python3
"""Real pilot roundtrip/leakage checks; produces QC counts, never task scores."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from persona_robot_bench.datasets.registry import ADAPTERS,get_dataset
from persona_robot_bench.persona.conditioning import EpisodeSpec,ConditioningChannels,ConditioningBundle,file_sha256
from persona_robot_bench.persona.schema import PersonaSample


def main(args):
    if args.output.exists():raise FileExistsError('Validation report exists; choose a new output')
    before={name:file_sha256(ROOT/'manifests'/f'{name}.json')for name in ADAPTERS}
    rows=[]
    for name in ADAPTERS:
        ds=get_dataset(name,ROOT/'manifests'/f'{name}.json',ROOT).prepare()
        support_counts=[];past_counts=[];representations=0;profiles=set();static=set();episodes=[]
        enrichment=args.enrichment/(name+'.json')
        for sample in ds.samples.values():
            assert PersonaSample.from_dict(sample.to_dict()).to_dict()==sample.to_dict()
            original=next(r for r in ds.manifest['samples']if r['sample_id']==sample.sample_id)
            assert sample.metadata['source_index_record']==original
            candidates=tuple(s.sample_id for s in ds.samples.values()if s.semantic_action==sample.semantic_action)
            episode=EpisodeSpec(name,sample.user_id,sample.sample_id,candidates,(sample.semantic_action,),allow_same_recording=name=='actionsense')
            bundle=ds.get_episode_conditioning(episode,ConditioningChannels(static_representations=True,history_representations=True),enrichment)
            assert ConditioningBundle.from_dict(bundle.to_dict()).model_input()==bundle.model_input()
            payload=json.dumps(bundle.model_input(),ensure_ascii=False)
            assert 'source_index_records' not in payload and 'target' not in bundle.model_input()
            for sid in candidates:
                for key in ('video','motion','skeleton','smplx_body_motion','articulated_object_motion'):
                    path=ds.samples[sid].observation.get('files',{}).get(key)
                    assert not path or path not in payload,(name,sid,key)
            assert bundle.persona['latent_style'] is None
            support_counts.append(len(bundle.audit['support_ids']))
            representations+=sum(len(h['representations'])for h in bundle.persona['history'])
            profiles.update((sample.user_id,k)for k in bundle.audit['explicit_leaf_evidence'])
            static.update(r['asset']['sha256']for r in bundle.persona['static_representations'])
            past=ds.get_episode_conditioning(replace(episode,history_mode='past_only'),enrichment=enrichment)
            past_counts.append(len(past.audit['support_ids']))
            episodes.append({'sample_id':sample.sample_id,'user_id':sample.user_id,
                'support_ids':bundle.audit['support_ids'],'past_only_support_ids':past.audit['support_ids'],
                'split':sample.metadata.get('split'),'media_storage_split':sample.metadata.get('media_storage_split'),
                'source_manifest_sha256':ds.manifest_sha256})
        rows.append({'dataset':name,'samples':len(ds.samples),'support_counts':support_counts,
            'past_only_counts':past_counts,'history_morphology_references_across_episodes':representations,
            'unique_explicit_leaves':len(profiles),'unique_static_assets':len(static),
            'enrichment_file':str(enrichment.relative_to(ROOT))if enrichment.is_relative_to(ROOT)else str(enrichment),
            'enrichment_sha256':file_sha256(enrichment),'episodes':episodes})
        print(json.dumps({k:v for k,v in rows[-1].items()if k!='episodes'}),flush=True)
    after={name:file_sha256(ROOT/'manifests'/f'{name}.json')for name in ADAPTERS}
    assert before==after,'Original manifest changed'
    result={'status':'PASS_CONDITIONING_ROUNDTRIP_AND_EXCLUSION_QC','task_success':'NOT_EVALUATED',
        'samples':sum(r['samples']for r in rows),'datasets':rows,'manifest_bytes_unchanged':True,
        'source_manifest_sha256':before,'script_sha256':file_sha256(__file__),
        'limitations':['Model-input construction/QC, not trained persona prediction or primary task success.',
            'Identity-disabled channels do not anonymize history filenames or appearance.',
            'Native history motion can include shape even when the dedicated morphology channel is disabled.',
            'Past-only support is permitted only with comparable verified clocks; no cross-recording chronology inferred.',
            'Static templates require an explicitly enabled profile channel; target-derived morphology remains excluded.']}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--enrichment',type=Path,default=ROOT/'data/enrichment')
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
