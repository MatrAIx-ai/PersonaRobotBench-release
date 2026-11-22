"""Bounded independent AUTSL supports; never passed to the motor policy."""
import csv,hashlib,json,sys,zipfile,urllib.request
from pathlib import Path
from fetch_autsl_pilot import MultiHTTP, LABEL_URL, GLOSS_URL
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/claims/B12_B13_semantic_20261019/sources/autsl_independent_attempt03'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class BoundedHTTP(MultiHTTP):
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        if self.transferred+n>64*1024*1024:raise ValueError('64 MiB acquisition ceiling')
        return super().read(n)
def main():
    BASE.mkdir(exist_ok=False)
    for name,url in [('train_labels.csv',LABEL_URL),('classes.csv',GLOSS_URL)]:
        with urllib.request.urlopen(url,timeout=30) as r:data=r.read(3000000)
        (BASE/name).write_bytes(data)
    labels=list(csv.reader((BASE/'train_labels.csv').open()))
    excluded={s['sample_id'] for s in json.loads((ROOT/'manifests/autsl.json').read_text())['samples']}
    excluded_hashes={s['provenance']['sha256'] for s in json.loads((ROOT/'manifests/autsl.json').read_text())['samples']}
    selected=[]
    for cls in range(10):
        for signer in ['signer7','signer8']:
            name=next(n for n,c in labels if int(c)==cls and n.startswith(signer+'_') and n not in excluded)
            selected.append((name,cls))
    with BoundedHTTP() as remote,zipfile.ZipFile(remote) as archive:
        for name,cls in selected:
            info=next(i for i in archive.infolist() if i.filename.endswith(name+'_color.mp4'))
            # Public archive access key already documented by the original acquisition helper.
            import inspect,re
            helper=inspect.getsource(sys.modules['fetch_autsl_pilot'])
            key=re.search(r"pwd=b'([^']+)'",helper).group(1).encode()
            data=archive.read(info,pwd=key);digest=hashlib.sha256(data).hexdigest()
            assert digest not in excluded_hashes
            p=BASE/(name+'.mp4');p.write_bytes(data)
            with (BASE/'inventory.jsonl').open('a') as f:f.write(json.dumps(dict(sample_id=name,class_id=cls,sha256=digest,bytes=len(data),archive_member=info.filename,crc32=f'{info.CRC:08x}',role='independent calibration candidate; not yet linguistic/recognizer validation',query_excluded=True))+'\n')
        (BASE/'acquisition.json').write_text(json.dumps(dict(transferred_bytes=remote.transferred,ranges=remote.ranges,excluded_query_ids=sorted(excluded),labels_sha256=sha(BASE/'train_labels.csv'),classes_sha256=sha(BASE/'classes.csv')),indent=2)+'\n')
if __name__=='__main__':main()
