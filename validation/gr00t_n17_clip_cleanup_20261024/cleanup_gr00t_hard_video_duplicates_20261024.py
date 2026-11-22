from pathlib import Path
import json,csv,hashlib,tarfile,os,shutil,collections,subprocess,time
r=Path('/run/user/1761608726/personarobotbench_gr00t_20261019').resolve();home=Path('/home/myid/zl00705').resolve();repo=Path('/dev/shm/personarobotbench_gr00t_20261019/repo');out=r/'clip_cleanup_inventory_20261024';out.mkdir(exist_ok=True)
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def free():return {str(p):shutil.disk_usage(p).free for p in [r,home,Path('/dev/shm')]}
report={'scope':'User-authorized100-native-task clip review and cleanup. Delete only archive-verified duplicate overview frames for failed hard18 trials and disposable installation caches. Preserve all original benchmark files, raw policy inputs/actions/native scores, immutable archives, success/near-success87 media and all human motion.','before_free_bytes':free(),'deleted_media':[],'cleaned_caches':[],'failed_verifications':[]}
protected={str(p):digest(p) for n in ['summary.json','summary.md','episodes.csv','plan.json','plan.sha256'] if (p:=r/'evaluation_final_100tasks_seed100_30s'/n).exists()}
groups=collections.defaultdict(list)
for co in r.glob('native_*'):
 if not co.is_dir() or co.is_symlink():continue
 for f in co.glob('episodes/*/overview_frames.npz'):
  d=f.parent
  if not (d/'report.json').exists():continue
  rep=json.loads((d/'report.json').read_text());score=json.loads((d/'native_score.json').read_text())
  if rep.get('task_id')==18 and not score['success'] and not score.get('checks',{}).get('one_physical_delivery',True):groups[co.name].append(f)
for name,files in sorted(groups.items()):
 try:
  dest=home/('gr00t_n17_'+name);manifest=dest/'archive_manifest.json';m=json.loads(manifest.read_text());archive=Path(m['path']).resolve();assert archive.is_relative_to(dest.resolve()) and archive.is_file() and not archive.is_symlink();assert archive.stat().st_size==m['bytes'] and digest(archive)==m['sha256']
  expected={str(f.relative_to(r)):f for f in files};found={}
  with tarfile.open(archive,'r|gz') as tf:
   for member in tf:
    if member.name not in expected:continue
    assert member.isfile();stream=tf.extractfile(member);h=hashlib.sha256()
    for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    f=expected[member.name];assert member.size==f.stat().st_size and h.hexdigest()==digest(f);found[member.name]=h.hexdigest()
  assert set(found)==set(expected)
  for member,f in expected.items():
   absolute=f.resolve();assert absolute.is_relative_to(r) and absolute.name=='overview_frames.npz' and not f.is_symlink();size=f.stat().st_size;record={'path':str(absolute),'bytes':size,'sha256':found[member],'task_id':18,'reason':'Failed physical drink delivery, deferred hard manipulation; archive-verified duplicate video frames only','retained_archive':str(archive),'archive_sha256':m['sha256'],'archive_member':member};f.unlink();assert not f.exists();report['deleted_media'].append(record)
  print('CLEANED',name,len(files),flush=True)
 except Exception as e:report['failed_verifications'].append({'cohort':name,'error':str(e)});print('SKIPPED',name,str(e),flush=True)
 (out/'cleanup_progress.json').write_text(json.dumps(report,indent=2))
# These exact roots are disposable uv package caches, not the live environments.
assert not subprocess.run(['pgrep','-af','(^|/)uv( |$)|uvx'],capture_output=True,text=True).stdout.strip()
for name in ['uv-cache','uv-video-cache']:
 p=r/name;assert p.resolve()==r/name and p.is_dir() and not p.is_symlink();count=0;logical=0
 for root,dirs,files in os.walk(p,followlinks=False):
  dirs[:]=[d for d in dirs if not (Path(root)/d).is_symlink()]
  for f in files:
   q=Path(root)/f
   if not q.is_symlink():count+=1;logical+=q.stat().st_size
 before=free();shutil.rmtree(p);assert not p.exists();report['cleaned_caches'].append({'path':str(p),'files':count,'logical_bytes_unlinked':logical,'before_free_bytes':before,'after_free_bytes':free(),'note':'Most package bytes had external hard links; logical size is not disk reclaimed.'})
for path,sha in protected.items():assert digest(Path(path))==sha
assert (r/'checkpoint/config.json').exists() and (r/'Isaac-GR00T/.venv/bin/python').exists() and (r/'isaac-env/bin/python').exists() and (r/'video-env/bin/python').exists()
report['baseline_summary_hashes_unchanged']=protected;report['after_free_bytes']=free();report['deleted_media_bytes']=sum(x['bytes'] for x in report['deleted_media']);report['deleted_media_count']=len(report['deleted_media']);report['status']='completed';(out/'cleanup_result.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ['deleted_media','baseline_summary_hashes_unchanged']},indent=2),flush=True)
