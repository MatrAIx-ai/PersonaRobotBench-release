"""Read-only host NVIDIA preflight. No driver installation, reset or service change."""
import argparse,json,re,subprocess
from pathlib import Path
from datetime import datetime,timezone

def assess(returncode,stdout,stderr,kernel_text):
 match=re.search(r'Kernel Module.*?\s(\d+\.\d+(?:\.\d+)?)\s',kernel_text)
 kernel=match.group(1) if match else None
 versions=[s.strip() for s in stdout.splitlines() if re.fullmatch(r'\d+\.\d+(?:\.\d+)?',s.strip())]
 healthy=returncode==0 and kernel is not None and bool(versions) and all(v==kernel for v in versions)
 return dict(status='PASS_NVIDIA_VERSION_PREFLIGHT' if healthy else 'EXTERNAL_GPU_PREFLIGHT_BLOCKED',healthy=healthy,kernel_version=kernel,reported_user_driver_versions=versions,nvidia_smi_exit=returncode,stdout=stdout,stderr=stderr,scope='Read-only driver/library reachability and exact version consistency. Does not replace actual isolated runtime physical controls.',required_action=None if healthy else 'System owner must restore a working compatible NVIDIA kernel/userspace installation. Worker must not reset GPU, reload modules, upgrade system packages or blindly retry simulation.')

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if a.out.exists():raise FileExistsError(a.out)
 try:r=subprocess.run(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],capture_output=True,text=True,timeout=15);code,out,err=r.returncode,r.stdout,r.stderr
 except (OSError,subprocess.TimeoutExpired) as e:code,out,err=-1,'',repr(e)
 k=Path('/proc/driver/nvidia/version');result=assess(code,out,err,k.read_text() if k.exists() else '');result['timeUTC']=datetime.now(timezone.utc).isoformat();a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2));print(result['status']);raise SystemExit(0 if result['healthy'] else 2)
if __name__=='__main__':main()
