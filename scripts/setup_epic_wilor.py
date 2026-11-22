#!/usr/bin/env python3
"""Reproduce the isolated, CPU-verified WiLoR runtime; never install Torch.

Run with system Python. Uses the existing baseline Python and uv, downloads only
three pinned public inference assets, and links the already licensed MANO files.
All checks set CUDA_VISIBLE_DEVICES='' and do not process dataset media.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import urllib.request

from wilor_runtime import MODEL_REVISION, WEIGHT_HASHES, sha256, verify_assets

SOURCES = {
    "warmshao/WiLoR-mini": (
        "ebec42f94c389070cdd7dda6fd1bf0b4a659c960",
        "b4ae138eda8ea8a413f92df7d126ef1eb2437993b99c9086ae2efa460fb4f5d9"),
    "mattloper/chumpy": (
        "580566eafc9ac68b2614b64d6f7aaa84eebb70da",
        "51253baf90c79a14d69ed4ad911da48e194a6ccad160db80dd7c6cae5e7d14cf"),
    "lixiny/manotorch": (
        "a2a70c591f91551078b7bb2af9b5d9f275b626e0",
        "38beea246546fddda0128dfbbe297bfc2df6f4b7999ef45c338e1a6b6b52b94a"),
}
DEPENDENCIES = """
numpy==1.26.4 opencv-python==4.10.0.84 smplx==0.1.28
ultralytics==8.1.34 yacs==0.1.8 einops==0.8.1 roma==1.5.4
scikit-image==0.25.2 matplotlib==3.10.8 seaborn==0.13.2 psutil==7.2.2
py-cpuinfo==9.0.0 thop==0.1.1.post2209072238 dill==0.4.1
wheel==0.46.3 setuptools==80.9.0 pip==25.3 contourpy==1.3.2
cycler==0.12.1 fonttools==4.61.1 kiwisolver==1.4.9 pyparsing==3.3.2
python-dateutil==2.9.0.post0 lazy-loader==0.4 imageio==2.37.3
tifffile==2025.5.10 omegaconf==2.3.0 hydra-core==1.3.2
antlr4-python3-runtime==4.9.3
""".split()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--cpu-load", action="store_true",
                        help="Also construct both MANO layers and full WiLoR/YOLO on CPU.")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    runtime = repo / "data/v2d/epic_kitchens/wilor_runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    baseline = repo / ".venv-v2d"
    envdir = repo / ".venv-epic-wilor"
    python = envdir / "bin/python"
    uv = repo / ".tools/bin/uv"
    weights = runtime / "weights"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               YOLO_CONFIG_DIR=str(runtime / "yolo_config"))

    def run(argv, **kwargs):
        return subprocess.run([str(x) for x in argv], cwd=repo, env=env,
                              check=True, **kwargs)

    baseline_info = json.loads(run([baseline / "bin/python", "-c",
        "import torch,json; print(json.dumps({'version':torch.__version__,"
        "'path':torch.__file__, 'cuda':torch.version.cuda}))"],
        capture_output=True, text=True).stdout)
    if baseline_info["version"] != "2.14.0+cu130":
        raise RuntimeError("This reproducible runtime was verified only against Torch 2.14/cu130")
    baseline_hash = sha256(Path(baseline_info["path"]).parent / "version.py")

    if not args.verify_only:
        for side in ("RIGHT", "LEFT"):
            path = repo / f"data/raw/licensed_models/mano_v1_2/models/MANO_{side}.pkl"
            if sha256(path) != WEIGHT_HASHES[path.name]:
                raise ValueError("Licensed MANO hash mismatch")
        source_paths = []
        for github, (revision, expected) in SOURCES.items():
            name = github.split("/")[-1] + "-" + revision
            archive = runtime / (name + ".tar.gz")
            if not archive.exists():
                urllib.request.urlretrieve(f"https://codeload.github.com/{github}/tar.gz/{revision}", archive)
            if sha256(archive) != expected:
                raise ValueError(f"Source archive mismatch: {github}")
            source = runtime / name
            if not source.exists():
                with tarfile.open(archive) as stream:
                    for member in stream.getmembers():
                        if (member.name.startswith("/") or ".." in Path(member.name).parts
                                or member.issym() or member.islnk()):
                            raise ValueError(f"Unsafe archive entry: {member.name}")
                    stream.extractall(runtime)
            source_paths.append(source)
        run([baseline / "bin/hf", "download", "warmshao/WiLoR-mini",
             "pretrained_models/wilor_final.ckpt", "pretrained_models/detector.pt",
             "pretrained_models/mano_mean_params.npz", "--revision", MODEL_REVISION,
             "--local-dir", weights, "--max-workers", "2"])
        for side in ("RIGHT", "LEFT"):
            link = weights / "pretrained_models" / f"MANO_{side}.pkl"
            target = repo / f"data/raw/licensed_models/mano_v1_2/models/MANO_{side}.pkl"
            if not link.exists():
                link.symlink_to(target.resolve())
        verify_assets(weights)
        if not envdir.exists():
            run([uv, "venv", "--python", baseline / "bin/python", envdir])
        site = envdir / "lib/python3.10/site-packages"
        if not site.is_dir():
            raise RuntimeError("Existing target is not the expected Python3.10 environment")
        (site / "shared_v2d_baseline.pth").write_text(
            str((baseline / "lib/python3.10/site-packages").resolve()) + "\n")
        run([uv, "pip", "install", "--python", python, "--no-deps", *DEPENDENCIES])
        run([uv, "pip", "install", "--python", python, "--no-deps",
             "--no-build-isolation", *source_paths])
        v2d = repo.parent / "video_to_data/reconstruction/modules"
        run([uv, "pip", "install", "--python", python, "--no-deps",
             "--no-build-isolation", "-e", v2d / "v2d_common",
             "-e", v2d / "v2d_wilor/lib"])

    env["HF_HUB_OFFLINE"] = "1"
    assets = verify_assets(weights)
    code = '''
import importlib.metadata as md,json,sys,time
from pathlib import Path
import torch,numpy,cv2
sys.path.insert(0,'scripts')
from wilor_runtime import load_pipeline
from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import WiLorHandPose3dEstimationPipeline
from manotorch.manolayer import ManoLayer
from v2d.wilor.lib._wilor import run_wilor_detect
r={'status':'PASS_IMPORT_ONLY','torch_version':torch.__version__,'torch_path':torch.__file__,
   'numpy_version':numpy.__version__,'cv2_version':cv2.__version__, 'gpu_used':False,
   'actual_media_processed':False,'packages':{x.metadata['Name']:md.version(x.metadata['Name']) for x in md.distributions()},
   'imported_modules':['wilor_mini','manotorch','v2d.wilor.lib._wilor']}
if sys.argv[1]=='load':
 start=time.monotonic()
 for side in ['right','left']:
  layer=ManoLayer(side=side,mano_assets_root='data/raw/licensed_models/mano_v1_2',use_pca=False,flat_hand_mean=True)
  out=layer(torch.zeros(1,48))
  assert tuple(out.verts.shape)==(1,778,3) and torch.isfinite(out.verts).all()
 original=torch.load
 pipe=load_pipeline(sys.argv[2],device='cpu')
 assert torch.load is original
 assert str(next(pipe.wilor_model.parameters()).device)=='cpu'
 r.update(status='PASS_CPU_MODEL_LOAD',cpu_load_seconds=time.monotonic()-start,
          mano_fk_sides=['right','left'],mano_vertices_per_hand=778,
          wilor_parameters=sum(p.numel() for p in pipe.wilor_model.parameters()))
Path(sys.argv[3]).write_text(json.dumps(r,indent=2)+'\\n')
print(r['status'])
'''
    check_json = runtime / "cpu_validation.json"
    with (runtime / "cpu_validation.log").open("w") as log:
        run([python, "-c", code, "load" if args.cpu_load else "import",
             weights, check_json], stdout=log, stderr=subprocess.STDOUT)
    check = json.loads(check_json.read_text())
    if Path(check["torch_path"]).resolve() != Path(baseline_info["path"]).resolve() or sha256(
            Path(baseline_info["path"]).parent / "version.py") != baseline_hash:
        raise RuntimeError("Shared baseline changed")
    check.update(
        weights=assets, model_repo="warmshao/WiLoR-mini", model_revision=MODEL_REVISION,
        source_revisions={name: {"revision": value[0], "archive_sha256": value[1]}
                          for name, value in SOURCES.items()},
        explicit_compatibility_deviation="upstream torch<=2.5; shared Torch2.14/cu130 retained; --no-deps",
        checkpoint_compatibility="legacy object load allowed only for hash-verified detector.pt in temporary wrapper",
        baseline_torch=baseline_info, baseline_version_file_sha256=baseline_hash,
        runtime_adapter_sha256=sha256(repo / "scripts/wilor_runtime.py"),
        setup_script_sha256=sha256(Path(__file__)),
        no_gpu_inference_claim=True, no_hand_accuracy_claim=True,
    )
    (runtime / "setup_manifest.json").write_text(json.dumps(check, indent=2) + "\n")
    print(json.dumps({"status": check["status"], "manifest": str(runtime / "setup_manifest.json")}))


if __name__ == "__main__":
    main()
