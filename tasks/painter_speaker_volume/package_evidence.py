"""Package fresh named runs A/B/no_action/wrong_button; never fabricate execution evidence."""
from pathlib import Path
import argparse
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parent
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root",type=Path,required=True)
    args=parser.parse_args()
    names=("A","B","no_action","wrong_button")
    for name in names:
        source=args.runs_root/name
        if not (source/"report.json").is_file():
            raise ValueError(f"Missing complete run: {source}")
        dest=ROOT/"records"/name;dest.mkdir(parents=True,exist_ok=True)
        for filename in ("report.json","trace.json.gz","contact_events.json.gz","initial.png","peak.png","final.png","episode.mp4"):
            if (source/filename).is_file():shutil.copy2(source/filename,dest/filename)
    (ROOT/"runtime_report.json").write_text(json.dumps({
        "task_id":87,"scope":"Recorded physical G1 episodes and negative controls; scripted state-informed baseline",
        "runs":{name:"records/"+name for name in names},
        "limitations":"Fixed-base G1 with explicit persona; static painter; no learned perception, audio generation, locomotion or generalization claim"
    },indent=2)+"\n")
    from painter_speaker_volume.verify_delivery import verify
    result=verify()
    if result["failed"]:
        raise ValueError("Evidence verification failed: "+json.dumps(result))
    previews=ROOT/"previews";previews.mkdir(exist_ok=True)
    for name,source in (("isaac_initial.png","A/initial.png"),("isaac_goal_A.png","A/final.png"),("isaac_goal_B.png","B/final.png")):
        shutil.copy2(ROOT/"records"/source,previews/name)
    from PIL import Image,ImageDraw
    tiles=[]
    for filename,label in (("isaac_initial.png","Shared initial state | 50%"),("isaac_goal_A.png","A: physical volume-down press | 30%"),("isaac_goal_B.png","B: physical volume-up press | 70%")):
        original=Image.open(previews/filename).convert("RGB");original.thumbnail((640,400))
        tile=Image.new("RGB",(640,440),"#f6f6f4");tile.paste(original,((640-original.width)//2,40))
        ImageDraw.Draw(tile).text((15,14),label,fill="#222222");tiles.append(tile)
    comparison=Image.new("RGB",(1920,440),"white")
    for i,tile in enumerate(tiles):comparison.paste(tile,(i*640,0))
    comparison.save(previews/"isaac_persona_comparison.png")
    (ROOT/"records/delivery_verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
