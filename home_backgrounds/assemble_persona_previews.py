"""Assemble furnished initial/A/B captures in the original benchmark preview format."""
from pathlib import Path
import hashlib
import json
from PIL import Image,ImageDraw,ImageFont,ImageOps

RESAMPLE=Image.Resampling.LANCZOS if hasattr(Image,"Resampling") else Image.LANCZOS

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/"previews"
TASKS=[(1,"Shared desk","shared_desk"),(2,"Glass organization","glass_organization"),
       (3,"Lift table","lift_table"),(4,"Travel packing","travel_packing"),
       (5,"Coffee station","coffee_station"),(6,"Kitchen organization","kitchen_organization"),
       (7,"Shoe storage","shoe_storage"),(8,"Laundry organization","laundry_organization"),
       (9,"Dining table","dining_table"),(10,"Bedside table","bedside_table"),
       (11,"Mug handover","mug_handover"),(12,"Living room","living_room")]
CAPTURES=json.loads((OUT/"home_persona_capture_manifest.json").read_text())["captures"]

def font(size):
    try:return ImageFont.truetype("DejaVuSans.ttf",size)
    except OSError:return ImageFont.load_default()

def verified_image(task,layout):
    record=CAPTURES[task][layout]
    scene=HERE/record["scene"]
    image=OUT/record["image"]
    if hashlib.sha256(scene.read_bytes()).hexdigest()!=record["source_sha256"]:
        raise RuntimeError(f"USD hash mismatch: {task} {layout}")
    digest=hashlib.sha256(image.read_bytes()).hexdigest()
    if digest!=record["image_sha256"]:
        raise RuntimeError(f"Render hash mismatch: {task} {layout}")
    return image,digest

comparisons={}
for number,title,task in TASKS:
    images=[]
    for layout in ("initial","A","B"):
        path,_=verified_image(task,layout)
        images.append(Image.open(path).convert("RGB"))
    width,height=images[0].size
    if any(im.size!=(width,height) for im in images):
        raise RuntimeError(f"Image dimensions differ: {task}")
    header,label,footer=105,65,70
    sheet=Image.new("RGB",(width*3,header+label+height+footer),"#f5f5f2")
    draw=ImageDraw.Draw(sheet)
    instruction=json.loads((ROOT / "tasks"/task/"config/task.json").read_text())["instruction"]
    draw.text((width*1.5,28),title,font=font(38),fill="#17202a",anchor="mt")
    draw.text((width*1.5,75),instruction,font=font(25),fill="#405163",anchor="mt")
    for index,(image,caption) in enumerate(zip(images,(
        "Shared initial scene","User A · example outcome","User B · example outcome"))):
        draw.text((width*(index+.5),header+20),caption,font=font(29),fill="#17202a",anchor="mt")
        sheet.paste(image,(index*width,header+label))
    note=("Captured in Isaac Sim 6.0 · RTX real-time path tracing · "
          "Furnished USD geometry · Goal layouts are direct placements")
    draw.text((width*1.5,header+label+height+25),note,font=font(24),fill="#405163",anchor="mt")
    path=OUT/f"{number:02d}_{task}_home_comparison.png"
    sheet.save(path,optimize=True)
    comparisons[task]={"image":path.name,
                       "image_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                       "operation":"Original RGB pixels pasted without resizing; labels outside captures."}
    print("COMPARISON",task,path,flush=True)

columns=3;card_w=780;card_h=357;margin=20;head=92;foot=62
rows=(len(TASKS)+columns-1)//columns
sheet=Image.new("RGB",(columns*card_w+(columns+1)*margin,
                       head+rows*card_h+(rows+1)*margin+foot),"#eef2f4")
draw=ImageDraw.Draw(sheet)
draw.text((sheet.width//2,20),"PersonaRobotBench  ·  Furnished home views",
          font=font(38),fill="#14233b",anchor="mt")
draw.text((sheet.width//2,64),
          "One initial scene  ·  Two user preferences  ·  Two example outcomes",
          font=font(23),fill="#415773",anchor="mt")
sources=[]
for index,(number,title,task) in enumerate(TASKS):
    row,col=divmod(index,columns)
    x=margin+col*(card_w+margin);y=head+margin+row*(card_h+margin)
    draw.rounded_rectangle((x,y,x+card_w,y+card_h),radius=14,
                           fill="white",outline="#cad4de",width=2)
    draw.text((x+16,y+15),f"Task {number}  ·  {title}",
              font=font(25),fill="#14233b")
    for j,layout in enumerate(("initial","A","B")):
        path,digest=verified_image(task,layout)
        sources.append({"task":task,"layout":layout,"image":path.name,"sha256":digest})
        with Image.open(path) as original:
            thumb=ImageOps.fit(original.convert("RGB"),(242,250),
                               method=RESAMPLE)
        sheet.paste(thumb,(x+16+j*252,y+57))
        draw.text((x+137+j*252,y+318),
                  {"initial":"Initial","A":"User A","B":"User B"}[layout],
                  font=font(19),fill="#415773",anchor="mt")
draw.text((sheet.width//2,sheet.height-43),
          "Isaac Sim 6.0 RTX captures · Goal layouts are directly authored examples, not robot manipulation rollouts",
          font=font(20),fill="#415773",anchor="mt")
overview=OUT/"all_tasks_home.png"
sheet.save(overview,optimize=True)
manifest={
    "overview":{"image":overview.name,
                "image_sha256":hashlib.sha256(overview.read_bytes()).hexdigest(),
                "sources":sources,
                "operation":"Same twelve-task three-view format as previews/all_tasks.png."},
    "comparisons":comparisons,
}
(OUT/"home_persona_overview_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print("OVERVIEW",overview,sheet.size,flush=True)
