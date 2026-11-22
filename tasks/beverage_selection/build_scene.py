"""Build the refrigerated display, bottles, receiver and G1 scene layers."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.persona_scene_builder import configure, build, apply_reference

ROOT = Path(__file__).resolve().parent
configure(ROOT)


def build_labels():
    out = ROOT / 'assets' / 'labels'
    out.mkdir(parents=True, exist_ok=True)
    labels = {
        'sparkling_water': ('SPARKLING\nWATER', 'SUGAR FREE', '#168d89'),
        'orange_juice': ('ORANGE\nJUICE', '100% JUICE', '#db681d'),
        'still_water': ('STILL\nWATER', 'NO BUBBLES', '#2858b8'),
        'cola': ('COLA', 'SWEETENED', '#743b20'),
    }
    for name, (title, detail, color) in labels.items():
        image = Image.new('RGB', (256, 384), '#faf9f2')
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 256, 55), fill=color)
        draw.rectangle((0, 320, 256, 384), fill=color)
        draw.multiline_text((128, 140), title, font=ImageFont.load_default(size=30),
                            fill=color, anchor='mm', align='center', spacing=12)
        draw.text((128, 255), detail, font=ImageFont.load_default(size=22),
                  fill='#222222', anchor='mm')
        image.save(out / (name + '.png'))


if __name__ == '__main__':
    build_labels()
    build(ROOT)
