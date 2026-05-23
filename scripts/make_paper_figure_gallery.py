from pathlib import Path
from PIL import Image, ImageOps, ImageDraw, ImageFont
import math

CASE_ID = "10"

BASE = Path(f"/datasets/CT_RespGeomLib/processed/AeroPath/case_{CASE_ID}/centerline_graph/paper_figures")

GROUPS = {
    "architecture_assets_v2_hq": BASE / "architecture_assets_v2_hq",
    "single_panels": BASE / "single_panels",
}

OUT = BASE / "gallery"
OUT.mkdir(parents=True, exist_ok=True)

def load_font(size=24):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()

def make_contact_sheet(image_paths, out_path, title, thumb_w=420, thumb_h=420, cols=3):
    font_title = load_font(34)
    font_label = load_font(18)

    thumbs = []
    for p in image_paths:
        img = Image.open(p).convert("RGB")
        img.thumbnail((thumb_w, thumb_h), Image.LANCZOS)

        canvas = Image.new("RGB", (thumb_w, thumb_h + 70), "white")
        x = (thumb_w - img.width) // 2
        y = 10
        canvas.paste(img, (x, y))

        draw = ImageDraw.Draw(canvas)
        label = p.name
        if len(label) > 42:
            label = label[:39] + "..."
        draw.text((12, thumb_h + 18), label, fill="black", font=font_label)
        thumbs.append(canvas)

    rows = math.ceil(len(thumbs) / cols)
    margin = 30
    title_h = 70
    sheet_w = cols * thumb_w + (cols + 1) * margin
    sheet_h = title_h + rows * (thumb_h + 70) + (rows + 1) * margin

    sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 18), title, fill="black", font=font_title)

    for i, thumb in enumerate(thumbs):
        r = i // cols
        c = i % cols
        x = margin + c * (thumb_w + margin)
        y = title_h + margin + r * (thumb_h + 70 + margin)
        sheet.paste(thumb, (x, y))

    sheet.save(out_path, quality=95)
    print("Saved:", out_path)

def make_html(all_groups):
    html = []
    html.append("<html><head><title>CT-RespGeomLib Figure Gallery</title>")
    html.append("""
    <style>
    body { font-family: Arial, sans-serif; margin: 30px; background: #fafafa; }
    h1 { margin-bottom: 5px; }
    h2 { margin-top: 35px; border-bottom: 1px solid #ddd; padding-bottom: 8px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 22px; }
    .card { background: white; border: 1px solid #ddd; border-radius: 10px; padding: 12px; box-shadow: 0 2px 6px rgba(0,0,0,0.08); }
    img { width: 100%; height: 260px; object-fit: contain; background: white; }
    .name { font-size: 13px; margin-top: 8px; word-break: break-all; }
    a { color: #1a4a8a; text-decoration: none; }
    </style>
    """)
    html.append("</head><body>")
    html.append("<h1>CT-RespGeomLib Figure Gallery</h1>")
    html.append(f"<p>Case {CASE_ID} paper assets</p>")

    for group_name, paths in all_groups.items():
        html.append(f"<h2>{group_name}</h2>")
        html.append('<div class="grid">')
        for p in paths:
            rel = p.relative_to(OUT)
            html.append('<div class="card">')
            html.append(f'<a href="{rel}" target="_blank"><img src="{rel}"></a>')
            html.append(f'<div class="name">{p.name}</div>')
            html.append('</div>')
        html.append("</div>")

    html.append("</body></html>")
    out_html = OUT / "index.html"
    out_html.write_text("\n".join(html))
    print("Saved:", out_html)

all_for_html = {}

for group_name, group_dir in GROUPS.items():
    if not group_dir.exists():
        print("Missing:", group_dir)
        continue

    image_paths = sorted(group_dir.glob("*.png"))
    if not image_paths:
        print("No png files in:", group_dir)
        continue

    # Copy images into gallery subfolder for portable HTML
    target_dir = OUT / group_name
    target_dir.mkdir(exist_ok=True)

    copied = []
    for p in image_paths:
        q = target_dir / p.name
        if not q.exists():
            q.write_bytes(p.read_bytes())
        copied.append(q)

    all_for_html[group_name] = copied

    make_contact_sheet(
        copied,
        OUT / f"{group_name}_contact_sheet.jpg",
        title=group_name,
        cols=3,
    )

make_html(all_for_html)

print()
print("Gallery folder:")
print(OUT)
