from pathlib import Path
import csv
import SimpleITK as sitk


DATA_ROOT = Path("/datasets/CT_RespGeomLib/raw/AeroPath")
OUT_DIR = Path("/datasets/CT_RespGeomLib/manifests")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT_DIR / "aeropath_inventory.csv"

MEDICAL_EXTS = [
    ".nii",
    ".nii.gz",
    ".mha",
    ".mhd",
    ".nrrd",
    ".nhdr",
]


def has_medical_ext(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(ext) for ext in MEDICAL_EXTS)


def classify_role(path: Path) -> str:
    s = str(path).lower()

    mask_words = [
        "mask",
        "label",
        "labels",
        "seg",
        "segmentation",
        "annotation",
        "airway",
        "gt",
        "truth",
    ]

    image_words = [
        "image",
        "images",
        "ct",
        "scan",
        "volume",
        "img",
    ]

    if any(w in s for w in mask_words):
        return "mask_or_annotation"

    if any(w in s for w in image_words):
        return "image_or_ct"

    return "unknown"


def read_header(path: Path):
    try:
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(path))
        reader.ReadImageInformation()
        size = reader.GetSize()
        spacing = reader.GetSpacing()
        origin = reader.GetOrigin()
        direction = reader.GetDirection()
        return {
            "read_ok": True,
            "size": "x".join(map(str, size)),
            "spacing": "x".join(f"{v:.6g}" for v in spacing),
            "origin": "x".join(f"{v:.6g}" for v in origin),
            "direction_len": len(direction),
            "error": "",
        }
    except Exception as e:
        return {
            "read_ok": False,
            "size": "",
            "spacing": "",
            "origin": "",
            "direction_len": "",
            "error": repr(e),
        }


def main():
    files = sorted([p for p in DATA_ROOT.rglob("*") if p.is_file() and has_medical_ext(p)])

    rows = []

    for p in files:
        h = read_header(p)
        rel = p.relative_to(DATA_ROOT)

        rows.append({
            "rel_path": str(rel),
            "abs_path": str(p),
            "filename": p.name,
            "parent": str(p.parent.relative_to(DATA_ROOT)),
            "role_guess": classify_role(p),
            **h,
        })

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [
            "rel_path", "abs_path", "filename", "parent", "role_guess",
            "read_ok", "size", "spacing", "origin", "direction_len", "error"
        ])
        writer.writeheader()
        writer.writerows(rows)

    print("AeroPath root:", DATA_ROOT)
    print("Medical image files:", len(rows))
    print("Saved:", OUT_CSV)

    counts = {}
    for r in rows:
        counts[r["role_guess"]] = counts.get(r["role_guess"], 0) + 1

    print("Role guesses:")
    for k, v in sorted(counts.items()):
        print(" ", k, v)

    print()
    print("First 20 files:")
    for r in rows[:20]:
        print(r["role_guess"], "|", r["size"], "|", r["spacing"], "|", r["rel_path"])


if __name__ == "__main__":
    main()
