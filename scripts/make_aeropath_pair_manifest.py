from pathlib import Path
import csv
import SimpleITK as sitk


DATA_ROOT = Path("/datasets/CT_RespGeomLib/raw/AeroPath")
OUT_DIR = Path("/datasets/CT_RespGeomLib/manifests")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = OUT_DIR / "aeropath_pairs.csv"


def read_header(path: Path):
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return {
        "size": "x".join(map(str, reader.GetSize())),
        "spacing": "x".join(f"{v:.6g}" for v in reader.GetSpacing()),
        "origin": "x".join(f"{v:.6g}" for v in reader.GetOrigin()),
    }


def main():
    data_dir = DATA_ROOT / "data"
    case_dirs = sorted([p for p in data_dir.iterdir() if p.is_dir()], key=lambda p: int(p.name))

    rows = []

    for case_dir in case_dirs:
        case_id = case_dir.name

        ct = case_dir / f"{case_id}_CT_HR.nii.gz"
        airway = case_dir / f"{case_id}_CT_HR_label_airways.nii.gz"
        lungs = case_dir / f"{case_id}_CT_HR_label_lungs.nii.gz"

        ok = ct.exists() and airway.exists() and lungs.exists()

        row = {
            "case_id": case_id,
            "ct_path": str(ct),
            "airway_mask_path": str(airway),
            "lung_mask_path": str(lungs),
            "exists": ok,
        }

        if ok:
            h_ct = read_header(ct)
            h_air = read_header(airway)
            h_lung = read_header(lungs)

            row.update({
                "ct_size": h_ct["size"],
                "ct_spacing": h_ct["spacing"],
                "airway_size": h_air["size"],
                "airway_spacing": h_air["spacing"],
                "lung_size": h_lung["size"],
                "lung_spacing": h_lung["spacing"],
                "geometry_match": (
                    h_ct["size"] == h_air["size"] == h_lung["size"]
                    and h_ct["spacing"] == h_air["spacing"] == h_lung["spacing"]
                ),
            })
        else:
            row.update({
                "ct_size": "",
                "ct_spacing": "",
                "airway_size": "",
                "airway_spacing": "",
                "lung_size": "",
                "lung_spacing": "",
                "geometry_match": False,
            })

        rows.append(row)

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", OUT_CSV)
    print("Cases:", len(rows))
    print("Complete cases:", sum(r["exists"] for r in rows))
    print("Geometry matched:", sum(r["geometry_match"] for r in rows))

    print()
    print("First 10 cases:")
    for r in rows[:10]:
        print(
            r["case_id"],
            "| size:", r["ct_size"],
            "| spacing:", r["ct_spacing"],
            "| geometry_match:", r["geometry_match"],
        )


if __name__ == "__main__":
    main()
