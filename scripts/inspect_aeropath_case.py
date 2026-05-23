from pathlib import Path
import argparse
import numpy as np
import SimpleITK as sitk
from scipy import ndimage


def load_array(path):
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img)  # z, y, x
    spacing_xyz = img.GetSpacing()
    spacing_zyx = spacing_xyz[::-1]
    return img, arr, spacing_xyz, spacing_zyx


def bbox_3d(mask):
    coords = np.argwhere(mask > 0)
    if coords.size == 0:
        return None
    zmin, ymin, xmin = coords.min(axis=0)
    zmax, ymax, xmax = coords.max(axis=0)
    return {
        "zmin": int(zmin), "zmax": int(zmax),
        "ymin": int(ymin), "ymax": int(ymax),
        "xmin": int(xmin), "xmax": int(xmax),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case_id", default="10")
    args = parser.parse_args()

    root = Path("/datasets/CT_RespGeomLib/raw/AeroPath/data") / args.case_id

    ct_path = root / f"{args.case_id}_CT_HR.nii.gz"
    airway_path = root / f"{args.case_id}_CT_HR_label_airways.nii.gz"
    lung_path = root / f"{args.case_id}_CT_HR_label_lungs.nii.gz"

    print("CT:", ct_path)
    print("Airway:", airway_path)
    print("Lungs:", lung_path)

    ct_img, ct, spacing_xyz, spacing_zyx = load_array(ct_path)
    airway_img, airway, _, _ = load_array(airway_path)
    lung_img, lung, _, _ = load_array(lung_path)

    airway_bin = airway > 0
    lung_bin = lung > 0

    print()
    print("CT shape z,y,x:", ct.shape)
    print("CT dtype:", ct.dtype)
    print("CT intensity min/max:", float(np.min(ct)), float(np.max(ct)))
    print("Spacing xyz:", spacing_xyz)

    print()
    print("Airway unique values:", np.unique(airway)[:20])
    print("Airway voxels:", int(airway_bin.sum()))
    print("Airway bbox:", bbox_3d(airway_bin))

    print()
    print("Lung unique values:", np.unique(lung)[:20])
    print("Lung voxels:", int(lung_bin.sum()))
    print("Lung bbox:", bbox_3d(lung_bin))

    print()
    print("Connected components in airway mask...")
    structure = ndimage.generate_binary_structure(3, 2)
    cc, ncc = ndimage.label(airway_bin, structure=structure)
    sizes = np.bincount(cc.ravel())
    sizes[0] = 0
    top = np.argsort(sizes)[::-1][:10]

    print("Number of airway components:", int(ncc))
    print("Top component sizes:")
    for i in top:
        if sizes[i] > 0:
            print(" component", int(i), "voxels", int(sizes[i]))

    largest = int(top[0]) if len(top) else 0
    largest_mask = cc == largest
    print("Largest component voxels:", int(largest_mask.sum()))
    print("Largest component fraction:", float(largest_mask.sum() / max(airway_bin.sum(), 1)))

    out_dir = Path("/datasets/CT_RespGeomLib/processed/AeroPath") / f"case_{args.case_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_dir / "mask_summary.npz",
        airway_bbox=np.array(list(bbox_3d(airway_bin).values())),
        spacing_xyz=np.array(spacing_xyz),
        airway_voxels=np.array([airway_bin.sum()]),
        largest_component_voxels=np.array([largest_mask.sum()]),
    )

    print()
    print("Saved summary:", out_dir / "mask_summary.npz")


if __name__ == "__main__":
    main()
