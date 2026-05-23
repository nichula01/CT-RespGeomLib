from pathlib import Path
import argparse
import json
import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from skimage.morphology import skeletonize


def bbox_3d(mask, margin=5):
    coords = np.argwhere(mask > 0)
    if coords.size == 0:
        raise ValueError("Empty mask")

    zmin, ymin, xmin = coords.min(axis=0)
    zmax, ymax, xmax = coords.max(axis=0)

    zmin = max(int(zmin) - margin, 0)
    ymin = max(int(ymin) - margin, 0)
    xmin = max(int(xmin) - margin, 0)

    zmax = min(int(zmax) + margin, mask.shape[0] - 1)
    ymax = min(int(ymax) + margin, mask.shape[1] - 1)
    xmax = min(int(xmax) + margin, mask.shape[2] - 1)

    return zmin, zmax, ymin, ymax, xmin, xmax


def keep_largest_component(mask):
    structure = ndimage.generate_binary_structure(3, 2)
    cc, ncc = ndimage.label(mask, structure=structure)

    if ncc == 0:
        raise ValueError("No connected components found")

    sizes = np.bincount(cc.ravel())
    sizes[0] = 0
    largest = int(np.argmax(sizes))

    return cc == largest, {
        "num_components": int(ncc),
        "largest_component_label": largest,
        "largest_component_voxels": int(sizes[largest]),
        "total_foreground_voxels": int(mask.sum()),
        "largest_fraction": float(sizes[largest] / max(mask.sum(), 1)),
    }


def save_nifti_like(mask_zyx, reference_img, out_path, crop_start_zyx=None):
    arr = mask_zyx.astype(np.uint8)
    out_img = sitk.GetImageFromArray(arr)

    spacing = reference_img.GetSpacing()
    direction = reference_img.GetDirection()
    origin = np.array(reference_img.GetOrigin(), dtype=float)

    if crop_start_zyx is not None:
        z0, y0, x0 = crop_start_zyx
        start_xyz = np.array([x0, y0, z0], dtype=float)
        origin = origin + start_xyz * np.array(spacing, dtype=float)

    out_img.SetSpacing(spacing)
    out_img.SetDirection(direction)
    out_img.SetOrigin(tuple(origin.tolist()))

    sitk.WriteImage(out_img, str(out_path))


def skeleton_graph_stats(skel):
    coords = np.argwhere(skel > 0)
    coord_set = {tuple(c) for c in coords.tolist()}

    neighbor_offsets = []
    for dz in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dz == 0 and dy == 0 and dx == 0:
                    continue
                neighbor_offsets.append((dz, dy, dx))

    degrees = []
    for z, y, x in coords:
        deg = 0
        for dz, dy, dx in neighbor_offsets:
            if (int(z + dz), int(y + dy), int(x + dx)) in coord_set:
                deg += 1
        degrees.append(deg)

    degrees = np.array(degrees, dtype=int)

    return {
        "skeleton_voxels": int(coords.shape[0]),
        "endpoints_degree1": int(np.sum(degrees == 1)),
        "isolated_degree0": int(np.sum(degrees == 0)),
        "chain_voxels_degree2": int(np.sum(degrees == 2)),
        "branch_voxels_degree3plus": int(np.sum(degrees >= 3)),
        "degree_min": int(degrees.min()) if degrees.size else 0,
        "degree_max": int(degrees.max()) if degrees.size else 0,
        "degree_mean": float(degrees.mean()) if degrees.size else 0.0,
    }, coords, degrees


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case_id", default="10")
    parser.add_argument("--margin", type=int, default=8)
    args = parser.parse_args()

    case_id = str(args.case_id)

    case_root = Path("/datasets/CT_RespGeomLib/raw/AeroPath/data") / case_id
    airway_path = case_root / f"{case_id}_CT_HR_label_airways.nii.gz"

    out_dir = Path("/datasets/CT_RespGeomLib/processed/AeroPath") / f"case_{case_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading:", airway_path)
    img = sitk.ReadImage(str(airway_path))
    mask = sitk.GetArrayFromImage(img) > 0  # z,y,x
    spacing_xyz = img.GetSpacing()
    spacing_zyx = spacing_xyz[::-1]

    print("Original shape z,y,x:", mask.shape)
    print("Spacing xyz:", spacing_xyz)
    print("Foreground voxels:", int(mask.sum()))

    largest, cc_info = keep_largest_component(mask)

    print()
    print("Connected-component info:")
    for k, v in cc_info.items():
        print(" ", k, ":", v)

    zmin, zmax, ymin, ymax, xmin, xmax = bbox_3d(largest, margin=args.margin)

    cropped = largest[zmin:zmax + 1, ymin:ymax + 1, xmin:xmax + 1]

    print()
    print("Crop bbox z,y,x:")
    print(" z:", zmin, zmax)
    print(" y:", ymin, ymax)
    print(" x:", xmin, xmax)
    print("Cropped shape:", cropped.shape)
    print("Cropped voxels:", int(cropped.sum()))

    print()
    print("Running 3D skeletonization...")
    skel = skeletonize(cropped).astype(bool)

    print("Skeleton voxels:", int(skel.sum()))

    print()
    print("Computing distance transform radius map...")
    # Distance inside airway in physical mm. sampling is z,y,x spacing.
    dist_mm = ndimage.distance_transform_edt(cropped, sampling=spacing_zyx)
    radius_on_skel = dist_mm[skel]

    stats, coords_crop, degrees = skeleton_graph_stats(skel)

    stats.update({
        "case_id": case_id,
        "spacing_xyz": list(map(float, spacing_xyz)),
        "spacing_zyx": list(map(float, spacing_zyx)),
        "original_shape_zyx": list(map(int, mask.shape)),
        "crop_bbox_zyx": {
            "zmin": int(zmin), "zmax": int(zmax),
            "ymin": int(ymin), "ymax": int(ymax),
            "xmin": int(xmin), "xmax": int(xmax),
        },
        "radius_mm_min": float(np.min(radius_on_skel)) if radius_on_skel.size else 0.0,
        "radius_mm_max": float(np.max(radius_on_skel)) if radius_on_skel.size else 0.0,
        "radius_mm_mean": float(np.mean(radius_on_skel)) if radius_on_skel.size else 0.0,
        "radius_mm_median": float(np.median(radius_on_skel)) if radius_on_skel.size else 0.0,
        **cc_info,
    })

    coords_global = coords_crop.copy()
    coords_global[:, 0] += zmin
    coords_global[:, 1] += ymin
    coords_global[:, 2] += xmin

    np.savez_compressed(
        out_dir / "airway_skeleton_raw.npz",
        skeleton_coords_crop_zyx=coords_crop.astype(np.int32),
        skeleton_coords_global_zyx=coords_global.astype(np.int32),
        skeleton_degrees=degrees.astype(np.int16),
        skeleton_radius_mm=radius_on_skel.astype(np.float32),
        spacing_xyz=np.array(spacing_xyz, dtype=np.float32),
        crop_start_zyx=np.array([zmin, ymin, xmin], dtype=np.int32),
        crop_bbox_zyx=np.array([zmin, zmax, ymin, ymax, xmin, xmax], dtype=np.int32),
    )

    save_nifti_like(
        cropped,
        img,
        out_dir / "airway_largest_component_crop.nii.gz",
        crop_start_zyx=(zmin, ymin, xmin),
    )

    save_nifti_like(
        skel,
        img,
        out_dir / "airway_skeleton_crop.nii.gz",
        crop_start_zyx=(zmin, ymin, xmin),
    )

    with open(out_dir / "airway_skeleton_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print()
    print("Skeleton graph stats:")
    for k, v in stats.items():
        print(" ", k, ":", v)

    print()
    print("Saved:")
    print(" ", out_dir / "airway_largest_component_crop.nii.gz")
    print(" ", out_dir / "airway_skeleton_crop.nii.gz")
    print(" ", out_dir / "airway_skeleton_raw.npz")
    print(" ", out_dir / "airway_skeleton_stats.json")


if __name__ == "__main__":
    main()
