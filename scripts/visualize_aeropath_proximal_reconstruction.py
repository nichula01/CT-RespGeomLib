from pathlib import Path
import argparse
import numpy as np
import pyvista as pv
import SimpleITK as sitk
from skimage import measure


def physical_to_index_xyz(points_xyz, img):
    spacing = np.asarray(img.GetSpacing(), dtype=float)
    origin = np.asarray(img.GetOrigin(), dtype=float)
    direction = np.asarray(img.GetDirection(), dtype=float).reshape(3, 3)

    rel = points_xyz - origin[None, :]
    idx_xyz = (np.linalg.inv(direction) @ rel.T).T / spacing[None, :]
    return idx_xyz


def index_xyz_to_physical(idx_xyz, img):
    spacing = np.asarray(img.GetSpacing(), dtype=float)
    origin = np.asarray(img.GetOrigin(), dtype=float)
    direction = np.asarray(img.GetDirection(), dtype=float).reshape(3, 3)

    return origin[None, :] + (direction @ (idx_xyz * spacing[None, :]).T).T


def mask_crop_surface(mask_zyx, img, bounds, margin_mm=10.0):
    corners = np.array([
        [bounds[0], bounds[2], bounds[4]],
        [bounds[1], bounds[2], bounds[4]],
        [bounds[0], bounds[3], bounds[4]],
        [bounds[1], bounds[3], bounds[4]],
        [bounds[0], bounds[2], bounds[5]],
        [bounds[1], bounds[2], bounds[5]],
        [bounds[0], bounds[3], bounds[5]],
        [bounds[1], bounds[3], bounds[5]],
    ], dtype=float)

    idx_xyz = physical_to_index_xyz(corners, img)

    spacing = np.asarray(img.GetSpacing(), dtype=float)
    margin_idx = np.ceil(margin_mm / spacing).astype(int)

    min_xyz = np.floor(idx_xyz.min(axis=0)).astype(int) - margin_idx
    max_xyz = np.ceil(idx_xyz.max(axis=0)).astype(int) + margin_idx

    # array shape is z,y,x
    zmax, ymax, xmax = mask_zyx.shape
    xmin = max(min_xyz[0], 0)
    ymin = max(min_xyz[1], 0)
    zmin = max(min_xyz[2], 0)

    xmax_i = min(max_xyz[0], xmax - 1)
    ymax_i = min(max_xyz[1], ymax - 1)
    zmax_i = min(max_xyz[2], zmax - 1)

    crop = mask_zyx[zmin:zmax_i + 1, ymin:ymax_i + 1, xmin:xmax_i + 1]

    if crop.sum() == 0:
        raise RuntimeError("Mask crop is empty around mesh bounds")

    verts_zyx, faces, _, _ = measure.marching_cubes(crop.astype(np.float32), level=0.5)

    # convert crop-local z,y,x to global x,y,z index
    idx_xyz_global = np.column_stack([
        verts_zyx[:, 2] + xmin,
        verts_zyx[:, 1] + ymin,
        verts_zyx[:, 0] + zmin,
    ])

    verts_xyz = index_xyz_to_physical(idx_xyz_global, img)

    faces_pv = np.hstack([
        np.full((faces.shape[0], 1), 3, dtype=np.int64),
        faces.astype(np.int64),
    ]).ravel()

    return pv.PolyData(verts_xyz, faces_pv)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case_id", default="10")
    args = parser.parse_args()

    case_id = str(args.case_id)

    mask_path = Path("/datasets/CT_RespGeomLib/raw/AeroPath/data") / case_id / f"{case_id}_CT_HR_label_airways.nii.gz"

    smoke_dir = (
        Path("/datasets/CT_RespGeomLib/processed/AeroPath")
        / f"case_{case_id}"
        / "centerline_graph"
        / "ct_respgeomlib"
        / "proximal_world_smoke"
    )

    mesh_path = smoke_dir / f"aeropath_case_{case_id}_proximal_world_mesh.vtp"

    out_png = smoke_dir / f"aeropath_case_{case_id}_ct_respgeomlib_overlay.png"
    out_html = smoke_dir / f"aeropath_case_{case_id}_ct_respgeomlib_overlay.html"

    print("Loading generated mesh:", mesh_path)
    recon = pv.read(str(mesh_path))

    print("Loading airway mask:", mask_path)
    img = sitk.ReadImage(str(mask_path))
    mask = sitk.GetArrayFromImage(img) > 0

    print("Extracting CT mask surface crop...")
    ct_surface = mask_crop_surface(mask, img, recon.bounds, margin_mm=12.0)

    print("CT surface:", ct_surface.n_points, "points,", ct_surface.n_cells, "cells")
    print("Reconstruction:", recon.n_points, "points,", recon.n_cells, "cells")

    plotter = pv.Plotter(off_screen=True, window_size=(1800, 1300))
    plotter.set_background("white")

    plotter.add_mesh(ct_surface, color="lightgray", opacity=0.22, smooth_shading=True)
    plotter.add_mesh(recon, color="tomato", opacity=0.92, smooth_shading=True)

    plotter.add_text(
        f"AeroPath Case {case_id}: CT Airway Mask Surface vs CT-RespGeomLib Reconstruction",
        font_size=16,
        color="black",
    )

    plotter.camera_position = "iso"
    plotter.show(screenshot=str(out_png))

    html_saved = False
    try:
        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(ct_surface, color="lightgray", opacity=0.18, smooth_shading=True)
        plotter.add_mesh(recon, color="tomato", opacity=0.95, smooth_shading=True)
        plotter.export_html(str(out_html))
        html_saved = True
    except Exception as e:
        print("HTML export skipped:", repr(e))

    print("Saved:")
    print(" ", out_png)
    if html_saved:
        print(" ", out_html)


if __name__ == "__main__":
    main()
