from pathlib import Path
import json
import numpy as np
import pyvista as pv
import SimpleITK as sitk
from skimage import measure


CASE_ID = "10"

RAW_DATA_DIR = Path(f"/datasets/CT_RespGeomLib/raw/AeroPath/data/{CASE_ID}")
PROC_DIR = Path(f"/datasets/CT_RespGeomLib/processed/AeroPath/case_{CASE_ID}")
GRAPH_DIR = PROC_DIR / "centerline_graph"
SMOKE_DIR = GRAPH_DIR / "ct_respgeomlib" / "proximal_world_smoke"
OUT_DIR = GRAPH_DIR / "paper_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MASK_PATH = RAW_DATA_DIR / f"{CASE_ID}_CT_HR_label_airways.nii.gz"
RECON_MESH_PATH = SMOKE_DIR / f"aeropath_case_{CASE_ID}_proximal_world_mesh.vtp"
QUALITY_JSON = SMOKE_DIR / f"aeropath_case_{CASE_ID}_quality_report.json"

OUT_PNG = OUT_DIR / f"fig7_case_{CASE_ID}_overlay_validation_summary.png"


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


def mask_crop_surface(mask_zyx, img, bounds, margin_mm=14.0):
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

    zmax, ymax, xmax = mask_zyx.shape

    xmin = max(int(min_xyz[0]), 0)
    ymin = max(int(min_xyz[1]), 0)
    zmin = max(int(min_xyz[2]), 0)

    xmax_i = min(int(max_xyz[0]), xmax - 1)
    ymax_i = min(int(max_xyz[1]), ymax - 1)
    zmax_i = min(int(max_xyz[2]), zmax - 1)

    crop = mask_zyx[zmin:zmax_i + 1, ymin:ymax_i + 1, xmin:xmax_i + 1]

    verts_zyx, faces, _, _ = measure.marching_cubes(crop.astype(np.float32), level=0.5)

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


def add_metric_box(plotter, report):
    mesh = report["mesh"]
    graph = report["graph"]
    blocks = report["blocks"]
    ports = report["shared_port_validation"]
    dist = report["ct_mask_surface_distance_mm"]

    block_hist = blocks["block_type_histogram"]

    text = (
        "Validation summary\n"
        "------------------\n"
        f"Graph: {graph['num_nodes']} nodes, {graph['num_edges']} edges\n"
        f"Blocks: {blocks['num_blocks']} total\n"
        f"  curved_pipe: {block_hist.get('curved_pipe', 0)}\n"
        f"  Y2: {block_hist.get('Y2', 0)}\n"
        f"Mesh: {mesh['points']:,} vertices, {mesh['cells']:,} cells\n\n"
        "Shared-port consistency\n"
        f"Mean port error: {ports['mean_port_position_error_mm']:.2e} mm\n"
        f"Max port error:  {ports['max_port_position_error_mm']:.2e} mm\n\n"
        "CT-mask agreement\n"
        f"Inside-mask fraction: {100.0 * dist['inside_mask_fraction']:.2f}%\n"
        f"Mean surface distance: {dist['mean_abs_distance']:.2f} mm\n"
        f"Median surface distance: {dist['median_abs_distance']:.2f} mm\n"
        f"95th percentile: {dist['p95_abs_distance']:.2f} mm"
    )

    plotter.add_text(
        text,
        position="upper_left",
        font_size=15,
        color="black",
        font="courier",
    )


def main():
    print("Loading reconstruction:", RECON_MESH_PATH)
    recon = pv.read(str(RECON_MESH_PATH))

    print("Loading mask:", MASK_PATH)
    img = sitk.ReadImage(str(MASK_PATH))
    mask = sitk.GetArrayFromImage(img) > 0

    print("Extracting local CT mask surface...")
    ct_surface = mask_crop_surface(mask, img, recon.bounds, margin_mm=14.0)

    print("Loading quality report:", QUALITY_JSON)
    report = json.loads(QUALITY_JSON.read_text())

    pv.global_theme.smooth_shading = True
    plotter = pv.Plotter(shape=(1, 3), off_screen=True, window_size=(2700, 900))
    plotter.set_background("white")

    common_camera = None

    # ------------------------------------------------------------
    # (a) CT airway surface
    # ------------------------------------------------------------
    plotter.subplot(0, 0)
    plotter.add_text(
        "(a) CT-derived airway mask surface\ntransparent gray = segmented airway",
        font_size=14,
        color="black",
    )
    plotter.add_mesh(ct_surface, color="lightgray", opacity=0.42, smooth_shading=True)
    plotter.camera_position = "iso"
    plotter.camera.zoom(1.25)
    common_camera = plotter.camera_position

    # ------------------------------------------------------------
    # (b) Overlay
    # ------------------------------------------------------------
    plotter.subplot(0, 1)
    plotter.add_text(
        "(b) CT-RespGeomLib reconstruction overlay\ngray = CT mask, red = reconstructed model",
        font_size=14,
        color="black",
    )
    plotter.add_mesh(ct_surface, color="lightgray", opacity=0.22, smooth_shading=True)
    plotter.add_mesh(recon, color="tomato", opacity=0.94, smooth_shading=True)
    plotter.camera_position = common_camera

    # ------------------------------------------------------------
    # (c) Reconstruction with metrics
    # ------------------------------------------------------------
    plotter.subplot(0, 2)
    plotter.add_text(
        "(c) Quantitative validation",
        font_size=14,
        color="black",
    )
    plotter.add_mesh(recon, color="tomato", opacity=0.90, smooth_shading=True)
    add_metric_box(plotter, report)
    plotter.camera_position = common_camera

    plotter.screenshot(str(OUT_PNG))
    print("Saved:", OUT_PNG)


if __name__ == "__main__":
    main()
