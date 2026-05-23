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
OUT_DIR = GRAPH_DIR / "paper_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PNG = OUT_DIR / f"fig2_case_{CASE_ID}_mask_skeleton_raw_graph.png"


def index_xyz_to_physical(idx_xyz, img):
    spacing = np.asarray(img.GetSpacing(), dtype=float)
    origin = np.asarray(img.GetOrigin(), dtype=float)
    direction = np.asarray(img.GetDirection(), dtype=float).reshape(3, 3)
    return origin[None, :] + (direction @ (idx_xyz * spacing[None, :]).T).T


def mask_to_surface(mask_zyx, img):
    verts_zyx, faces, _, _ = measure.marching_cubes(mask_zyx.astype(np.float32), level=0.5)

    idx_xyz = np.column_stack([
        verts_zyx[:, 2],
        verts_zyx[:, 1],
        verts_zyx[:, 0],
    ])
    verts_xyz = index_xyz_to_physical(idx_xyz, img)

    faces_pv = np.hstack([
        np.full((faces.shape[0], 1), 3, dtype=np.int64),
        faces.astype(np.int64)
    ]).ravel()

    return pv.PolyData(verts_xyz, faces_pv)


def load_nifti_bool(path):
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img) > 0
    return img, arr


def make_lines_from_paths(paths_xyz_list):
    points = []
    lines = []
    offset = 0

    for pts in paths_xyz_list:
        pts = np.asarray(pts, dtype=float)
        if pts.shape[0] < 2:
            continue
        points.append(pts)
        lines.append(np.hstack([[pts.shape[0]], np.arange(offset, offset + pts.shape[0])]))
        offset += pts.shape[0]

    if len(points) == 0:
        return pv.PolyData()

    poly = pv.PolyData()
    poly.points = np.vstack(points)
    poly.lines = np.hstack(lines)
    return poly


def main():
    airway_path = RAW_DATA_DIR / f"{CASE_ID}_CT_HR_label_airways.nii.gz"
    largest_crop_path = PROC_DIR / "airway_largest_component_crop.nii.gz"
    skeleton_crop_path = PROC_DIR / "airway_skeleton_crop.nii.gz"
    skel_stats_path = PROC_DIR / "airway_skeleton_stats.json"

    graph_json_path = GRAPH_DIR / "centerline_graph_raw.json"
    edge_npz_path = GRAPH_DIR / "edge_paths.npz"

    # -----------------------------
    # Load full airway mask
    # -----------------------------
    airway_img, airway_mask = load_nifti_bool(airway_path)
    airway_surface = mask_to_surface(airway_mask, airway_img)

    # -----------------------------
    # Load largest connected component crop
    # -----------------------------
    crop_img, crop_mask = load_nifti_bool(largest_crop_path)
    crop_surface = mask_to_surface(crop_mask, crop_img)

    # -----------------------------
    # Load skeleton crop
    # -----------------------------
    skel_img, skel_mask = load_nifti_bool(skeleton_crop_path)
    skel_coords_zyx = np.argwhere(skel_mask)
    skel_idx_xyz = np.column_stack([
        skel_coords_zyx[:, 2],
        skel_coords_zyx[:, 1],
        skel_coords_zyx[:, 0],
    ])
    skel_xyz = index_xyz_to_physical(skel_idx_xyz, skel_img)
    skel_points = pv.PolyData(skel_xyz)

    # -----------------------------
    # Load raw graph
    # -----------------------------
    graph_data = json.loads(graph_json_path.read_text())
    edge_npz = np.load(edge_npz_path)

    graph_paths = []
    for e in graph_data["edges"]:
        eid = e["id"]
        key = f"{eid}_coords_xyz_mm"
        if key in edge_npz:
            graph_paths.append(edge_npz[key])

    graph_lines = make_lines_from_paths(graph_paths)

    endpoint_xyz = []
    junction_xyz = []
    critical_xyz = []

    for nid, n in graph_data["nodes"].items():
        xyz = np.asarray(n["xyz_mm"], dtype=float)
        ntype = n["type"]
        if ntype == "endpoint":
            endpoint_xyz.append(xyz)
        elif ntype == "junction":
            junction_xyz.append(xyz)
        else:
            critical_xyz.append(xyz)

    endpoint_pts = pv.PolyData(np.asarray(endpoint_xyz)) if len(endpoint_xyz) else pv.PolyData()
    junction_pts = pv.PolyData(np.asarray(junction_xyz)) if len(junction_xyz) else pv.PolyData()
    critical_pts = pv.PolyData(np.asarray(critical_xyz)) if len(critical_xyz) else pv.PolyData()

    # -----------------------------
    # Stats
    # -----------------------------
    stats = json.loads(skel_stats_path.read_text())

    full_voxels = int(airway_mask.sum())
    crop_voxels = int(crop_mask.sum())
    largest_fraction = float(stats["largest_fraction"])
    skeleton_voxels = int(stats["skeleton_voxels"])
    raw_nodes = int(graph_data["num_nodes"])
    raw_edges = int(graph_data["num_edges"])
    endpoint_nodes = int(graph_data["num_endpoint_nodes"])
    junction_nodes = int(graph_data["num_junction_nodes"])

    # -----------------------------
    # Plot
    # -----------------------------
    pv.global_theme.smooth_shading = True
    plotter = pv.Plotter(shape=(2, 2), off_screen=True, window_size=(2200, 1700))
    plotter.set_background("white")

    # Use a common camera after first subplot
    common_camera = None

    # (a) full airway mask
    plotter.subplot(0, 0)
    plotter.add_text(
        f"(a) CT-derived airway mask\nvoxels = {full_voxels:,}",
        font_size=14,
        color="black",
    )
    plotter.add_mesh(airway_surface, color="lightgray", opacity=0.95, smooth_shading=True)
    plotter.camera_position = "iso"
    common_camera = plotter.camera_position

    # (b) largest connected component
    plotter.subplot(0, 1)
    plotter.add_text(
        f"(b) Largest connected component\nvoxels = {crop_voxels:,}\nfraction = {largest_fraction:.5f}",
        font_size=14,
        color="black",
    )
    plotter.add_mesh(crop_surface, color="tan", opacity=0.96, smooth_shading=True)
    plotter.camera_position = common_camera

    # (c) skeleton
    plotter.subplot(1, 0)
    plotter.add_text(
        f"(c) 3D skeleton\nskeleton voxels = {skeleton_voxels:,}",
        font_size=14,
        color="black",
    )
    plotter.add_mesh(crop_surface, color="lightgray", opacity=0.16, smooth_shading=True)
    plotter.add_mesh(skel_points, color="crimson", point_size=5, render_points_as_spheres=True)
    plotter.camera_position = common_camera

    # (d) raw graph
    plotter.subplot(1, 1)
    plotter.add_text(
        f"(d) Raw centerline graph\nnodes = {raw_nodes}, edges = {raw_edges}\n"
        f"endpoints = {endpoint_nodes}, junctions = {junction_nodes}",
        font_size=14,
        color="black",
    )
    plotter.add_mesh(crop_surface, color="lightgray", opacity=0.10, smooth_shading=True)
    if graph_lines.n_points > 0:
        plotter.add_mesh(graph_lines.tube(radius=0.35), color="royalblue", opacity=0.95)
    if endpoint_pts.n_points > 0:
        plotter.add_mesh(endpoint_pts, color="green", point_size=12, render_points_as_spheres=True)
    if junction_pts.n_points > 0:
        plotter.add_mesh(junction_pts, color="orange", point_size=14, render_points_as_spheres=True)
    if critical_pts.n_points > 0:
        plotter.add_mesh(critical_pts, color="black", point_size=10, render_points_as_spheres=True)
    plotter.camera_position = common_camera

    plotter.screenshot(str(OUT_PNG))
    print("Saved:", OUT_PNG)


if __name__ == "__main__":
    main()
