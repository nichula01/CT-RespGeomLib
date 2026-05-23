from pathlib import Path
import json
import numpy as np
import pyvista as pv
import SimpleITK as sitk
from skimage import measure

from scripts.convert_aeropath_pruned_to_airway_graph import (
    load_pruned,
    build_airway_graph_from_pruned,
)


CASE_ID = "10"

RAW_DATA_DIR = Path(f"/datasets/CT_RespGeomLib/raw/AeroPath/data/{CASE_ID}")
PROC_DIR = Path(f"/datasets/CT_RespGeomLib/processed/AeroPath/case_{CASE_ID}")
GRAPH_DIR = PROC_DIR / "centerline_graph"
PRUNED_DIR = GRAPH_DIR / "pruned"
OUT_DIR = GRAPH_DIR / "paper_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PNG = OUT_DIR / f"fig3_case_{CASE_ID}_root_prune_compact_graph.png"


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
        faces.astype(np.int64),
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

    if not points:
        return pv.PolyData()

    poly = pv.PolyData()
    poly.points = np.vstack(points)
    poly.lines = np.hstack(lines)
    return poly


def poly_points(xyz_list):
    if len(xyz_list) == 0:
        return pv.PolyData()
    return pv.PolyData(np.asarray(xyz_list, dtype=float))


def node_xyz_from_raw(raw_graph, node_id):
    return np.asarray(raw_graph["nodes"][node_id]["xyz_mm"], dtype=float)


def compact_graph_to_lines(g):
    paths = []
    for e in g.edges.values():
        paths.append(np.asarray(e.centerline, dtype=float))
    return make_lines_from_paths(paths)


def compact_graph_points(g):
    root_xyz = []
    branch_xyz = []
    outlet_xyz = []
    intermediate_xyz = []

    root_ids = {n.id for n in g.root_nodes()}
    outlet_ids = {n.id for n in g.outlet_nodes()}
    branch_ids = {n.id for n in g.branch_nodes()}

    for nid, n in g.nodes.items():
        xyz = np.asarray(n.xyz, dtype=float)
        if nid in root_ids:
            root_xyz.append(xyz)
        elif nid in outlet_ids:
            outlet_xyz.append(xyz)
        elif nid in branch_ids:
            branch_xyz.append(xyz)
        else:
            intermediate_xyz.append(xyz)

    return (
        poly_points(root_xyz),
        poly_points(branch_xyz),
        poly_points(outlet_xyz),
        poly_points(intermediate_xyz),
    )


def main():
    # -----------------------------
    # Load surface context
    # -----------------------------
    crop_path = PROC_DIR / "airway_largest_component_crop.nii.gz"
    crop_img, crop_mask = load_nifti_bool(crop_path)
    crop_surface = mask_to_surface(crop_mask, crop_img)

    # -----------------------------
    # Load raw graph
    # -----------------------------
    raw_graph_path = GRAPH_DIR / "centerline_graph_raw.json"
    edge_npz_path = GRAPH_DIR / "edge_paths.npz"

    raw_graph = json.loads(raw_graph_path.read_text())
    edge_npz = np.load(edge_npz_path)

    raw_paths = []
    for e in raw_graph["edges"]:
        key = f"{e['id']}_coords_xyz_mm"
        if key in edge_npz:
            raw_paths.append(edge_npz[key])

    raw_lines = make_lines_from_paths(raw_paths)

    raw_endpoint_xyz = []
    raw_junction_xyz = []
    for nid, n in raw_graph["nodes"].items():
        xyz = np.asarray(n["xyz_mm"], dtype=float)
        if n["type"] == "endpoint":
            raw_endpoint_xyz.append(xyz)
        elif n["type"] == "junction":
            raw_junction_xyz.append(xyz)

    raw_endpoint_pts = poly_points(raw_endpoint_xyz)
    raw_junction_pts = poly_points(raw_junction_xyz)

    # -----------------------------
    # Load pruned/rooted graph
    # -----------------------------
    pruned_path = PRUNED_DIR / "centerline_graph_pruned.json"
    pruned = json.loads(pruned_path.read_text())
    root_id = pruned["root_id"]

    pruned_paths = []
    for e in pruned["edges"]:
        key = f"{e['id']}_coords_xyz_mm"
        if key in edge_npz:
            pts = edge_npz[key]
            # orient raw path toward parent -> child if necessary
            if e["parent"] == e["dst"] and e["child"] == e["src"]:
                pts = pts[::-1]
            pruned_paths.append(pts)

    pruned_lines = make_lines_from_paths(pruned_paths)

    pruned_root_pts = poly_points([pruned["nodes"][root_id]["xyz_mm"]])
    pruned_branch_xyz = []
    pruned_outlet_xyz = []

    # Compute child counts in pruned rooted tree
    child_count = {}
    for nid in pruned["nodes"]:
        child_count[nid] = 0
    for e in pruned["edges"]:
        child_count[e["parent"]] = child_count.get(e["parent"], 0) + 1

    for nid, n in pruned["nodes"].items():
        if nid == root_id:
            continue
        xyz = np.asarray(n["xyz_mm"], dtype=float)
        if child_count.get(nid, 0) >= 2:
            pruned_branch_xyz.append(xyz)
        elif child_count.get(nid, 0) == 0:
            pruned_outlet_xyz.append(xyz)

    pruned_branch_pts = poly_points(pruned_branch_xyz)
    pruned_outlet_pts = poly_points(pruned_outlet_xyz)

    # -----------------------------
    # Load compacted AirwayGraph
    # -----------------------------
    base, data, paths = load_pruned(CASE_ID)
    g = build_airway_graph_from_pruned(data, paths)

    compact_lines = compact_graph_to_lines(g)
    compact_root_pts, compact_branch_pts, compact_outlet_pts, compact_intermediate_pts = compact_graph_points(g)

    # -----------------------------
    # Plot
    # -----------------------------
    pv.global_theme.smooth_shading = True
    plotter = pv.Plotter(shape=(2, 2), off_screen=True, window_size=(2200, 1700))
    plotter.set_background("white")

    common_camera = None

    # (a) raw graph
    plotter.subplot(0, 0)
    plotter.add_text(
        "(a) Raw centerline graph\n"
        f"nodes = {raw_graph['num_nodes']}, edges = {raw_graph['num_edges']}",
        font_size=14,
        color="black",
    )
    plotter.add_mesh(crop_surface, color="lightgray", opacity=0.08, smooth_shading=True)
    if raw_lines.n_points:
        plotter.add_mesh(raw_lines.tube(radius=0.25), color="royalblue", opacity=0.75)
    if raw_endpoint_pts.n_points:
        plotter.add_mesh(raw_endpoint_pts, color="green", point_size=8, render_points_as_spheres=True)
    if raw_junction_pts.n_points:
        plotter.add_mesh(raw_junction_pts, color="orange", point_size=9, render_points_as_spheres=True)
    plotter.camera_position = "iso"
    common_camera = plotter.camera_position

    # (b) root selection
    plotter.subplot(0, 1)
    root_xyz = node_xyz_from_raw(raw_graph, root_id)
    root_pt = poly_points([root_xyz])

    plotter.add_text(
        "(b) Tracheal root selection\n"
        f"root = {root_id}\n"
        "selected by largest endpoint radius",
        font_size=14,
        color="black",
    )
    plotter.add_mesh(crop_surface, color="lightgray", opacity=0.10, smooth_shading=True)
    if raw_lines.n_points:
        plotter.add_mesh(raw_lines.tube(radius=0.22), color="lightsteelblue", opacity=0.55)
    plotter.add_mesh(root_pt, color="red", point_size=28, render_points_as_spheres=True)
    plotter.camera_position = common_camera

    # (c) pruned graph
    plotter.subplot(1, 0)
    plotter.add_text(
        "(c) Rooted/pruned proximal graph\n"
        f"nodes = {pruned['num_nodes']}, edges = {pruned['num_edges']}\n"
        f"root = {root_id}",
        font_size=14,
        color="black",
    )
    plotter.add_mesh(crop_surface, color="lightgray", opacity=0.10, smooth_shading=True)
    if pruned_lines.n_points:
        plotter.add_mesh(pruned_lines.tube(radius=0.55), color="darkorange", opacity=0.95)
    if pruned_root_pts.n_points:
        plotter.add_mesh(pruned_root_pts, color="red", point_size=24, render_points_as_spheres=True)
    if pruned_branch_pts.n_points:
        plotter.add_mesh(pruned_branch_pts, color="purple", point_size=18, render_points_as_spheres=True)
    if pruned_outlet_pts.n_points:
        plotter.add_mesh(pruned_outlet_pts, color="green", point_size=16, render_points_as_spheres=True)
    plotter.camera_position = common_camera

    # (d) compacted graph
    plotter.subplot(1, 1)
    plotter.add_text(
        "(d) Compacted reconstruction graph\n"
        f"nodes = {len(g.nodes)}, edges = {len(g.edges)}\n"
        f"root = 1, outlets = {len(g.outlet_nodes())}, Y2 nodes = {len(g.branch_nodes())}",
        font_size=14,
        color="black",
    )
    plotter.add_mesh(crop_surface, color="lightgray", opacity=0.10, smooth_shading=True)
    if compact_lines.n_points:
        plotter.add_mesh(compact_lines.tube(radius=0.65), color="crimson", opacity=0.95)
    if compact_root_pts.n_points:
        plotter.add_mesh(compact_root_pts, color="red", point_size=24, render_points_as_spheres=True)
    if compact_branch_pts.n_points:
        plotter.add_mesh(compact_branch_pts, color="purple", point_size=18, render_points_as_spheres=True)
    if compact_outlet_pts.n_points:
        plotter.add_mesh(compact_outlet_pts, color="green", point_size=16, render_points_as_spheres=True)
    if compact_intermediate_pts.n_points:
        plotter.add_mesh(compact_intermediate_pts, color="black", point_size=12, render_points_as_spheres=True)
    plotter.camera_position = common_camera

    plotter.screenshot(str(OUT_PNG))
    print("Saved:", OUT_PNG)


if __name__ == "__main__":
    main()
