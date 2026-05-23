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
from ct_respgeomlib.graph.shared_ports import build_shared_port_graph
from ct_respgeomlib.decompose.block_decomposition import build_block_decomposition


CASE_ID = "10"

RAW_DATA_DIR = Path(f"/datasets/CT_RespGeomLib/raw/AeroPath/data/{CASE_ID}")
PROC_DIR = Path(f"/datasets/CT_RespGeomLib/processed/AeroPath/case_{CASE_ID}")
GRAPH_DIR = PROC_DIR / "centerline_graph"
PRUNED_DIR = GRAPH_DIR / "pruned"
SMOKE_DIR = GRAPH_DIR / "ct_respgeomlib" / "proximal_world_smoke"

OUT_DIR = GRAPH_DIR / "paper_figures" / "single_panels"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MASK_PATH = RAW_DATA_DIR / f"{CASE_ID}_CT_HR_label_airways.nii.gz"
LARGEST_COMPONENT_PATH = PROC_DIR / "airway_largest_component_crop.nii.gz"
SKELETON_PATH = PROC_DIR / "airway_skeleton_crop.nii.gz"
RAW_GRAPH_JSON = GRAPH_DIR / "centerline_graph_raw.json"
RAW_EDGE_NPZ = GRAPH_DIR / "edge_paths.npz"
PRUNED_JSON = PRUNED_DIR / "centerline_graph_pruned.json"
RECON_MESH_PATH = SMOKE_DIR / f"aeropath_case_{CASE_ID}_proximal_world_mesh.vtp"


# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------
def index_xyz_to_physical(idx_xyz, img):
    spacing = np.asarray(img.GetSpacing(), dtype=float)
    origin = np.asarray(img.GetOrigin(), dtype=float)
    direction = np.asarray(img.GetDirection(), dtype=float).reshape(3, 3)
    return origin[None, :] + (direction @ (idx_xyz * spacing[None, :]).T).T


def physical_to_index_xyz(points_xyz, img):
    spacing = np.asarray(img.GetSpacing(), dtype=float)
    origin = np.asarray(img.GetOrigin(), dtype=float)
    direction = np.asarray(img.GetDirection(), dtype=float).reshape(3, 3)

    rel = points_xyz - origin[None, :]
    idx_xyz = (np.linalg.inv(direction) @ rel.T).T / spacing[None, :]
    return idx_xyz


def load_nifti_bool(path):
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img) > 0
    return img, arr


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


def save_scene(mesh_items, out_path, camera=None, window_size=(1400, 1400), bg="white"):
    plotter = pv.Plotter(off_screen=True, window_size=window_size)
    plotter.set_background(bg)

    for item in mesh_items:
        geom = item["geom"]
        kwargs = item.get("kwargs", {})

        # Skip optional empty point/line groups.
        if hasattr(geom, "n_points") and geom.n_points == 0:
            continue

        plotter.add_mesh(geom, **kwargs)

    if camera is not None:
        plotter.camera_position = camera
    else:
        plotter.camera_position = "iso"

    plotter.screenshot(str(out_path))
    print("Saved:", out_path)


def save_scene_with_zoom(mesh_items, out_path, focal_point=None, zoom=None, window_size=(1400, 1400), bg="white"):
    plotter = pv.Plotter(off_screen=True, window_size=window_size)
    plotter.set_background(bg)

    for item in mesh_items:
        geom = item["geom"]
        kwargs = item.get("kwargs", {})

        # Skip optional empty point/line groups.
        if hasattr(geom, "n_points") and geom.n_points == 0:
            continue

        plotter.add_mesh(geom, **kwargs)

    plotter.camera_position = "iso"
    if focal_point is not None:
        plotter.camera.focal_point = focal_point
    if zoom is not None:
        plotter.camera.zoom(zoom)

    plotter.screenshot(str(out_path))
    print("Saved:", out_path)


def add_port_disc_mesh(port, radius_scale=1.35):
    center = np.asarray(port.xyz, dtype=float)
    normal = np.asarray(port.normal, dtype=float)
    n = np.linalg.norm(normal)
    if n < 1e-12:
        return None
    normal = normal / n
    disc = pv.Disc(
        center=center,
        inner=0.0,
        outer=float(port.radius) * radius_scale,
        normal=normal,
        r_res=1,
        c_res=96,
    )
    return disc


def add_arrow_mesh(origin, direction, scale=7.0):
    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)
    n = np.linalg.norm(direction)
    if n < 1e-12:
        return None
    direction = direction / n
    return pv.Arrow(
        start=origin,
        direction=direction,
        scale=scale,
        tip_length=0.28,
        tip_radius=0.13,
        shaft_radius=0.045,
    )


# ------------------------------------------------------------
# Load common data
# ------------------------------------------------------------
airway_img, airway_mask = load_nifti_bool(MASK_PATH)
largest_img, largest_mask = load_nifti_bool(LARGEST_COMPONENT_PATH)
skel_img, skel_mask = load_nifti_bool(SKELETON_PATH)

airway_surface = mask_to_surface(airway_mask, airway_img)
largest_surface = mask_to_surface(largest_mask, largest_img)

skel_coords_zyx = np.argwhere(skel_mask)
skel_idx_xyz = np.column_stack([skel_coords_zyx[:, 2], skel_coords_zyx[:, 1], skel_coords_zyx[:, 0]])
skel_xyz = index_xyz_to_physical(skel_idx_xyz, skel_img)
skel_points = pv.PolyData(skel_xyz)

raw_graph = json.loads(RAW_GRAPH_JSON.read_text())
raw_edge_npz = np.load(RAW_EDGE_NPZ)
pruned = json.loads(PRUNED_JSON.read_text())
root_id = pruned["root_id"]

base, data, paths = load_pruned(CASE_ID)
g = build_airway_graph_from_pruned(data, paths)
pg = build_shared_port_graph(g, cut_radius_factor=2.0)
dec = build_block_decomposition(g, pg)
recon = pv.read(str(RECON_MESH_PATH))

ct_crop_surface = mask_crop_surface(airway_mask, airway_img, recon.bounds, margin_mm=14.0)

common_camera = "iso"


# ------------------------------------------------------------
# Figure 2 singles
# ------------------------------------------------------------
save_scene(
    [{"geom": airway_surface, "kwargs": dict(color="lightgray", opacity=0.95, smooth_shading=True)}],
    OUT_DIR / "fig2a_ct_airway_mask.png",
    camera=common_camera,
)

save_scene(
    [{"geom": largest_surface, "kwargs": dict(color="tan", opacity=0.96, smooth_shading=True)}],
    OUT_DIR / "fig2b_largest_component.png",
    camera=common_camera,
)

save_scene(
    [
        {"geom": largest_surface, "kwargs": dict(color="lightgray", opacity=0.16, smooth_shading=True)},
        {"geom": skel_points, "kwargs": dict(color="crimson", point_size=5, render_points_as_spheres=True)},
    ],
    OUT_DIR / "fig2c_skeleton.png",
    camera=common_camera,
)

raw_paths = []
for e in raw_graph["edges"]:
    key = f"{e['id']}_coords_xyz_mm"
    if key in raw_edge_npz:
        raw_paths.append(raw_edge_npz[key])
raw_lines = make_lines_from_paths(raw_paths)

raw_endpoint_xyz, raw_junction_xyz = [], []
for nid, n in raw_graph["nodes"].items():
    xyz = np.asarray(n["xyz_mm"], dtype=float)
    if n["type"] == "endpoint":
        raw_endpoint_xyz.append(xyz)
    elif n["type"] == "junction":
        raw_junction_xyz.append(xyz)

save_scene(
    [
        {"geom": largest_surface, "kwargs": dict(color="lightgray", opacity=0.10, smooth_shading=True)},
        {"geom": raw_lines.tube(radius=0.35), "kwargs": dict(color="royalblue", opacity=0.95)},
        {"geom": poly_points(raw_endpoint_xyz), "kwargs": dict(color="green", point_size=12, render_points_as_spheres=True)},
        {"geom": poly_points(raw_junction_xyz), "kwargs": dict(color="orange", point_size=14, render_points_as_spheres=True)},
    ],
    OUT_DIR / "fig2d_raw_graph.png",
    camera=common_camera,
)

# ------------------------------------------------------------
# Figure 3 singles
# ------------------------------------------------------------
save_scene(
    [
        {"geom": largest_surface, "kwargs": dict(color="lightgray", opacity=0.08, smooth_shading=True)},
        {"geom": raw_lines.tube(radius=0.25), "kwargs": dict(color="royalblue", opacity=0.75)},
        {"geom": poly_points(raw_endpoint_xyz), "kwargs": dict(color="green", point_size=8, render_points_as_spheres=True)},
        {"geom": poly_points(raw_junction_xyz), "kwargs": dict(color="orange", point_size=9, render_points_as_spheres=True)},
    ],
    OUT_DIR / "fig3a_raw_graph.png",
    camera=common_camera,
)

root_xyz = np.asarray(raw_graph["nodes"][root_id]["xyz_mm"], dtype=float)
save_scene(
    [
        {"geom": largest_surface, "kwargs": dict(color="lightgray", opacity=0.10, smooth_shading=True)},
        {"geom": raw_lines.tube(radius=0.22), "kwargs": dict(color="lightsteelblue", opacity=0.55)},
        {"geom": poly_points([root_xyz]), "kwargs": dict(color="red", point_size=28, render_points_as_spheres=True)},
    ],
    OUT_DIR / "fig3b_root_selection.png",
    camera=common_camera,
)

pruned_paths = []
child_count = {nid: 0 for nid in pruned["nodes"]}
for e in pruned["edges"]:
    child_count[e["parent"]] = child_count.get(e["parent"], 0) + 1
    key = f"{e['id']}_coords_xyz_mm"
    if key in raw_edge_npz:
        pts = raw_edge_npz[key]
        if e["parent"] == e["dst"] and e["child"] == e["src"]:
            pts = pts[::-1]
        pruned_paths.append(pts)

pruned_lines = make_lines_from_paths(pruned_paths)
pruned_branch_xyz, pruned_outlet_xyz = [], []
for nid, n in pruned["nodes"].items():
    if nid == root_id:
        continue
    xyz = np.asarray(n["xyz_mm"], dtype=float)
    if child_count.get(nid, 0) >= 2:
        pruned_branch_xyz.append(xyz)
    elif child_count.get(nid, 0) == 0:
        pruned_outlet_xyz.append(xyz)

save_scene(
    [
        {"geom": largest_surface, "kwargs": dict(color="lightgray", opacity=0.10, smooth_shading=True)},
        {"geom": pruned_lines.tube(radius=0.55), "kwargs": dict(color="darkorange", opacity=0.95)},
        {"geom": poly_points([pruned["nodes"][root_id]["xyz_mm"]]), "kwargs": dict(color="red", point_size=24, render_points_as_spheres=True)},
        {"geom": poly_points(pruned_branch_xyz), "kwargs": dict(color="purple", point_size=18, render_points_as_spheres=True)},
        {"geom": poly_points(pruned_outlet_xyz), "kwargs": dict(color="green", point_size=16, render_points_as_spheres=True)},
    ],
    OUT_DIR / "fig3c_pruned_graph.png",
    camera=common_camera,
)

compact_paths = [np.asarray(e.centerline, dtype=float) for e in g.edges.values()]
compact_lines = make_lines_from_paths(compact_paths)
root_ids = {n.id for n in g.root_nodes()}
branch_ids = {n.id for n in g.branch_nodes()}
outlet_ids = {n.id for n in g.outlet_nodes()}

compact_root_xyz, compact_branch_xyz, compact_outlet_xyz, compact_intermediate_xyz = [], [], [], []
for nid, n in g.nodes.items():
    xyz = np.asarray(n.xyz, dtype=float)
    if nid in root_ids:
        compact_root_xyz.append(xyz)
    elif nid in branch_ids:
        compact_branch_xyz.append(xyz)
    elif nid in outlet_ids:
        compact_outlet_xyz.append(xyz)
    else:
        compact_intermediate_xyz.append(xyz)

save_scene(
    [
        {"geom": largest_surface, "kwargs": dict(color="lightgray", opacity=0.10, smooth_shading=True)},
        {"geom": compact_lines.tube(radius=0.65), "kwargs": dict(color="crimson", opacity=0.95)},
        {"geom": poly_points(compact_root_xyz), "kwargs": dict(color="red", point_size=24, render_points_as_spheres=True)},
        {"geom": poly_points(compact_branch_xyz), "kwargs": dict(color="purple", point_size=18, render_points_as_spheres=True)},
        {"geom": poly_points(compact_outlet_xyz), "kwargs": dict(color="green", point_size=16, render_points_as_spheres=True)},
        {"geom": poly_points(compact_intermediate_xyz), "kwargs": dict(color="black", point_size=12, render_points_as_spheres=True)},
    ],
    OUT_DIR / "fig3d_compacted_graph.png",
    camera=common_camera,
)

# ------------------------------------------------------------
# Figure 4 singles (v2-style local bifurcation)
# ------------------------------------------------------------
y2s = [b for b in dec.blocks.values() if b.block_type == "Y2"]
y2 = None
for b in y2s:
    if "N0165" in b.id:
        y2 = b
        break
if y2 is None:
    y2 = y2s[0]

selected_ports = set(y2.input_ports + y2.output_ports)
connected_curves = []
for b in dec.blocks.values():
    if b.block_type != "curved_pipe":
        continue
    if set(b.input_ports + b.output_ports).intersection(selected_ports):
        connected_curves.append(b)

center = np.asarray(y2.params["junction_center_xyz"], dtype=float)
parent_port = pg.ports[y2.input_ports[0]]
child_ports = [pg.ports[y2.output_ports[0]], pg.ports[y2.output_ports[1]]]

def clip_curve_near_region(pts, center, radius=55.0):
    pts = np.asarray(pts, dtype=float)
    d = np.linalg.norm(pts - center[None, :], axis=1)
    keep = d < radius
    if keep.sum() < 2:
        return pts
    idx = np.where(keep)[0]
    lo = max(idx.min() - 2, 0)
    hi = min(idx.max() + 3, len(pts))
    return pts[lo:hi]

curve_paths = [clip_curve_near_region(np.asarray(b.params["centerline_xyz"], dtype=float), center) for b in connected_curves]
curve_lines = make_lines_from_paths(curve_paths)
y2_paths = [
    np.vstack([np.asarray(parent_port.xyz, dtype=float), center]),
    np.vstack([center, np.asarray(child_ports[0].xyz, dtype=float)]),
    np.vstack([center, np.asarray(child_ports[1].xyz, dtype=float)]),
]
y2_lines = make_lines_from_paths(y2_paths)

all_xyz = [center, np.asarray(parent_port.xyz), np.asarray(child_ports[0].xyz), np.asarray(child_ports[1].xyz)]
for pts in curve_paths:
    all_xyz.extend(list(pts))
all_xyz = np.asarray(all_xyz)
mid = all_xyz.mean(axis=0)

save_scene_with_zoom(
    [
        {"geom": curve_lines.tube(radius=0.85), "kwargs": dict(color="tomato", opacity=0.80)},
        {"geom": y2_lines.tube(radius=1.30), "kwargs": dict(color="royalblue", opacity=0.96)},
        {"geom": poly_points([center]), "kwargs": dict(color="navy", point_size=28, render_points_as_spheres=True)},
        {"geom": poly_points([np.asarray(parent_port.xyz)]), "kwargs": dict(color="black", point_size=20, render_points_as_spheres=True)},
        {"geom": poly_points([np.asarray(child_ports[0].xyz), np.asarray(child_ports[1].xyz)]), "kwargs": dict(color="orange", point_size=20, render_points_as_spheres=True)},
    ],
    OUT_DIR / "fig4a_local_bifurcation.png",
    focal_point=mid,
    zoom=1.8,
)

panel_b_items = [
    {"geom": curve_lines.tube(radius=0.55), "kwargs": dict(color="tomato", opacity=0.32)},
    {"geom": y2_lines.tube(radius=0.85), "kwargs": dict(color="royalblue", opacity=0.70)},
    {"geom": poly_points([np.asarray(parent_port.xyz)]), "kwargs": dict(color="black", point_size=20, render_points_as_spheres=True)},
    {"geom": poly_points([np.asarray(child_ports[0].xyz), np.asarray(child_ports[1].xyz)]), "kwargs": dict(color="orange", point_size=20, render_points_as_spheres=True)},
    {"geom": poly_points([center]), "kwargs": dict(color="navy", point_size=24, render_points_as_spheres=True)},
]
for p, col in [(parent_port, "gray"), (child_ports[0], "gold"), (child_ports[1], "gold")]:
    disc = add_port_disc_mesh(p, radius_scale=1.45)
    if disc is not None:
        panel_b_items.append({"geom": disc, "kwargs": dict(color=col, opacity=0.55)})
    arr = add_arrow_mesh(p.xyz, p.normal, scale=5.2)
    if arr is not None:
        panel_b_items.append({"geom": arr, "kwargs": dict(color="black", opacity=0.95)})

save_scene_with_zoom(panel_b_items, OUT_DIR / "fig4b_shared_cut_ports.png", focal_point=mid, zoom=1.8)

panel_c_items = [
    {"geom": curve_lines.tube(radius=1.00), "kwargs": dict(color="tomato", opacity=0.92)},
    {"geom": y2_lines.tube(radius=1.45), "kwargs": dict(color="royalblue", opacity=0.94)},
    {"geom": poly_points([np.asarray(parent_port.xyz)]), "kwargs": dict(color="black", point_size=22, render_points_as_spheres=True)},
    {"geom": poly_points([np.asarray(child_ports[0].xyz), np.asarray(child_ports[1].xyz)]), "kwargs": dict(color="orange", point_size=22, render_points_as_spheres=True)},
    {"geom": poly_points([center]), "kwargs": dict(color="navy", point_size=25, render_points_as_spheres=True)},
]
for p in [parent_port] + child_ports:
    disc = add_port_disc_mesh(p, radius_scale=1.50)
    if disc is not None:
        panel_c_items.append({"geom": disc, "kwargs": dict(color="gold", opacity=0.55)})

save_scene_with_zoom(panel_c_items, OUT_DIR / "fig4c_shared_port_connectivity.png", focal_point=mid, zoom=1.8)

# ------------------------------------------------------------
# Figure 5 singles
# ------------------------------------------------------------
port_groups = {"inlet": [], "outlet": [], "junction_parent_cut": [], "junction_child_cut": []}
for p in pg.ports.values():
    if p.kind in port_groups:
        port_groups[p.kind].append(np.asarray(p.xyz, dtype=float))

save_scene(
    [
        {"geom": largest_surface, "kwargs": dict(color="lightgray", opacity=0.10, smooth_shading=True)},
        {"geom": compact_lines.tube(radius=0.65), "kwargs": dict(color="crimson", opacity=0.95)},
        {"geom": poly_points(compact_root_xyz), "kwargs": dict(color="red", point_size=24, render_points_as_spheres=True)},
        {"geom": poly_points(compact_branch_xyz), "kwargs": dict(color="purple", point_size=18, render_points_as_spheres=True)},
        {"geom": poly_points(compact_outlet_xyz), "kwargs": dict(color="green", point_size=16, render_points_as_spheres=True)},
    ],
    OUT_DIR / "fig5a_compacted_airway_graph.png",
    camera=common_camera,
)

# shared port graph without arrows for cleanliness
save_scene(
    [
        {"geom": largest_surface, "kwargs": dict(color="lightgray", opacity=0.08, smooth_shading=True)},
        {"geom": compact_lines.tube(radius=0.45), "kwargs": dict(color="lightsteelblue", opacity=0.75)},
        {"geom": poly_points(port_groups["inlet"]), "kwargs": dict(color="red", point_size=24, render_points_as_spheres=True)},
        {"geom": poly_points(port_groups["outlet"]), "kwargs": dict(color="green", point_size=20, render_points_as_spheres=True)},
        {"geom": poly_points(port_groups["junction_parent_cut"]), "kwargs": dict(color="black", point_size=16, render_points_as_spheres=True)},
        {"geom": poly_points(port_groups["junction_child_cut"]), "kwargs": dict(color="orange", point_size=16, render_points_as_spheres=True)},
    ],
    OUT_DIR / "fig5b_shared_port_graph.png",
    camera=common_camera,
)

cp_paths = []
for b in dec.blocks.values():
    if b.block_type == "curved_pipe":
        cp_paths.append(np.asarray(b.params["centerline_xyz"], dtype=float))
cp_lines = make_lines_from_paths(cp_paths)

y2_centers = []
y2_paths_full = []
for b in dec.blocks.values():
    if b.block_type != "Y2":
        continue
    c = np.asarray(b.params["junction_center_xyz"], dtype=float)
    y2_centers.append(c)
    pp = np.asarray(pg.ports[b.input_ports[0]].xyz, dtype=float)
    c1 = np.asarray(pg.ports[b.output_ports[0]].xyz, dtype=float)
    c2 = np.asarray(pg.ports[b.output_ports[1]].xyz, dtype=float)
    y2_paths_full.append(np.vstack([pp, c]))
    y2_paths_full.append(np.vstack([c, c1]))
    y2_paths_full.append(np.vstack([c, c2]))
y2_lines_full = make_lines_from_paths(y2_paths_full)

save_scene(
    [
        {"geom": largest_surface, "kwargs": dict(color="lightgray", opacity=0.08, smooth_shading=True)},
        {"geom": cp_lines.tube(radius=0.80), "kwargs": dict(color="tomato", opacity=0.96)},
        {"geom": y2_lines_full.tube(radius=1.25), "kwargs": dict(color="royalblue", opacity=0.96)},
        {"geom": poly_points(y2_centers), "kwargs": dict(color="navy", point_size=20, render_points_as_spheres=True)},
        {"geom": poly_points(port_groups["junction_parent_cut"]), "kwargs": dict(color="black", point_size=12, render_points_as_spheres=True)},
        {"geom": poly_points(port_groups["junction_child_cut"]), "kwargs": dict(color="orange", point_size=12, render_points_as_spheres=True)},
        {"geom": poly_points(port_groups["outlet"]), "kwargs": dict(color="green", point_size=14, render_points_as_spheres=True)},
    ],
    OUT_DIR / "fig5c_block_decomposition.png",
    camera=common_camera,
)

save_scene(
    [
        {"geom": largest_surface, "kwargs": dict(color="lightgray", opacity=0.15, smooth_shading=True)},
        {"geom": recon, "kwargs": dict(color="tomato", opacity=0.92, smooth_shading=True)},
        {"geom": poly_points(port_groups["inlet"]), "kwargs": dict(color="red", point_size=22, render_points_as_spheres=True)},
        {"geom": poly_points(port_groups["outlet"]), "kwargs": dict(color="green", point_size=18, render_points_as_spheres=True)},
    ],
    OUT_DIR / "fig5d_ct_world_reconstruction.png",
    camera=common_camera,
)

# ------------------------------------------------------------
# Figure 7 singles
# ------------------------------------------------------------
save_scene(
    [{"geom": ct_crop_surface, "kwargs": dict(color="lightgray", opacity=0.42, smooth_shading=True)}],
    OUT_DIR / "fig7a_ct_mask_surface.png",
    camera=common_camera,
)

save_scene(
    [
        {"geom": ct_crop_surface, "kwargs": dict(color="lightgray", opacity=0.22, smooth_shading=True)},
        {"geom": recon, "kwargs": dict(color="tomato", opacity=0.94, smooth_shading=True)},
    ],
    OUT_DIR / "fig7b_overlay.png",
    camera=common_camera,
)

save_scene(
    [{"geom": recon, "kwargs": dict(color="tomato", opacity=0.90, smooth_shading=True)}],
    OUT_DIR / "fig7c_reconstruction_only.png",
    camera=common_camera,
)

print("\nAll single-panel exports completed.")
print("Output directory:", OUT_DIR)
