from pathlib import Path
import json
import numpy as np
import pyvista as pv
import SimpleITK as sitk
import matplotlib.pyplot as plt
from skimage import measure

from scripts.convert_aeropath_pruned_to_airway_graph import (
    load_pruned,
    build_airway_graph_from_pruned,
)
from ct_respgeomlib.graph.shared_ports import build_shared_port_graph
from ct_respgeomlib.decompose.block_decomposition import build_block_decomposition


CASE_ID = "10"

RAW_DIR = Path(f"/datasets/CT_RespGeomLib/raw/AeroPath/data/{CASE_ID}")
PROC_DIR = Path(f"/datasets/CT_RespGeomLib/processed/AeroPath/case_{CASE_ID}")
GRAPH_DIR = PROC_DIR / "centerline_graph"
PRUNED_DIR = GRAPH_DIR / "pruned"
SMOKE_DIR = GRAPH_DIR / "ct_respgeomlib" / "proximal_world_smoke"

OUT_DIR = GRAPH_DIR / "paper_figures" / "architecture_assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CT_PATH = RAW_DIR / f"{CASE_ID}_CT_HR.nii.gz"
MASK_PATH = RAW_DIR / f"{CASE_ID}_CT_HR_label_airways.nii.gz"
LARGEST_PATH = PROC_DIR / "airway_largest_component_crop.nii.gz"
SKELETON_PATH = PROC_DIR / "airway_skeleton_crop.nii.gz"
RAW_GRAPH_JSON = GRAPH_DIR / "centerline_graph_raw.json"
RAW_EDGE_NPZ = GRAPH_DIR / "edge_paths.npz"
PRUNED_JSON = PRUNED_DIR / "centerline_graph_pruned.json"
RECON_MESH = SMOKE_DIR / f"aeropath_case_{CASE_ID}_proximal_world_mesh.vtp"

WINDOW_SIZE = (900, 1500)  # tall portrait; consistent with architecture panels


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
    return (np.linalg.inv(direction) @ rel.T).T / spacing[None, :]


def load_bool_nifti(path):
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
    return mask_to_surface(crop, img)


def make_lines(paths):
    points = []
    lines = []
    offset = 0

    for pts in paths:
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


def save_scene(items, out_path, camera="iso", zoom=1.15, focal_point=None):
    p = pv.Plotter(off_screen=True, window_size=WINDOW_SIZE)
    p.set_background("white")

    for geom, kwargs in items:
        if hasattr(geom, "n_points") and geom.n_points == 0:
            continue
        p.add_mesh(geom, **kwargs)

    p.camera_position = camera
    if focal_point is not None:
        p.camera.focal_point = focal_point
    if zoom:
        p.camera.zoom(zoom)

    p.screenshot(str(out_path))
    print("Saved:", out_path)


def save_ct_slice_with_mask_preview(ct_path, mask_path, out_path):
    ct_img = sitk.ReadImage(str(ct_path))
    mask_img = sitk.ReadImage(str(mask_path))

    ct = sitk.GetArrayFromImage(ct_img).astype(np.float32)
    mask = sitk.GetArrayFromImage(mask_img) > 0

    # choose a slice near large airway content
    z_counts = mask.sum(axis=(1, 2))
    z = int(np.argmax(z_counts))

    sl = ct[z]
    # lung-like window
    vmin, vmax = -1000, 500
    sl = np.clip(sl, vmin, vmax)

    fig = plt.figure(figsize=(6, 10), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.35])

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(sl, cmap="gray", vmin=vmin, vmax=vmax)
    ax1.axis("off")

    # bottom: quick maximum-intensity style mask projection
    ax2 = fig.add_subplot(gs[1, 0])
    proj = mask.max(axis=0).astype(float)
    ax2.imshow(proj, cmap="gray")
    ax2.axis("off")

    plt.tight_layout(pad=0.0)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("Saved:", out_path)


def add_port_disc(port, radius_scale=1.35):
    normal = np.asarray(port.normal, dtype=float)
    n = np.linalg.norm(normal)
    if n < 1e-12:
        return None
    normal = normal / n
    return pv.Disc(
        center=np.asarray(port.xyz, dtype=float),
        inner=0.0,
        outer=float(port.radius) * radius_scale,
        normal=normal,
        r_res=1,
        c_res=96,
    )


def add_arrow(origin, direction, scale=4.5):
    direction = np.asarray(direction, dtype=float)
    n = np.linalg.norm(direction)
    if n < 1e-12:
        return None
    direction = direction / n
    return pv.Arrow(
        start=np.asarray(origin, dtype=float),
        direction=direction,
        scale=scale,
        tip_length=0.28,
        tip_radius=0.12,
        shaft_radius=0.04,
    )


# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------
airway_img, airway_mask = load_bool_nifti(MASK_PATH)
largest_img, largest_mask = load_bool_nifti(LARGEST_PATH)
skel_img, skel_mask = load_bool_nifti(SKELETON_PATH)

airway_surface = mask_to_surface(airway_mask, airway_img)
largest_surface = mask_to_surface(largest_mask, largest_img)

raw_graph = json.loads(RAW_GRAPH_JSON.read_text())
edge_npz = np.load(RAW_EDGE_NPZ)
pruned = json.loads(PRUNED_JSON.read_text())
root_id = pruned["root_id"]

base, data, paths = load_pruned(CASE_ID)
g = build_airway_graph_from_pruned(data, paths)
pg = build_shared_port_graph(g, cut_radius_factor=2.0)
dec = build_block_decomposition(g, pg)
recon = pv.read(str(RECON_MESH))
ct_crop_surface = mask_crop_surface(airway_mask, airway_img, recon.bounds, margin_mm=14.0)

# skeleton points
skel_zyx = np.argwhere(skel_mask)
skel_idx_xyz = np.column_stack([skel_zyx[:, 2], skel_zyx[:, 1], skel_zyx[:, 0]])
skel_xyz = index_xyz_to_physical(skel_idx_xyz, skel_img)
skel_points = pv.PolyData(skel_xyz)

# raw graph lines and points
raw_paths = []
for e in raw_graph["edges"]:
    key = f"{e['id']}_coords_xyz_mm"
    if key in edge_npz:
        raw_paths.append(edge_npz[key])
raw_lines = make_lines(raw_paths)

raw_endpoint_xyz, raw_junction_xyz = [], []
for nid, n in raw_graph["nodes"].items():
    xyz = np.asarray(n["xyz_mm"], dtype=float)
    if n["type"] == "endpoint":
        raw_endpoint_xyz.append(xyz)
    elif n["type"] == "junction":
        raw_junction_xyz.append(xyz)

# pruned graph
pruned_paths = []
child_count = {nid: 0 for nid in pruned["nodes"]}
for e in pruned["edges"]:
    child_count[e["parent"]] = child_count.get(e["parent"], 0) + 1
    key = f"{e['id']}_coords_xyz_mm"
    if key in edge_npz:
        pts = edge_npz[key]
        if e["parent"] == e["dst"] and e["child"] == e["src"]:
            pts = pts[::-1]
        pruned_paths.append(pts)
pruned_lines = make_lines(pruned_paths)

pruned_root = np.asarray(pruned["nodes"][root_id]["xyz_mm"], dtype=float)
pruned_branch_xyz, pruned_outlet_xyz, pruned_faded_xyz = [], [], []
for nid, n in pruned["nodes"].items():
    if nid == root_id:
        continue
    xyz = np.asarray(n["xyz_mm"], dtype=float)
    if child_count.get(nid, 0) >= 2:
        pruned_branch_xyz.append(xyz)
    elif child_count.get(nid, 0) == 0:
        pruned_outlet_xyz.append(xyz)

# compact graph
compact_paths = [np.asarray(e.centerline, dtype=float) for e in g.edges.values()]
compact_lines = make_lines(compact_paths)

root_ids = {n.id for n in g.root_nodes()}
branch_ids = {n.id for n in g.branch_nodes()}
outlet_ids = {n.id for n in g.outlet_nodes()}

compact_root_xyz, compact_branch_xyz, compact_outlet_xyz = [], [], []
for nid, n in g.nodes.items():
    xyz = np.asarray(n.xyz, dtype=float)
    if nid in root_ids:
        compact_root_xyz.append(xyz)
    elif nid in branch_ids:
        compact_branch_xyz.append(xyz)
    elif nid in outlet_ids:
        compact_outlet_xyz.append(xyz)

# port groups
port_groups = {"inlet": [], "outlet": [], "junction_parent_cut": [], "junction_child_cut": []}
for port in pg.ports.values():
    if port.kind in port_groups:
        port_groups[port.kind].append(np.asarray(port.xyz, dtype=float))

# decomposition paths
cp_paths = []
for b in dec.blocks.values():
    if b.block_type == "curved_pipe":
        cp_paths.append(np.asarray(b.params["centerline_xyz"], dtype=float))
cp_lines = make_lines(cp_paths)

y2_paths = []
y2_centers = []
for b in dec.blocks.values():
    if b.block_type != "Y2":
        continue
    c = np.asarray(b.params["junction_center_xyz"], dtype=float)
    y2_centers.append(c)
    pp = np.asarray(pg.ports[b.input_ports[0]].xyz, dtype=float)
    c1 = np.asarray(pg.ports[b.output_ports[0]].xyz, dtype=float)
    c2 = np.asarray(pg.ports[b.output_ports[1]].xyz, dtype=float)
    y2_paths.append(np.vstack([pp, c]))
    y2_paths.append(np.vstack([c, c1]))
    y2_paths.append(np.vstack([c, c2]))
y2_lines = make_lines(y2_paths)

# ------------------------------------------------------------
# Export architecture stage assets
# ------------------------------------------------------------

# 1. Input CT + airway preview
save_ct_slice_with_mask_preview(
    CT_PATH,
    MASK_PATH,
    OUT_DIR / "arch_stage01_input_ct_and_airway_mask.png",
)

# 2. Segmentation/largest component
save_scene(
    [
        (airway_surface, dict(color="lightgray", opacity=0.23, smooth_shading=True)),
        (largest_surface, dict(color="tan", opacity=0.98, smooth_shading=True)),
    ],
    OUT_DIR / "arch_stage02_airway_segmentation_largest_component.png",
    zoom=1.20,
)

# 3. Skeletonization
save_scene(
    [
        (largest_surface, dict(color="lightgray", opacity=0.16, smooth_shading=True)),
        (skel_points, dict(color="crimson", point_size=5, render_points_as_spheres=True)),
    ],
    OUT_DIR / "arch_stage03_skeletonization.png",
    zoom=1.20,
)

# 4. Raw graph
save_scene(
    [
        (largest_surface, dict(color="lightgray", opacity=0.10, smooth_shading=True)),
        (raw_lines.tube(radius=0.35), dict(color="royalblue", opacity=0.95)),
        (poly_points(raw_junction_xyz), dict(color="orange", point_size=14, render_points_as_spheres=True)),
        (poly_points(raw_endpoint_xyz), dict(color="green", point_size=12, render_points_as_spheres=True)),
    ],
    OUT_DIR / "arch_stage04_raw_centerline_graph.png",
    zoom=1.20,
)

# 5. Rooting + pruning
save_scene(
    [
        (raw_lines.tube(radius=0.16), dict(color="lightgray", opacity=0.22)),
        (pruned_lines.tube(radius=0.60), dict(color="royalblue", opacity=0.95)),
        (poly_points([pruned_root]), dict(color="red", point_size=28, render_points_as_spheres=True)),
        (poly_points(pruned_branch_xyz), dict(color="orange", point_size=18, render_points_as_spheres=True)),
        (poly_points(pruned_outlet_xyz), dict(color="green", point_size=16, render_points_as_spheres=True)),
    ],
    OUT_DIR / "arch_stage05_rooting_and_proximal_pruning.png",
    zoom=1.45,
)

# 6. Shared-port graph with normals
items = [
    (compact_lines.tube(radius=0.55), dict(color="royalblue", opacity=0.92)),
    (poly_points(port_groups["inlet"]), dict(color="red", point_size=24, render_points_as_spheres=True)),
    (poly_points(port_groups["outlet"]), dict(color="green", point_size=20, render_points_as_spheres=True)),
    (poly_points(port_groups["junction_parent_cut"]), dict(color="black", point_size=16, render_points_as_spheres=True)),
    (poly_points(port_groups["junction_child_cut"]), dict(color="orange", point_size=16, render_points_as_spheres=True)),
]
for port in list(pg.ports.values())[:40]:
    disc = add_port_disc(port, radius_scale=1.25)
    if disc is not None:
        items.append((disc, dict(color="gold", opacity=0.38)))
    arr = add_arrow(port.xyz, port.normal, scale=3.2)
    if arr is not None:
        items.append((arr, dict(color="purple", opacity=0.75)))
save_scene(
    items,
    OUT_DIR / "arch_stage06_shared_port_graph.png",
    zoom=1.40,
)

# 7. Block decomposition
save_scene(
    [
        (cp_lines.tube(radius=0.90), dict(color="tomato", opacity=0.96)),
        (y2_lines.tube(radius=1.35), dict(color="royalblue", opacity=0.96)),
        (poly_points(y2_centers), dict(color="navy", point_size=20, render_points_as_spheres=True)),
        (poly_points(port_groups["junction_parent_cut"] + port_groups["junction_child_cut"]), dict(color="gold", point_size=14, render_points_as_spheres=True)),
    ],
    OUT_DIR / "arch_stage07_block_decomposition.png",
    zoom=1.45,
)

# 8. Reconstruction + validation overlay
save_scene(
    [
        (ct_crop_surface, dict(color="lightgray", opacity=0.20, smooth_shading=True)),
        (recon, dict(color="tomato", opacity=0.94, smooth_shading=True)),
        (poly_points(port_groups["inlet"]), dict(color="red", point_size=22, render_points_as_spheres=True)),
        (poly_points(port_groups["outlet"]), dict(color="green", point_size=18, render_points_as_spheres=True)),
    ],
    OUT_DIR / "arch_stage08_reconstruction_validation_overlay.png",
    zoom=1.25,
)

print("\nDone.")
print("Architecture assets saved to:", OUT_DIR)
