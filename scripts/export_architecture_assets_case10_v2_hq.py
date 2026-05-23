from pathlib import Path
import json
import numpy as np
import pyvista as pv
import SimpleITK as sitk
import matplotlib.pyplot as plt
from skimage import measure
from scipy import ndimage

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

OUT_DIR = GRAPH_DIR / "paper_figures" / "architecture_assets_v2_hq"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CT_PATH = RAW_DIR / f"{CASE_ID}_CT_HR.nii.gz"
MASK_PATH = RAW_DIR / f"{CASE_ID}_CT_HR_label_airways.nii.gz"
LARGEST_PATH = PROC_DIR / "airway_largest_component_crop.nii.gz"
SKELETON_PATH = PROC_DIR / "airway_skeleton_crop.nii.gz"
RAW_GRAPH_JSON = GRAPH_DIR / "centerline_graph_raw.json"
RAW_EDGE_NPZ = GRAPH_DIR / "edge_paths.npz"
PRUNED_JSON = PRUNED_DIR / "centerline_graph_pruned.json"
RECON_MESH = SMOKE_DIR / f"aeropath_case_{CASE_ID}_proximal_world_mesh.vtp"

WINDOW_SIZE = (1400, 1800)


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


def mask_to_surface(mask_zyx, img, offset_zyx=(0, 0, 0)):
    verts_zyx, faces, _, _ = measure.marching_cubes(mask_zyx.astype(np.float32), level=0.5)

    zoff, yoff, xoff = offset_zyx
    idx_xyz = np.column_stack([
        verts_zyx[:, 2] + xoff,
        verts_zyx[:, 1] + yoff,
        verts_zyx[:, 0] + zoff,
    ])
    verts_xyz = index_xyz_to_physical(idx_xyz, img)

    faces_pv = np.hstack([
        np.full((faces.shape[0], 1), 3, dtype=np.int64),
        faces.astype(np.int64),
    ]).ravel()

    return pv.PolyData(verts_xyz, faces_pv)


def mask_crop_surface(mask_zyx, img, bounds, margin_mm=16.0):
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
    return mask_to_surface(crop, img, offset_zyx=(zmin, ymin, xmin))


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


def save_scene(items, out_path, camera="iso", zoom=1.25, focal_point=None):
    p = pv.Plotter(off_screen=True, window_size=WINDOW_SIZE)
    p.set_background("white")
    p.enable_anti_aliasing("ssaa")

    try:
        p.enable_eye_dome_lighting()
    except Exception:
        pass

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


def choose_best_ct_slice(mask):
    # Prefer a slice around the carina/proximal branching, not just the largest trachea slice.
    z_counts = mask.sum(axis=(1, 2)).astype(float)
    if z_counts.max() <= 0:
        return mask.shape[0] // 2

    # Smooth counts and choose a high-content slice slightly below the largest proximal airway region.
    sm = ndimage.gaussian_filter1d(z_counts, sigma=3)
    candidates = np.where(sm > 0.35 * sm.max())[0]
    if len(candidates) == 0:
        return int(np.argmax(sm))

    return int(candidates[len(candidates) // 2])


def save_ct_slice(ct_path, mask_path, out_clean, out_overlay):
    ct_img = sitk.ReadImage(str(ct_path))
    mask_img = sitk.ReadImage(str(mask_path))

    ct = sitk.GetArrayFromImage(ct_img).astype(np.float32)
    mask = sitk.GetArrayFromImage(mask_img) > 0

    z = choose_best_ct_slice(mask)

    sl = ct[z]
    m = mask[z]

    vmin, vmax = -1000, 500
    slw = np.clip(sl, vmin, vmax)

    # Clean CT slice
    fig, ax = plt.subplots(figsize=(7.5, 7.5), dpi=450)
    ax.imshow(slw, cmap="gray", vmin=vmin, vmax=vmax)
    ax.axis("off")
    fig.savefig(out_clean, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)
    print("Saved:", out_clean)

    # CT with airway overlay/contour
    fig, ax = plt.subplots(figsize=(7.5, 7.5), dpi=450)
    ax.imshow(slw, cmap="gray", vmin=vmin, vmax=vmax)
    ax.contour(m.astype(float), levels=[0.5], colors=["#ff3333"], linewidths=1.2)
    ax.imshow(np.ma.masked_where(~m, m), cmap="autumn", alpha=0.35)
    ax.axis("off")
    fig.savefig(out_overlay, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)
    print("Saved:", out_overlay)

    return z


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


def add_arrow(origin, direction, scale=4.0):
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


# ---------------- Load data ----------------
ct_img = sitk.ReadImage(str(CT_PATH))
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
ct_crop_surface = mask_crop_surface(airway_mask, airway_img, recon.bounds, margin_mm=16.0)

# Skeleton
skel_zyx = np.argwhere(skel_mask)
skel_idx_xyz = np.column_stack([skel_zyx[:, 2], skel_zyx[:, 1], skel_zyx[:, 0]])
skel_xyz = index_xyz_to_physical(skel_idx_xyz, skel_img)
skel_points = pv.PolyData(skel_xyz)

# Raw graph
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

# Pruned graph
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
pruned_branch_xyz, pruned_outlet_xyz = [], []
for nid, n in pruned["nodes"].items():
    if nid == root_id:
        continue
    xyz = np.asarray(n["xyz_mm"], dtype=float)
    if child_count.get(nid, 0) >= 2:
        pruned_branch_xyz.append(xyz)
    elif child_count.get(nid, 0) == 0:
        pruned_outlet_xyz.append(xyz)

# Compact graph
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

# Ports
port_groups = {"inlet": [], "outlet": [], "junction_parent_cut": [], "junction_child_cut": []}
for port in pg.ports.values():
    if port.kind in port_groups:
        port_groups[port.kind].append(np.asarray(port.xyz, dtype=float))

# Blocks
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

# ---------------- Export HQ assets ----------------

z = save_ct_slice(
    CT_PATH,
    MASK_PATH,
    OUT_DIR / "hq_stage01a_real_ct_axial_slice.png",
    OUT_DIR / "hq_stage01b_real_ct_airway_overlay.png",
)

save_scene(
    [(airway_surface, dict(color="lightgray", opacity=0.96, smooth_shading=True))],
    OUT_DIR / "hq_stage01c_full_airway_mask_3d.png",
    zoom=1.28,
)

save_scene(
    [
        (airway_surface, dict(color="lightgray", opacity=0.18, smooth_shading=True)),
        (largest_surface, dict(color="tan", opacity=0.98, smooth_shading=True)),
    ],
    OUT_DIR / "hq_stage02_largest_component.png",
    zoom=1.28,
)

save_scene(
    [
        (largest_surface, dict(color="lightgray", opacity=0.13, smooth_shading=True)),
        (skel_points, dict(color="crimson", point_size=6, render_points_as_spheres=True)),
    ],
    OUT_DIR / "hq_stage03_skeleton.png",
    zoom=1.28,
)

save_scene(
    [
        (largest_surface, dict(color="lightgray", opacity=0.08, smooth_shading=True)),
        (raw_lines.tube(radius=0.36), dict(color="royalblue", opacity=0.96)),
        (poly_points(raw_junction_xyz), dict(color="orange", point_size=15, render_points_as_spheres=True)),
        (poly_points(raw_endpoint_xyz), dict(color="green", point_size=13, render_points_as_spheres=True)),
    ],
    OUT_DIR / "hq_stage04_raw_graph.png",
    zoom=1.28,
)

save_scene(
    [
        (raw_lines.tube(radius=0.15), dict(color="lightgray", opacity=0.20)),
        (pruned_lines.tube(radius=0.62), dict(color="royalblue", opacity=0.96)),
        (poly_points([pruned_root]), dict(color="red", point_size=30, render_points_as_spheres=True)),
        (poly_points(pruned_branch_xyz), dict(color="orange", point_size=19, render_points_as_spheres=True)),
        (poly_points(pruned_outlet_xyz), dict(color="green", point_size=17, render_points_as_spheres=True)),
    ],
    OUT_DIR / "hq_stage05_root_pruned_graph.png",
    zoom=1.55,
)

items = [
    (compact_lines.tube(radius=0.56), dict(color="royalblue", opacity=0.93)),
    (poly_points(port_groups["inlet"]), dict(color="red", point_size=25, render_points_as_spheres=True)),
    (poly_points(port_groups["outlet"]), dict(color="green", point_size=21, render_points_as_spheres=True)),
    (poly_points(port_groups["junction_parent_cut"]), dict(color="black", point_size=17, render_points_as_spheres=True)),
    (poly_points(port_groups["junction_child_cut"]), dict(color="orange", point_size=17, render_points_as_spheres=True)),
]
for port in list(pg.ports.values())[:40]:
    disc = add_port_disc(port, radius_scale=1.25)
    if disc is not None:
        items.append((disc, dict(color="gold", opacity=0.42)))
    arr = add_arrow(port.xyz, port.normal, scale=3.1)
    if arr is not None:
        items.append((arr, dict(color="purple", opacity=0.78)))
save_scene(
    items,
    OUT_DIR / "hq_stage06_shared_port_graph.png",
    zoom=1.50,
)

save_scene(
    [
        (cp_lines.tube(radius=0.92), dict(color="tomato", opacity=0.96)),
        (y2_lines.tube(radius=1.36), dict(color="royalblue", opacity=0.96)),
        (poly_points(y2_centers), dict(color="navy", point_size=21, render_points_as_spheres=True)),
        (poly_points(port_groups["junction_parent_cut"] + port_groups["junction_child_cut"]), dict(color="gold", point_size=15, render_points_as_spheres=True)),
    ],
    OUT_DIR / "hq_stage07_block_decomposition.png",
    zoom=1.55,
)

save_scene(
    [
        (ct_crop_surface, dict(color="lightgray", opacity=0.21, smooth_shading=True)),
        (recon, dict(color="tomato", opacity=0.95, smooth_shading=True)),
        (poly_points(port_groups["inlet"]), dict(color="red", point_size=24, render_points_as_spheres=True)),
        (poly_points(port_groups["outlet"]), dict(color="green", point_size=19, render_points_as_spheres=True)),
    ],
    OUT_DIR / "hq_stage08_reconstruction_overlay.png",
    zoom=1.33,
)

save_scene(
    [(recon, dict(color="tomato", opacity=0.96, smooth_shading=True))],
    OUT_DIR / "hq_stage08b_reconstruction_only.png",
    zoom=1.33,
)

print("\nDone.")
print("Best CT slice z-index:", z)
print("High-quality architecture assets saved to:", OUT_DIR)
