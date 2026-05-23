from pathlib import Path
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

PROC_DIR = Path(f"/datasets/CT_RespGeomLib/processed/AeroPath/case_{CASE_ID}")
GRAPH_DIR = PROC_DIR / "centerline_graph"
OUT_DIR = GRAPH_DIR / "paper_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PNG = OUT_DIR / f"fig5_case_{CASE_ID}_shared_port_block_decomposition.png"

MASK_CROP = PROC_DIR / "airway_largest_component_crop.nii.gz"
MESH_PATH = (
    GRAPH_DIR
    / "ct_respgeomlib"
    / "proximal_world_smoke"
    / f"aeropath_case_{CASE_ID}_proximal_world_mesh.vtp"
)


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


def graph_lines(g):
    paths = []
    for e in g.edges.values():
        paths.append(np.asarray(e.centerline, dtype=float))
    return make_lines_from_paths(paths)


def graph_nodes(g):
    root_xyz, branch_xyz, outlet_xyz = [], [], []

    root_ids = {n.id for n in g.root_nodes()}
    branch_ids = {n.id for n in g.branch_nodes()}
    outlet_ids = {n.id for n in g.outlet_nodes()}

    for nid, n in g.nodes.items():
        xyz = np.asarray(n.xyz, dtype=float)
        if nid in root_ids:
            root_xyz.append(xyz)
        elif nid in branch_ids:
            branch_xyz.append(xyz)
        elif nid in outlet_ids:
            outlet_xyz.append(xyz)

    return poly_points(root_xyz), poly_points(branch_xyz), poly_points(outlet_xyz)


def port_points_by_kind(pg):
    groups = {
        "inlet": [],
        "outlet": [],
        "junction_parent_cut": [],
        "junction_child_cut": [],
    }

    for p in pg.ports.values():
        if p.kind in groups:
            groups[p.kind].append(np.asarray(p.xyz, dtype=float))

    return {k: poly_points(v) for k, v in groups.items()}


def add_port_arrows(plotter, pg, scale=5.0, max_arrows=80):
    count = 0
    for p in pg.ports.values():
        if count >= max_arrows:
            break

        origin = np.asarray(p.xyz, dtype=float)
        direction = np.asarray(p.normal, dtype=float)
        n = np.linalg.norm(direction)
        if n < 1e-12:
            continue
        direction = direction / n

        arrow = pv.Arrow(
            start=origin,
            direction=direction,
            scale=float(scale),
            tip_length=0.25,
            tip_radius=0.08,
            shaft_radius=0.025,
        )
        plotter.add_mesh(arrow, color="black", opacity=0.75)
        count += 1


def curved_pipe_paths(dec):
    paths = []
    for b in dec.blocks.values():
        if b.block_type == "curved_pipe":
            pts = np.asarray(b.params["centerline_xyz"], dtype=float)
            paths.append(pts)
    return paths


def y2_junction_paths(dec, pg):
    paths = []
    centers = []

    for b in dec.blocks.values():
        if b.block_type != "Y2":
            continue

        center = np.asarray(b.params["junction_center_xyz"], dtype=float)
        centers.append(center)

        parent = np.asarray(pg.ports[b.input_ports[0]].xyz, dtype=float)
        child1 = np.asarray(pg.ports[b.output_ports[0]].xyz, dtype=float)
        child2 = np.asarray(pg.ports[b.output_ports[1]].xyz, dtype=float)

        paths.append(np.vstack([parent, center]))
        paths.append(np.vstack([center, child1]))
        paths.append(np.vstack([center, child2]))

    return paths, centers


def main():
    # ------------------------------------------------------------
    # Load graph/decomposition
    # ------------------------------------------------------------
    base, data, paths = load_pruned(CASE_ID)
    g = build_airway_graph_from_pruned(data, paths)
    pg = build_shared_port_graph(g, cut_radius_factor=2.0)
    dec = build_block_decomposition(g, pg)

    # ------------------------------------------------------------
    # Load context mask and final reconstruction mesh
    # ------------------------------------------------------------
    crop_img, crop_mask = load_nifti_bool(MASK_CROP)
    crop_surface = mask_to_surface(crop_mask, crop_img)

    recon_mesh = pv.read(str(MESH_PATH)) if MESH_PATH.exists() else None

    # ------------------------------------------------------------
    # Prepare geometry
    # ------------------------------------------------------------
    g_lines = graph_lines(g)
    root_pts, branch_pts, outlet_pts = graph_nodes(g)

    port_groups = port_points_by_kind(pg)

    cp_lines = make_lines_from_paths(curved_pipe_paths(dec))
    y2_paths, y2_centers = y2_junction_paths(dec, pg)
    y2_lines = make_lines_from_paths(y2_paths)
    y2_center_pts = poly_points(y2_centers)

    block_hist = {}
    for b in dec.blocks.values():
        block_hist[b.block_type] = block_hist.get(b.block_type, 0) + 1

    # ------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------
    pv.global_theme.smooth_shading = True
    plotter = pv.Plotter(shape=(2, 2), off_screen=True, window_size=(2200, 1700))
    plotter.set_background("white")

    common_camera = None

    # (a) compact graph
    plotter.subplot(0, 0)
    plotter.add_text(
        "(a) Compacted airway graph\n"
        f"nodes = {len(g.nodes)}, edges = {len(g.edges)}\n"
        f"root = 1, outlets = {len(g.outlet_nodes())}, Y2 nodes = {len(g.branch_nodes())}",
        font_size=14,
        color="black",
    )
    plotter.add_mesh(crop_surface, color="lightgray", opacity=0.10, smooth_shading=True)
    if g_lines.n_points:
        plotter.add_mesh(g_lines.tube(radius=0.65), color="crimson", opacity=0.95)
    if root_pts.n_points:
        plotter.add_mesh(root_pts, color="red", point_size=24, render_points_as_spheres=True)
    if branch_pts.n_points:
        plotter.add_mesh(branch_pts, color="purple", point_size=18, render_points_as_spheres=True)
    if outlet_pts.n_points:
        plotter.add_mesh(outlet_pts, color="green", point_size=16, render_points_as_spheres=True)
    plotter.camera_position = "iso"
    common_camera = plotter.camera_position

    # (b) shared ports
    plotter.subplot(0, 1)
    plotter.add_text(
        "(b) Shared-port graph\n"
        f"shared ports = {len(pg.ports)}\n"
        "black arrows = interface normals",
        font_size=14,
        color="black",
    )
    plotter.add_mesh(crop_surface, color="lightgray", opacity=0.08, smooth_shading=True)
    if g_lines.n_points:
        plotter.add_mesh(g_lines.tube(radius=0.45), color="lightsteelblue", opacity=0.75)

    if port_groups["inlet"].n_points:
        plotter.add_mesh(port_groups["inlet"], color="red", point_size=24, render_points_as_spheres=True)
    if port_groups["outlet"].n_points:
        plotter.add_mesh(port_groups["outlet"], color="green", point_size=20, render_points_as_spheres=True)
    if port_groups["junction_parent_cut"].n_points:
        plotter.add_mesh(port_groups["junction_parent_cut"], color="black", point_size=16, render_points_as_spheres=True)
    if port_groups["junction_child_cut"].n_points:
        plotter.add_mesh(port_groups["junction_child_cut"], color="orange", point_size=16, render_points_as_spheres=True)

    add_port_arrows(plotter, pg, scale=4.0, max_arrows=40)
    plotter.camera_position = common_camera

    # (c) block decomposition
    plotter.subplot(1, 0)
    plotter.add_text(
        "(c) Block decomposition\n"
        f"curved_pipe = {block_hist.get('curved_pipe', 0)}, Y2 = {block_hist.get('Y2', 0)}\n"
        f"total blocks = {len(dec.blocks)}",
        font_size=14,
        color="black",
    )
    plotter.add_mesh(crop_surface, color="lightgray", opacity=0.08, smooth_shading=True)

    if cp_lines.n_points:
        plotter.add_mesh(cp_lines.tube(radius=0.80), color="tomato", opacity=0.96)
    if y2_lines.n_points:
        plotter.add_mesh(y2_lines.tube(radius=1.25), color="royalblue", opacity=0.96)
    if y2_center_pts.n_points:
        plotter.add_mesh(y2_center_pts, color="navy", point_size=20, render_points_as_spheres=True)

    # shared ports overlay
    if port_groups["junction_parent_cut"].n_points:
        plotter.add_mesh(port_groups["junction_parent_cut"], color="black", point_size=12, render_points_as_spheres=True)
    if port_groups["junction_child_cut"].n_points:
        plotter.add_mesh(port_groups["junction_child_cut"], color="orange", point_size=12, render_points_as_spheres=True)
    if port_groups["outlet"].n_points:
        plotter.add_mesh(port_groups["outlet"], color="green", point_size=14, render_points_as_spheres=True)

    plotter.camera_position = common_camera

    # (d) reconstructed mesh
    plotter.subplot(1, 1)
    plotter.add_text(
        "(d) CT-world reconstructed mesh\n"
        "assembled from shared-port blocks",
        font_size=14,
        color="black",
    )
    plotter.add_mesh(crop_surface, color="lightgray", opacity=0.15, smooth_shading=True)

    if recon_mesh is not None:
        plotter.add_mesh(recon_mesh, color="tomato", opacity=0.92, smooth_shading=True)

    if port_groups["inlet"].n_points:
        plotter.add_mesh(port_groups["inlet"], color="red", point_size=22, render_points_as_spheres=True)
    if port_groups["outlet"].n_points:
        plotter.add_mesh(port_groups["outlet"], color="green", point_size=18, render_points_as_spheres=True)

    plotter.camera_position = common_camera

    plotter.screenshot(str(OUT_PNG))
    print("Saved:", OUT_PNG)


if __name__ == "__main__":
    main()
