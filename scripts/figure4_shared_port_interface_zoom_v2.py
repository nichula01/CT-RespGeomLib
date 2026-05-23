from pathlib import Path
import numpy as np
import pyvista as pv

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

OUT_PNG = OUT_DIR / f"fig4_case_{CASE_ID}_shared_port_interface_zoom_v2.png"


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


def add_arrow(plotter, origin, direction, color="black", scale=7.0):
    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)
    n = np.linalg.norm(direction)
    if n < 1e-12:
        return

    direction = direction / n
    arrow = pv.Arrow(
        start=origin,
        direction=direction,
        scale=scale,
        tip_length=0.28,
        tip_radius=0.13,
        shaft_radius=0.045,
    )
    plotter.add_mesh(arrow, color=color, opacity=0.95)


def add_port_disc(plotter, port, color, radius_scale=1.35):
    center = np.asarray(port.xyz, dtype=float)
    normal = np.asarray(port.normal, dtype=float)
    n = np.linalg.norm(normal)
    if n < 1e-12:
        return

    normal = normal / n
    disc = pv.Disc(
        center=center,
        inner=0.0,
        outer=float(port.radius) * radius_scale,
        normal=normal,
        r_res=1,
        c_res=96,
    )
    plotter.add_mesh(disc, color=color, opacity=0.55, show_edges=False)


def find_y2_block(dec, prefer_node="N0165"):
    y2s = [b for b in dec.blocks.values() if b.block_type == "Y2"]
    for b in y2s:
        if prefer_node in b.id:
            return b
    return y2s[0]


def find_connected_curved_blocks(dec, y2_block):
    selected_ports = set(y2_block.input_ports + y2_block.output_ports)
    connected = []
    for b in dec.blocks.values():
        if b.block_type != "curved_pipe":
            continue
        ports = set(b.input_ports + b.output_ports)
        if ports.intersection(selected_ports):
            connected.append(b)
    return connected


def clip_curve_near_region(pts, center, radius=45.0):
    pts = np.asarray(pts, dtype=float)
    d = np.linalg.norm(pts - center[None, :], axis=1)
    keep = d < radius
    if keep.sum() < 2:
        return pts
    idx = np.where(keep)[0]
    lo = max(idx.min() - 2, 0)
    hi = min(idx.max() + 3, len(pts))
    return pts[lo:hi]


def main():
    base, data, paths = load_pruned(CASE_ID)
    g = build_airway_graph_from_pruned(data, paths)
    pg = build_shared_port_graph(g, cut_radius_factor=2.0)
    dec = build_block_decomposition(g, pg)

    y2 = find_y2_block(dec)
    connected_curves = find_connected_curved_blocks(dec, y2)

    center = np.asarray(y2.params["junction_center_xyz"], dtype=float)

    parent_port = pg.ports[y2.input_ports[0]]
    child_ports = [pg.ports[y2.output_ports[0]], pg.ports[y2.output_ports[1]]]

    parent_xyz = np.asarray(parent_port.xyz, dtype=float)
    child1_xyz = np.asarray(child_ports[0].xyz, dtype=float)
    child2_xyz = np.asarray(child_ports[1].xyz, dtype=float)

    y2_paths = [
        np.vstack([parent_xyz, center]),
        np.vstack([center, child1_xyz]),
        np.vstack([center, child2_xyz]),
    ]
    y2_lines = make_lines(y2_paths)

    curve_paths = []
    for b in connected_curves:
        pts = np.asarray(b.params["centerline_xyz"], dtype=float)
        curve_paths.append(clip_curve_near_region(pts, center, radius=55.0))

    curve_lines = make_lines(curve_paths)

    port_pts = poly_points([parent_xyz, child1_xyz, child2_xyz])
    center_pt = poly_points([center])
    parent_pt = poly_points([parent_xyz])
    child_pts = poly_points([child1_xyz, child2_xyz])

    all_xyz = [center, parent_xyz, child1_xyz, child2_xyz]
    for pts in curve_paths:
        all_xyz.extend(list(pts))
    all_xyz = np.asarray(all_xyz)
    mid = all_xyz.mean(axis=0)

    pv.global_theme.smooth_shading = True
    plotter = pv.Plotter(shape=(1, 3), off_screen=True, window_size=(2600, 850))
    plotter.set_background("white")

    common_camera = None

    # ------------------------------------------------------------
    # (a) Local bifurcation zone
    # ------------------------------------------------------------
    plotter.subplot(0, 0)
    plotter.add_text(
        "(a) Local bifurcation zone\nY2 junction fitted around one parent and two child branches",
        font_size=13,
        color="black",
    )

    if curve_lines.n_points:
        plotter.add_mesh(curve_lines.tube(radius=0.85), color="tomato", opacity=0.80)
    plotter.add_mesh(y2_lines.tube(radius=1.30), color="royalblue", opacity=0.96)
    plotter.add_mesh(center_pt, color="navy", point_size=28, render_points_as_spheres=True)
    plotter.add_mesh(parent_pt, color="black", point_size=20, render_points_as_spheres=True)
    plotter.add_mesh(child_pts, color="orange", point_size=20, render_points_as_spheres=True)

    plotter.camera_position = "iso"
    plotter.camera.focal_point = mid
    plotter.camera.zoom(1.8)
    common_camera = plotter.camera_position

    # ------------------------------------------------------------
    # (b) Shared cut ports
    # ------------------------------------------------------------
    plotter.subplot(0, 1)
    plotter.add_text(
        "(b) Shared cut ports\ncommon position, radius, and interface normal",
        font_size=13,
        color="black",
    )

    if curve_lines.n_points:
        plotter.add_mesh(curve_lines.tube(radius=0.55), color="tomato", opacity=0.32)
    plotter.add_mesh(y2_lines.tube(radius=0.85), color="royalblue", opacity=0.70)

    for p, col in [(parent_port, "gray"), (child_ports[0], "gold"), (child_ports[1], "gold")]:
        add_port_disc(plotter, p, color=col, radius_scale=1.45)
        add_arrow(plotter, p.xyz, p.normal, color="black", scale=5.2)

    plotter.add_mesh(parent_pt, color="black", point_size=20, render_points_as_spheres=True)
    plotter.add_mesh(child_pts, color="orange", point_size=20, render_points_as_spheres=True)
    plotter.add_mesh(center_pt, color="navy", point_size=24, render_points_as_spheres=True)

    plotter.camera_position = common_camera

    # ------------------------------------------------------------
    # (c) Connectivity abstraction
    # ------------------------------------------------------------
    plotter.subplot(0, 2)
    plotter.add_text(
        "(c) Shared-port block connectivity\ncurved_pipe blocks meet the Y2 block at identical ports",
        font_size=13,
        color="black",
    )

    if curve_lines.n_points:
        plotter.add_mesh(curve_lines.tube(radius=1.00), color="tomato", opacity=0.92)
    plotter.add_mesh(y2_lines.tube(radius=1.45), color="royalblue", opacity=0.94)

    for p in [parent_port] + child_ports:
        add_port_disc(plotter, p, color="gold", radius_scale=1.50)

    plotter.add_mesh(parent_pt, color="black", point_size=22, render_points_as_spheres=True)
    plotter.add_mesh(child_pts, color="orange", point_size=22, render_points_as_spheres=True)
    plotter.add_mesh(center_pt, color="navy", point_size=25, render_points_as_spheres=True)

    plotter.add_text(
        "red: curved_pipe\nblue: Y2 junction\ngold discs: shared ports",
        position="lower_left",
        font_size=11,
        color="black",
    )

    plotter.camera_position = common_camera

    plotter.screenshot(str(OUT_PNG))
    print("Saved:", OUT_PNG)


if __name__ == "__main__":
    main()
