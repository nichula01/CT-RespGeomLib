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

OUT_PNG = OUT_DIR / f"fig4_case_{CASE_ID}_shared_port_interface_zoom.png"


def poly_points(xyz_list):
    if len(xyz_list) == 0:
        return pv.PolyData()
    return pv.PolyData(np.asarray(xyz_list, dtype=float))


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


def add_arrow(plotter, origin, direction, color="black", scale=6.0):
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
        tip_length=0.25,
        tip_radius=0.10,
        shaft_radius=0.035,
    )
    plotter.add_mesh(arrow, color=color, opacity=0.90)


def add_port_disc(plotter, port, color, radius_scale=1.0):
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
        c_res=64,
    )
    plotter.add_mesh(disc, color=color, opacity=0.45, show_edges=False)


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

    # Y2 internal skeleton
    y2_paths = [
        np.vstack([parent_xyz, center]),
        np.vstack([center, child1_xyz]),
        np.vstack([center, child2_xyz]),
    ]
    y2_lines = make_lines(y2_paths)

    # Connected curved pipe paths, clipped around this region if possible
    curve_paths = []
    for b in connected_curves:
        pts = np.asarray(b.params["centerline_xyz"], dtype=float)
        curve_paths.append(pts)

    curve_lines = make_lines(curve_paths)

    port_pts = poly_points([parent_xyz, child1_xyz, child2_xyz])
    center_pt = poly_points([center])

    # Build small spheres for labels
    parent_pt = poly_points([parent_xyz])
    child_pts = poly_points([child1_xyz, child2_xyz])

    # Determine camera bounds around selected region
    all_xyz = [center, parent_xyz, child1_xyz, child2_xyz]
    for pts in curve_paths:
        all_xyz.extend(list(pts))
    all_xyz = np.asarray(all_xyz)
    mid = all_xyz.mean(axis=0)

    pv.global_theme.smooth_shading = True
    plotter = pv.Plotter(shape=(2, 2), off_screen=True, window_size=(2200, 1700))
    plotter.set_background("white")

    common_camera = None

    # (a) Local junction zone
    plotter.subplot(0, 0)
    plotter.add_text(
        "(a) Local junction zone\nY2 block with one parent and two children",
        font_size=14,
        color="black",
    )
    if curve_lines.n_points:
        plotter.add_mesh(curve_lines.tube(radius=0.80), color="tomato", opacity=0.75)
    plotter.add_mesh(y2_lines.tube(radius=1.20), color="royalblue", opacity=0.95)
    plotter.add_mesh(center_pt, color="navy", point_size=24, render_points_as_spheres=True)
    plotter.add_mesh(parent_pt, color="black", point_size=18, render_points_as_spheres=True)
    plotter.add_mesh(child_pts, color="orange", point_size=18, render_points_as_spheres=True)
    plotter.camera_position = "iso"
    plotter.camera.focal_point = mid
    common_camera = plotter.camera_position

    # (b) Shared cut ports
    plotter.subplot(0, 1)
    plotter.add_text(
        "(b) Shared cut ports\nsame position/radius used by adjacent blocks",
        font_size=14,
        color="black",
    )
    if curve_lines.n_points:
        plotter.add_mesh(curve_lines.tube(radius=0.55), color="tomato", opacity=0.35)
    plotter.add_mesh(y2_lines.tube(radius=0.75), color="royalblue", opacity=0.65)

    add_port_disc(plotter, parent_port, color="black", radius_scale=1.15)
    add_port_disc(plotter, child_ports[0], color="orange", radius_scale=1.15)
    add_port_disc(plotter, child_ports[1], color="orange", radius_scale=1.15)

    plotter.add_mesh(parent_pt, color="black", point_size=18, render_points_as_spheres=True)
    plotter.add_mesh(child_pts, color="orange", point_size=18, render_points_as_spheres=True)
    plotter.add_mesh(center_pt, color="navy", point_size=20, render_points_as_spheres=True)
    plotter.camera_position = common_camera

    # (c) Interface normals
    plotter.subplot(1, 0)
    plotter.add_text(
        "(c) Interface normals\nadjacent blocks use opposite normal directions",
        font_size=14,
        color="black",
    )
    plotter.add_mesh(y2_lines.tube(radius=0.75), color="royalblue", opacity=0.65)

    for p in [parent_port] + child_ports:
        add_port_disc(plotter, p, color="lightgray", radius_scale=1.15)
        add_arrow(plotter, p.xyz, p.normal, color="black", scale=5.0)
        add_arrow(plotter, p.xyz, -np.asarray(p.normal), color="darkred", scale=4.0)

    plotter.add_mesh(port_pts, color="orange", point_size=18, render_points_as_spheres=True)
    plotter.add_mesh(center_pt, color="navy", point_size=20, render_points_as_spheres=True)
    plotter.camera_position = common_camera

    # (d) Block connectivity abstraction
    plotter.subplot(1, 1)
    plotter.add_text(
        "(d) Block connectivity abstraction\ncurved_pipe ↔ shared port ↔ Y2",
        font_size=14,
        color="black",
    )

    # draw simplified schematic in actual local coordinates
    if curve_lines.n_points:
        plotter.add_mesh(curve_lines.tube(radius=0.90), color="tomato", opacity=0.90)
    plotter.add_mesh(y2_lines.tube(radius=1.30), color="royalblue", opacity=0.90)

    for p in [parent_port] + child_ports:
        add_port_disc(plotter, p, color="gold", radius_scale=1.25)

    plotter.add_mesh(parent_pt, color="black", point_size=20, render_points_as_spheres=True)
    plotter.add_mesh(child_pts, color="orange", point_size=20, render_points_as_spheres=True)
    plotter.add_mesh(center_pt, color="navy", point_size=22, render_points_as_spheres=True)

    plotter.add_text(
        "blue = Y2 junction block\nred = curved-pipe block\ngold discs = shared ports",
        position="lower_left",
        font_size=11,
        color="black",
    )

    plotter.camera_position = common_camera

    plotter.screenshot(str(OUT_PNG))
    print("Saved:", OUT_PNG)


if __name__ == "__main__":
    main()
