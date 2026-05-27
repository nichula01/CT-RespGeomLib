from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyvista as pv
import SimpleITK as sitk
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

from ct_respgeomlib.decompose.block_decomposition import (
    build_block_decomposition,
    point_arc_length_on_edge,
    slice_edge_between_arclengths,
)
from ct_respgeomlib.export.respgeomlib_yaml import export_to_respgeomlib_yaml, sanitize_id
from ct_respgeomlib.fitting.curve_smoothing import smooth_centerline_and_radius
from ct_respgeomlib.graph.shared_ports import build_shared_port_graph
from frames import Frame, unit
from scripts.build_aeropath_proximal_world import (
    direction_to_theta_phi,
    save_ports_csv,
    strict_validate,
    transform_segment,
)
from scripts.convert_aeropath_pruned_to_airway_graph import (
    build_airway_graph_from_pruned,
    load_pruned,
    summarize_graph,
)
from segments import build_curved_pipe_segment, build_pipe_segment, build_y2_segment


def frame_from_z(origin, z_axis):
    origin = np.asarray(origin, dtype=float).reshape(3)
    z = unit(z_axis)
    ref = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(ref, z))) > 0.95:
        ref = np.array([0.0, 1.0, 0.0])
    x = ref - np.dot(ref, z) * z
    x = unit(x)
    y = unit(np.cross(z, x))
    return Frame(origin=origin, R=np.column_stack([x, y, z]))


def choose_centerline_samples(length_mm: float) -> int:
    if length_mm >= 70.0:
        return 160
    if length_mm >= 40.0:
        return 128
    if length_mm >= 18.0:
        return 96
    return 64


def radius_window_for_samples(n_samples: int) -> int:
    w = max(9, int(round(n_samples / 10.0)) | 1)
    return min(w, 21)


def parametric_smooth_centerline_radius(
    raw_pts,
    raw_radii,
    *,
    port_start_xyz,
    port_end_xyz,
    port_r_start,
    port_r_end,
    n_samples=None,
    centerline_sigma_frac=0.08,
    radius_sigma_frac=0.18,
    endpoint_blend_frac=0.20,
):
    """Aggressive Gaussian smoothing of centerline + radius along arc length, with
    soft endpoint blending so the smoothed interior glides into the exact port
    centers/radii without creating a discontinuity. Produces the clean
    RespGeomLib-style profile from a noisy CT-derived primitive."""
    raw_pts = np.asarray(raw_pts, dtype=float)
    raw_radii = np.asarray(raw_radii, dtype=float)
    if len(raw_pts) < 2:
        return raw_pts.copy(), np.maximum(raw_radii.copy(), 1e-3)

    if n_samples is None:
        n_samples = max(96, 2 * len(raw_pts))
    n_samples = int(n_samples)

    # Arclength parameterisation (handles non-uniform CT skeleton sampling).
    seg = np.linalg.norm(np.diff(raw_pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total <= 1e-12:
        s_in = np.linspace(0.0, 1.0, len(raw_pts))
    else:
        s_in = cum / total
    s_out = np.linspace(0.0, 1.0, n_samples)

    pts_resamp = np.column_stack([np.interp(s_out, s_in, raw_pts[:, k]) for k in range(3)])
    r_resamp = np.interp(s_out, s_in, raw_radii)

    c_sigma = max(centerline_sigma_frac * n_samples, 4.0)
    r_sigma = max(radius_sigma_frac * n_samples, 5.0)
    pts_smooth = np.column_stack(
        [ndimage.gaussian_filter1d(pts_resamp[:, k], sigma=c_sigma, mode="reflect") for k in range(3)]
    )
    r_smooth = ndimage.gaussian_filter1d(r_resamp, sigma=r_sigma, mode="reflect")

    nb = max(int(endpoint_blend_frac * n_samples), 4)
    idx = np.arange(n_samples)
    s_weight = np.clip(1.0 - idx / max(nb - 1, 1), 0.0, 1.0)
    e_weight = np.clip(1.0 - (n_samples - 1 - idx) / max(nb - 1, 1), 0.0, 1.0)

    target_start_xyz = np.asarray(port_start_xyz, dtype=float)
    target_end_xyz = np.asarray(port_end_xyz, dtype=float)
    corr_start_c = target_start_xyz - pts_smooth[0]
    corr_end_c = target_end_xyz - pts_smooth[-1]
    pts_smooth = pts_smooth + corr_start_c[None, :] * s_weight[:, None] + corr_end_c[None, :] * e_weight[:, None]
    pts_smooth[0] = target_start_xyz
    pts_smooth[-1] = target_end_xyz

    corr_start_r = float(port_r_start) - float(r_smooth[0])
    corr_end_r = float(port_r_end) - float(r_smooth[-1])
    r_smooth = r_smooth + corr_start_r * s_weight + corr_end_r * e_weight
    r_smooth = np.maximum(r_smooth, 1e-3)
    r_smooth[0] = float(port_r_start)
    r_smooth[-1] = float(port_r_end)

    return pts_smooth, r_smooth


def smooth_block_centerline(block, graph, pg):
    p0 = pg.ports[block.input_ports[0]]
    p1 = pg.ports[block.output_ports[0]]

    edge = graph.edges[block.source_edges[0]]
    s0 = point_arc_length_on_edge(edge, p0.xyz)
    s1 = point_arc_length_on_edge(edge, p1.xyz)
    raw_pts, raw_radii = slice_edge_between_arclengths(edge, s0, s1)

    n_samples = max(96, 2 * choose_centerline_samples(abs(s1 - s0)))
    smooth_pts, smooth_radii = parametric_smooth_centerline_radius(
        raw_pts,
        raw_radii,
        port_start_xyz=p0.xyz,
        port_end_xyz=p1.xyz,
        port_r_start=p0.radius,
        port_r_end=p1.radius,
        n_samples=n_samples,
    )
    return raw_pts, raw_radii, smooth_pts, smooth_radii


def roughness_summary(points, radii):
    pts = np.asarray(points, dtype=float)
    r = np.asarray(radii, dtype=float)
    if len(pts) < 4:
        return {"radius_second_diff_rms": 0.0, "centerline_second_diff_rms": 0.0}
    d2_pts = pts[2:] - 2.0 * pts[1:-1] + pts[:-2]
    d2_r = r[2:] - 2.0 * r[1:-1] + r[:-2]
    return {
        "radius_second_diff_rms": float(np.sqrt(np.mean(d2_r * d2_r))),
        "centerline_second_diff_rms": float(np.sqrt(np.mean(np.sum(d2_pts * d2_pts, axis=1)))),
    }


def build_smooth_block_world(block, graph, pg, smoothness_rows):
    if block.block_type == "curved_pipe":
        p0 = pg.ports[block.input_ports[0]]
        p1 = pg.ports[block.output_ports[0]]
        raw_pts, raw_radii, pts, radii = smooth_block_centerline(block, graph, pg)

        before = roughness_summary(raw_pts, raw_radii)
        after = roughness_summary(pts, radii)
        smoothness_rows.append(
            {
                "block_id": block.id,
                "samples_raw": int(len(raw_pts)),
                "samples_smooth": int(len(pts)),
                "radius_roughness_before": before["radius_second_diff_rms"],
                "radius_roughness_after": after["radius_second_diff_rms"],
                "centerline_roughness_before": before["centerline_second_diff_rms"],
                "centerline_roughness_after": after["centerline_second_diff_rms"],
            }
        )

        seg = build_curved_pipe_segment(
            centerline=pts,
            radii=radii,
            n_theta=96,
            cap_ends=False,
            start_dir=np.asarray(p0.normal, dtype=float),
            end_dir=-np.asarray(p1.normal, dtype=float),
        )
        ports = [
            {"position": np.asarray(p.position).reshape(3), "direction": np.asarray(p.direction).reshape(3)}
            for p in seg.ports
        ]
        return np.asarray(seg.points), np.asarray(seg.faces), ports

    if block.block_type == "straight_pipe":
        p0 = pg.ports[block.input_ports[0]]
        p1 = pg.ports[block.output_ports[0]]
        v = np.asarray(p1.xyz, dtype=float) - np.asarray(p0.xyz, dtype=float)
        seg = build_pipe_segment(
            length=float(np.linalg.norm(v)),
            d_in=float(2.0 * p0.radius),
            d_out=float(2.0 * p1.radius),
            n_theta=96,
            n_z=max(8, choose_centerline_samples(float(np.linalg.norm(v))) // 2),
        )
        return transform_segment(seg, frame_from_z(p0.xyz, v))

    if block.block_type == "Y2":
        parent = pg.ports[block.input_ports[0]]
        child1 = pg.ports[block.output_ports[0]]
        child2 = pg.ports[block.output_ports[1]]
        center = np.asarray(block.params["junction_center_xyz"], dtype=float)
        p_parent = np.asarray(parent.xyz, dtype=float)
        trunk_vec = center - p_parent
        frame = frame_from_z(p_parent, trunk_vec)
        c1_vec = np.asarray(child1.xyz, dtype=float) - center
        c2_vec = np.asarray(child2.xyz, dtype=float) - center
        theta1, phi1 = direction_to_theta_phi(c1_vec, frame.R)
        theta2, phi2 = direction_to_theta_phi(c2_vec, frame.R)

        # This semantic Y block keeps exact RespGeomLib-style ports. The fused
        # CFD surface below is generated from a unified primitive-level field.
        seg = build_y2_segment(
            length_trunk=float(np.linalg.norm(trunk_vec)),
            length_child1=float(np.linalg.norm(c1_vec)),
            length_child2=float(np.linalg.norm(c2_vec)),
            d_trunk=float(2.0 * parent.radius),
            d_child1=float(2.0 * child1.radius),
            d_child2=float(2.0 * child2.radius),
            theta1_deg=theta1,
            phi1_deg=phi1,
            theta2_deg=theta2,
            phi2_deg=phi2,
            n_s_trunk=72,
            n_s_child=72,
            blend_length=0.0,
            grid_resolution_per_radius=6.0,
        )
        return transform_segment(seg, frame)

    raise ValueError(f"Unsupported block type: {block.block_type}")


def polydata_from_triangles(points, faces):
    faces_flat = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int64), faces.astype(np.int64)]).ravel()
    return pv.PolyData(np.asarray(points, dtype=float), faces_flat)


def strip_data_arrays(mesh):
    for data in (mesh.point_data, mesh.cell_data, mesh.field_data):
        for name in list(data.keys()):
            del data[name]
    return mesh


def remove_degenerate_triangles(mesh, min_area=1e-8):
    tri = strip_data_arrays(mesh.triangulate())
    areas = np.asarray(tri.compute_cell_sizes(length=False, area=True, volume=False).cell_data["Area"], dtype=float)
    keep = areas > float(min_area)
    if np.all(keep):
        return strip_data_arrays(tri)
    out = tri.extract_cells(
        keep,
        pass_cell_ids=False,
        pass_point_ids=False,
    ).extract_surface(
        pass_pointid=False,
        pass_cellid=False,
        algorithm="geometry",
    ).triangulate()
    out = out.clean(tolerance=1e-10, absolute=True).triangulate()
    try:
        out = out.fill_holes(2.0).triangulate().clean(tolerance=1e-10, absolute=True).triangulate()
    except Exception:
        pass
    return strip_data_arrays(out)


def build_semantic_block_mesh(dec, graph, pg):
    all_points = []
    all_faces = []
    block_ports = {}
    block_index = []
    block_type_code = []
    smoothness_rows = []
    type_codes = {"curved_pipe": 1, "straight_pipe": 2, "Y2": 3, "Y3": 4, "general_junction": 5}
    offset = 0

    for i, (bid, block) in enumerate(dec.blocks.items()):
        seg_id = sanitize_id(bid)
        pts, faces, ports = build_smooth_block_world(block, graph, pg, smoothness_rows)
        all_points.append(pts)
        all_faces.append(faces + offset)
        block_index.extend([i] * len(faces))
        block_type_code.extend([type_codes.get(block.block_type, 0)] * len(faces))
        block_ports[seg_id] = ports
        offset += pts.shape[0]

    points = np.vstack(all_points)
    faces = np.vstack(all_faces)
    mesh = polydata_from_triangles(points, faces).triangulate()
    mesh.cell_data["block_index"] = np.asarray(block_index, dtype=np.int32)
    mesh.cell_data["block_type_code"] = np.asarray(block_type_code, dtype=np.int32)
    return mesh, block_ports, smoothness_rows


def smooth_min_pair(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def make_smoothed_edge_primitives(graph):
    primitives = []
    for edge in graph.edges.values():
        n_samples = max(96, 2 * choose_centerline_samples(edge.length))
        parent_xyz = np.asarray(graph.nodes[edge.parent].xyz, dtype=float)
        child_xyz = np.asarray(graph.nodes[edge.child].xyz, dtype=float)
        r_parent = float(edge.radii[0])
        r_child = float(edge.radii[-1])
        pts, radii = parametric_smooth_centerline_radius(
            edge.centerline,
            edge.radii,
            port_start_xyz=parent_xyz,
            port_end_xyz=child_xyz,
            port_r_start=r_parent,
            port_r_end=r_child,
            n_samples=n_samples,
        )
        primitives.append({"edge_id": edge.id, "points": pts, "radii": radii})
    return primitives


def segment_distance_field_for_edge(chunk_points, edge_primitive, k_candidates=12):
    pts = edge_primitive["points"]
    radii = edge_primitive["radii"]
    a = pts[:-1]
    b = pts[1:]
    ra = radii[:-1]
    rb = radii[1:]
    v = b - a
    vv = np.einsum("ij,ij->i", v, v)
    keep = vv > 1e-12
    a = a[keep]
    b = b[keep]
    ra = ra[keep]
    rb = rb[keep]
    v = v[keep]
    vv = vv[keep]
    if len(a) == 0:
        return np.full(len(chunk_points), np.inf, dtype=float)

    mid = 0.5 * (a + b)
    tree = cKDTree(mid)
    k = min(int(k_candidates), len(a))
    _, idx = tree.query(chunk_points, k=k)
    if k == 1:
        idx = idx[:, None]

    cand_a = a[idx]
    cand_v = v[idx]
    cand_vv = vv[idx]
    rel = chunk_points[:, None, :] - cand_a
    t = np.einsum("nkj,nkj->nk", rel, cand_v) / cand_vv
    t = np.clip(t, 0.0, 1.0)
    q = cand_a + t[:, :, None] * cand_v
    rr = ra[idx] + t * (rb[idx] - ra[idx])
    d = np.linalg.norm(chunk_points[:, None, :] - q, axis=2) - rr
    return np.min(d, axis=1)


def prepare_segment_candidates(edge_primitives):
    seg_a = []
    seg_b = []
    seg_ra = []
    seg_rb = []
    seg_edge = []
    for edge_idx, prim in enumerate(edge_primitives):
        pts = np.asarray(prim["points"], dtype=float)
        radii = np.asarray(prim["radii"], dtype=float)
        a = pts[:-1]
        b = pts[1:]
        v = b - a
        keep = np.einsum("ij,ij->i", v, v) > 1e-12
        seg_a.append(a[keep])
        seg_b.append(b[keep])
        seg_ra.append(radii[:-1][keep])
        seg_rb.append(radii[1:][keep])
        seg_edge.append(np.full(int(np.sum(keep)), edge_idx, dtype=np.int16))
    a = np.vstack(seg_a)
    b = np.vstack(seg_b)
    ra = np.concatenate(seg_ra)
    rb = np.concatenate(seg_rb)
    edge_idx = np.concatenate(seg_edge)
    mid = 0.5 * (a + b)
    v = b - a
    vv = np.einsum("ij,ij->i", v, v)
    return {
        "a": a,
        "b": b,
        "ra": ra,
        "rb": rb,
        "v": v,
        "vv": vv,
        "edge_idx": edge_idx,
        "tree": cKDTree(mid),
        "num_edges": len(edge_primitives),
    }


def evaluate_field_at_points(points, candidates, blend_mm, chunk_size=160_000, k_candidates=40):
    seg_a = candidates["a"]
    seg_b = candidates["b"]
    seg_ra = candidates["ra"]
    seg_rb = candidates["rb"]
    seg_edge_idx = candidates["edge_idx"]
    tree = candidates["tree"]
    num_edges = candidates["num_edges"]
    seg_v = candidates["v"]
    seg_vv = candidates["vv"]

    phi = np.empty(len(points), dtype=np.float32)
    k = min(int(k_candidates), len(seg_a))
    for start in range(0, len(points), chunk_size):
        end = min(start + chunk_size, len(points))
        chunk = np.asarray(points[start:end], dtype=float)
        _, idx = tree.query(chunk, k=k)
        if k == 1:
            idx = idx[:, None]

        cand_a = seg_a[idx]
        cand_v = seg_v[idx]
        cand_vv = seg_vv[idx]
        rel = chunk[:, None, :] - cand_a
        t = np.einsum("nkj,nkj->nk", rel, cand_v) / cand_vv
        t = np.clip(t, 0.0, 1.0)
        q = cand_a + t[:, :, None] * cand_v
        rr = seg_ra[idx] + t * (seg_rb[idx] - seg_ra[idx])
        d = np.linalg.norm(chunk[:, None, :] - q, axis=2) - rr

        edge_fields = np.full((len(chunk), num_edges), np.inf, dtype=float)
        cand_edges = seg_edge_idx[idx]
        for edge_idx in range(num_edges):
            masked = np.where(cand_edges == edge_idx, d, np.inf)
            edge_fields[:, edge_idx] = np.min(masked, axis=1)

        out = np.full(len(chunk), np.inf, dtype=float)
        for j in range(num_edges):
            f = edge_fields[:, j]
            both = np.isfinite(out) & np.isfinite(f)
            only_f = ~np.isfinite(out) & np.isfinite(f)
            out[only_f] = f[only_f]
            out[both] = smooth_min_pair(out[both], f[both], blend_mm)
        out[~np.isfinite(out)] = np.min(d[~np.isfinite(out)], axis=1) if np.any(~np.isfinite(out)) else out[~np.isfinite(out)]
        phi[start:end] = out.astype(np.float32)
    return phi


def implicit_union_field(grid_points, edge_primitives, blend_mm=0.75, chunk_size=160_000, k_candidates=40):
    candidates = prepare_segment_candidates(edge_primitives)
    return evaluate_field_at_points(grid_points, candidates, blend_mm, chunk_size, k_candidates)


def refine_mesh_to_zero_iso(mesh, candidates, blend_mm, *, num_subdivisions=1, num_projection_iters=3, fd_step=0.20, max_step_mm=1.0):
    refined = mesh.triangulate()
    if num_subdivisions > 0:
        try:
            refined = refined.subdivide(num_subdivisions, subfilter="loop")
        except Exception:
            refined = refined.subdivide(num_subdivisions)
    strip_data_arrays(refined)
    pts = np.asarray(refined.points, dtype=float).copy()
    n = len(pts)
    h = float(fd_step)
    offsets = np.array(
        [
            [h, 0.0, 0.0],
            [-h, 0.0, 0.0],
            [0.0, h, 0.0],
            [0.0, -h, 0.0],
            [0.0, 0.0, h],
            [0.0, 0.0, -h],
        ],
        dtype=float,
    )
    for _ in range(int(num_projection_iters)):
        phi0 = evaluate_field_at_points(pts, candidates, blend_mm)
        stacked = np.repeat(pts[None, :, :], 6, axis=0) + offsets[:, None, :]
        stacked = stacked.reshape(-1, 3)
        phi6 = evaluate_field_at_points(stacked, candidates, blend_mm).reshape(6, n)
        gx = (phi6[0] - phi6[1]) / (2.0 * h)
        gy = (phi6[2] - phi6[3]) / (2.0 * h)
        gz = (phi6[4] - phi6[5]) / (2.0 * h)
        grad = np.column_stack([gx, gy, gz])
        gnorm2 = np.einsum("ij,ij->i", grad, grad)
        gnorm2 = np.maximum(gnorm2, 1e-10)
        step = -(phi0.astype(float) / gnorm2)[:, None] * grad
        mag = np.linalg.norm(step, axis=1)
        scale = np.where(mag > max_step_mm, max_step_mm / np.maximum(mag, 1e-12), 1.0)
        pts = pts + step * scale[:, None]
    refined.points = pts.astype(np.float32)
    return refined.triangulate()


def clip_to_external_ports(mesh, external_ports, tolerance):
    out = mesh
    for port in external_ports:
        normal = unit(np.asarray(port.normal, dtype=float))
        origin = np.asarray(port.xyz, dtype=float)
        tri = out.triangulate()
        centers = np.asarray(tri.cell_centers().points, dtype=float)
        rel = centers - origin[None, :]
        dots = rel @ normal
        dist = np.linalg.norm(rel, axis=1)
        cap_radius = max(1.8 * float(port.radius), float(port.radius) + 3.0 * tolerance)

        # The implicit finite tube creates rounded endpoint caps. Remove only the
        # local cap cells outside each external port plane; do not use an infinite
        # clip plane, because outlet planes can otherwise cut neighboring branches.
        remove = (dots > 0.0) & (dist <= cap_radius)
        if np.any(remove):
            keep = ~remove
            out = tri.extract_cells(
                keep,
                pass_cell_ids=False,
                pass_point_ids=False,
            ).extract_surface(
                pass_pointid=False,
                pass_cellid=False,
                algorithm="geometry",
            ).triangulate()
            strip_data_arrays(out)
            out = out.clean(tolerance=tolerance, absolute=True).triangulate()
    try:
        out = out.connectivity(extraction_mode="largest")
    except Exception:
        out = out.extract_largest()
    strip_data_arrays(out)
    out = out.triangulate().clean(tolerance=tolerance, absolute=True)
    return remove_degenerate_triangles(strip_data_arrays(out), min_area=max(1e-8, tolerance * tolerance * 1e-3))


def build_fused_implicit_mesh(
    graph,
    pg,
    spacing_mm=0.6,
    blend_mm=0.75,
    refine_subdivisions=1,
    refine_projection_iters=3,
):
    edge_primitives = make_smoothed_edge_primitives(graph)
    all_pts = np.vstack([p["points"] for p in edge_primitives])
    all_r = np.concatenate([p["radii"] for p in edge_primitives])
    margin = float(max(2.0 * np.max(all_r) + 3.0 * spacing_mm, 8.0))
    xyz_min = all_pts.min(axis=0) - margin
    xyz_max = all_pts.max(axis=0) + margin
    dims = np.ceil((xyz_max - xyz_min) / spacing_mm).astype(int) + 1
    dims = np.maximum(dims, 3)

    grid_cls = pv.UniformGrid if hasattr(pv, "UniformGrid") else pv.ImageData
    grid = grid_cls()
    grid.dimensions = tuple(int(x) for x in dims)
    grid.origin = tuple(float(x) for x in xyz_min)
    grid.spacing = (float(spacing_mm), float(spacing_mm), float(spacing_mm))

    candidates = prepare_segment_candidates(edge_primitives)
    print("Building smooth implicit CFD field:")
    print("  grid dimensions:", tuple(int(x) for x in dims), "points:", int(grid.n_points))
    print("  spacing_mm:", spacing_mm, "blend_mm:", blend_mm)
    phi = evaluate_field_at_points(grid.points, candidates, blend_mm)
    grid["phi"] = phi
    mesh = grid.contour(isosurfaces=[0.0], scalars="phi").triangulate()
    mesh = mesh.clean(tolerance=spacing_mm * 0.02, absolute=True).triangulate()

    external_ports = [p for p in pg.ports.values() if p.kind in {"inlet", "outlet"}]
    mesh = clip_to_external_ports(mesh, external_ports, tolerance=spacing_mm * 0.02)

    if refine_subdivisions > 0 or refine_projection_iters > 0:
        print(
            "Refining surface via Loop subdivision + phi=0 projection: "
            f"subdivisions={refine_subdivisions}, projection_iters={refine_projection_iters}"
        )
        mesh = refine_mesh_to_zero_iso(
            mesh,
            candidates,
            blend_mm=blend_mm,
            num_subdivisions=int(refine_subdivisions),
            num_projection_iters=int(refine_projection_iters),
            fd_step=max(spacing_mm * 0.25, 0.10),
            max_step_mm=max(spacing_mm, 0.5),
        )
        mesh = mesh.clean(tolerance=spacing_mm * 0.02, absolute=True).triangulate()
        try:
            mesh = mesh.connectivity(extraction_mode="largest")
        except Exception:
            mesh = mesh.extract_largest()
        mesh = mesh.triangulate().clean(tolerance=spacing_mm * 0.02, absolute=True)
        strip_data_arrays(mesh)
    return mesh, edge_primitives


def triangle_arrays(mesh):
    tri = mesh.triangulate()
    faces = tri.faces.reshape(-1, 4)[:, 1:4]
    pts = np.asarray(tri.points, dtype=float)
    return pts, faces


def edge_lengths_from_faces(points, faces):
    if len(faces) == 0:
        return np.array([], dtype=float)
    edges = np.vstack(
        [
            faces[:, [0, 1]],
            faces[:, [1, 2]],
            faces[:, [2, 0]],
        ]
    )
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)
    return np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)


def aspect_ratio_summary(points, faces):
    if len(faces) == 0:
        return {}
    a = np.linalg.norm(points[faces[:, 1]] - points[faces[:, 0]], axis=1)
    b = np.linalg.norm(points[faces[:, 2]] - points[faces[:, 1]], axis=1)
    c = np.linalg.norm(points[faces[:, 0]] - points[faces[:, 2]], axis=1)
    mn = np.minimum(np.minimum(a, b), c)
    mx = np.maximum(np.maximum(a, b), c)
    ratio = mx / np.maximum(mn, 1e-12)
    return summarize_array(ratio)


def summarize_array(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {"min": None, "mean": None, "max": None}
    return {
        "min": float(np.min(values)),
        "mean": float(np.mean(values)),
        "max": float(np.max(values)),
    }


def count_feature_edges(mesh, *, boundary=False, non_manifold=False):
    try:
        e = mesh.extract_feature_edges(
            boundary_edges=boundary,
            non_manifold_edges=non_manifold,
            feature_edges=False,
            manifold_edges=False,
        )
        return int(e.n_cells)
    except Exception:
        return None


def boundary_loop_summary(mesh):
    try:
        edges = mesh.extract_feature_edges(
            boundary_edges=True,
            non_manifold_edges=False,
            feature_edges=False,
            manifold_edges=False,
        )
        if edges.n_cells == 0:
            return {"num_loops": 0, "loops": []}
        conn = edges.connectivity()
        region_ids = np.asarray(conn.cell_data["RegionId"], dtype=int)
        loops = []
        for rid in sorted(np.unique(region_ids)):
            sub = conn.extract_cells(region_ids == rid)
            pts = np.asarray(sub.points, dtype=float)
            centroid = pts.mean(axis=0)
            radius = float(np.mean(np.linalg.norm(pts - centroid[None, :], axis=1)))
            loops.append(
                {
                    "region_id": int(rid),
                    "edge_cells": int(sub.n_cells),
                    "points": int(sub.n_points),
                    "centroid": [float(x) for x in centroid],
                    "mean_radius": radius,
                }
            )
        return {"num_loops": int(len(loops)), "loops": loops}
    except Exception as exc:
        return {"num_loops": None, "loops": [], "error": repr(exc)}


def connected_component_count(mesh):
    try:
        conn = mesh.connectivity()
        return int(len(np.unique(np.asarray(conn.cell_data["RegionId"], dtype=int))))
    except Exception:
        return None


def mesh_metrics(mesh, expected_open_port_loops=None):
    tri = mesh.triangulate()
    points, faces = triangle_arrays(tri)
    areas = np.asarray(tri.compute_cell_sizes(length=False, area=True, volume=False).cell_data["Area"], dtype=float)
    lengths = edge_lengths_from_faces(points, faces)
    loops = boundary_loop_summary(tri)
    return {
        "points": int(tri.n_points),
        "cells": int(tri.n_cells),
        "open_edges": int(tri.n_open_edges),
        "connected_components": connected_component_count(tri),
        "expected_open_port_loops": expected_open_port_loops,
        "detected_open_boundary_loops": loops["num_loops"],
        "boundary_loops": loops["loops"],
        "non_manifold_edge_count": count_feature_edges(tri, non_manifold=True),
        "triangle_area": summarize_array(areas),
        "edge_length": summarize_array(lengths),
        "aspect_ratio_edge_ratio": aspect_ratio_summary(points, faces),
        "bounds": [float(x) for x in tri.bounds],
    }


def physical_to_continuous_zyx(points_xyz, img):
    spacing = np.asarray(img.GetSpacing(), dtype=float)
    origin = np.asarray(img.GetOrigin(), dtype=float)
    direction = np.asarray(img.GetDirection(), dtype=float).reshape(3, 3)
    rel = points_xyz - origin[None, :]
    index_xyz = (np.linalg.inv(direction) @ rel.T).T / spacing[None, :]
    return np.vstack([index_xyz[:, 2], index_xyz[:, 1], index_xyz[:, 0]])


def sample_volume(vol_zyx, coords_zyx, default_value=1e6):
    return ndimage.map_coordinates(
        vol_zyx.astype(float),
        coords_zyx,
        order=1,
        mode="constant",
        cval=default_value,
    )


def ct_mask_agreement(mesh, mask_img, outside_dist=None, inside_dist=None, mask=None):
    if mask is None:
        mask = sitk.GetArrayFromImage(mask_img) > 0
    spacing_zyx = mask_img.GetSpacing()[::-1]
    if outside_dist is None:
        outside_dist = ndimage.distance_transform_edt(~mask, sampling=spacing_zyx)
    if inside_dist is None:
        inside_dist = ndimage.distance_transform_edt(mask, sampling=spacing_zyx)

    pts = np.asarray(mesh.points, dtype=float)
    coords_zyx = physical_to_continuous_zyx(pts, mask_img)
    mask_sample = sample_volume(mask.astype(float), coords_zyx, default_value=0.0)
    outside_sample = sample_volume(outside_dist, coords_zyx, default_value=1e6)
    inside_sample = sample_volume(inside_dist, coords_zyx, default_value=1e6)
    inside_vertex = mask_sample >= 0.5
    signed_dist = np.where(inside_vertex, -inside_sample, outside_sample)
    abs_dist = np.abs(signed_dist)
    return {
        "mesh_vertices": int(len(pts)),
        "inside_mask_fraction": float(np.mean(inside_vertex)),
        "mean_abs_distance": float(np.mean(abs_dist)),
        "median_abs_distance": float(np.median(abs_dist)),
        "p90_abs_distance": float(np.percentile(abs_dist, 90)),
        "p95_abs_distance": float(np.percentile(abs_dist, 95)),
        "max_abs_distance": float(np.max(abs_dist)),
    }


def physical_to_index_xyz(points_xyz, img):
    spacing = np.asarray(img.GetSpacing(), dtype=float)
    origin = np.asarray(img.GetOrigin(), dtype=float)
    direction = np.asarray(img.GetDirection(), dtype=float).reshape(3, 3)
    rel = points_xyz - origin[None, :]
    return (np.linalg.inv(direction) @ rel.T).T / spacing[None, :]


def index_xyz_to_physical(idx_xyz, img):
    spacing = np.asarray(img.GetSpacing(), dtype=float)
    origin = np.asarray(img.GetOrigin(), dtype=float)
    direction = np.asarray(img.GetDirection(), dtype=float).reshape(3, 3)
    return origin[None, :] + (direction @ (idx_xyz * spacing[None, :]).T).T


def mask_crop_surface(mask_zyx, img, bounds, margin_mm=10.0):
    corners = np.array(
        [
            [bounds[0], bounds[2], bounds[4]],
            [bounds[1], bounds[2], bounds[4]],
            [bounds[0], bounds[3], bounds[4]],
            [bounds[1], bounds[3], bounds[4]],
            [bounds[0], bounds[2], bounds[5]],
            [bounds[1], bounds[2], bounds[5]],
            [bounds[0], bounds[3], bounds[5]],
            [bounds[1], bounds[3], bounds[5]],
        ],
        dtype=float,
    )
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
    crop = mask_zyx[zmin : zmax_i + 1, ymin : ymax_i + 1, xmin : xmax_i + 1]
    if crop.sum() == 0:
        raise RuntimeError("Mask crop is empty around mesh bounds")
    verts_zyx, faces, _, _ = measure.marching_cubes(crop.astype(np.float32), level=0.5)
    idx_xyz_global = np.column_stack(
        [
            verts_zyx[:, 2] + xmin,
            verts_zyx[:, 1] + ymin,
            verts_zyx[:, 0] + zmin,
        ]
    )
    verts_xyz = index_xyz_to_physical(idx_xyz_global, img)
    return polydata_from_triangles(verts_xyz, faces.astype(np.int64))


def render_mesh(mesh, out_png, color="#d95b43", window_size=(1700, 1400), zoom=1.25):
    p = pv.Plotter(off_screen=True, window_size=window_size)
    p.set_background("white")
    try:
        p.enable_anti_aliasing("ssaa")
        p.enable_eye_dome_lighting()
    except Exception:
        pass
    p.add_mesh(mesh, color=color, opacity=1.0, smooth_shading=True, specular=0.25, specular_power=20)
    p.camera_position = "iso"
    p.camera.zoom(zoom)
    p.screenshot(str(out_png), transparent_background=False)


def render_overlay(mesh, mask_img, mask_zyx, out_png):
    ct_surface = mask_crop_surface(mask_zyx, mask_img, mesh.bounds, margin_mm=12.0)
    p = pv.Plotter(off_screen=True, window_size=(1800, 1300))
    p.set_background("white")
    try:
        p.enable_anti_aliasing("ssaa")
    except Exception:
        pass
    p.add_mesh(ct_surface, color="lightgray", opacity=0.22, smooth_shading=True)
    p.add_mesh(mesh, color="#d95b43", opacity=0.94, smooth_shading=True, specular=0.2)
    p.camera_position = "iso"
    p.camera.zoom(1.18)
    p.screenshot(str(out_png), transparent_background=False)


def render_ports(mesh, ports, out_png):
    p = pv.Plotter(off_screen=True, window_size=(1700, 1300))
    p.set_background("white")
    p.add_mesh(mesh, color="#d0d8e8", opacity=0.62, smooth_shading=True)
    for port in ports:
        xyz = np.asarray(port.xyz, dtype=float)
        normal = np.asarray(port.normal, dtype=float)
        color = "#cc2222" if port.kind == "inlet" else "#228844"
        p.add_mesh(pv.Sphere(radius=max(float(port.radius) * 0.22, 0.8), center=xyz), color=color)
        p.add_mesh(pv.Line(xyz, xyz + normal * max(float(port.radius) * 2.2, 5.0)), color=color, line_width=4)
    p.camera_position = "iso"
    p.camera.zoom(1.10)
    p.screenshot(str(out_png), transparent_background=False)


def render_block_vs_fused(semantic_mesh, fused_mesh, out_png):
    p = pv.Plotter(off_screen=True, shape=(1, 2), window_size=(2200, 1200))
    p.set_background("white")
    for idx, mesh in enumerate([semantic_mesh, fused_mesh]):
        p.subplot(0, idx)
        color = "#6b89b6" if idx == 0 else "#d95b43"
        p.add_mesh(mesh, color=color, opacity=0.95, smooth_shading=True, specular=0.2)
        p.camera_position = "iso"
        p.camera.zoom(1.18)
    p.screenshot(str(out_png), transparent_background=False)


def external_ports_sorted(pg):
    inlet = [p for p in pg.ports.values() if p.kind == "inlet"]
    outlets = sorted([p for p in pg.ports.values() if p.kind == "outlet"], key=lambda p: p.id)
    return inlet + outlets


def write_boundary_ports(pg, out_csv, out_json, out_md):
    ports = external_ports_sorted(pg)
    rows = []
    outlet_idx = 1
    for p in ports:
        name = "inlet" if p.kind == "inlet" else f"outlet_{outlet_idx:02d}"
        if p.kind == "outlet":
            outlet_idx += 1
        xyz = np.asarray(p.xyz, dtype=float)
        n = np.asarray(p.normal, dtype=float)
        rows.append(
            {
                "port_id": p.id,
                "kind": p.kind,
                "x": float(xyz[0]),
                "y": float(xyz[1]),
                "z": float(xyz[2]),
                "nx": float(n[0]),
                "ny": float(n[1]),
                "nz": float(n[2]),
                "radius": float(p.radius),
                "diameter": float(2.0 * p.radius),
                "ansys_named_selection": name,
            }
        )
    with open(out_csv, "w", newline="") as f:
        fieldnames = [
            "port_id",
            "kind",
            "x",
            "y",
            "z",
            "nx",
            "ny",
            "nz",
            "radius",
            "diameter",
            "ansys_named_selection",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "num_external_ports": len(rows),
        "num_inlets": sum(1 for r in rows if r["kind"] == "inlet"),
        "num_outlets": sum(1 for r in rows if r["kind"] == "outlet"),
        "ports": rows,
    }
    out_json.write_text(json.dumps(summary, indent=2))

    md = ["# ANSYS Named Boundaries\n\n"]
    md.append("Suggested named selections for the smooth-parametric fused surface.\n\n")
    md.append("| Name | Kind | Diameter mm | Center xyz mm | Normal |\n")
    md.append("|---|---:|---:|---|---|\n")
    for r in rows:
        md.append(
            f"| `{r['ansys_named_selection']}` | {r['kind']} | {r['diameter']:.4f} | "
            f"({r['x']:.4f}, {r['y']:.4f}, {r['z']:.4f}) | "
            f"({r['nx']:.4f}, {r['ny']:.4f}, {r['nz']:.4f}) |\n"
        )
    md.append("\nThe wall is the remaining continuous surface after assigning these five open boundary loops.\n")
    out_md.write_text("".join(md))
    return rows


def write_graph_edges_summary(graph, out_csv):
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["edge_id", "parent", "child", "length_mm", "d_in_mm", "d_out_mm", "num_points"])
        for e in graph.edges.values():
            writer.writerow([e.id, e.parent, e.child, e.length, e.d_in, e.d_out, len(e.centerline)])


def write_quality_reports(report, out_json, out_md):
    out_json.write_text(json.dumps(report, indent=2))
    md = []
    md.append(f"# Smooth Parametric Validation Summary: Case {report['case_id']}\n\n")
    md.append("## Graph and Blocks\n\n")
    md.append(f"- Nodes: {report['graph']['num_nodes']}\n")
    md.append(f"- Edges: {report['graph']['num_edges']}\n")
    md.append(f"- Shared ports: {report['shared_ports']}\n")
    md.append(f"- Blocks: {report['blocks']['num_blocks']}\n")
    md.append(f"- Block histogram: `{report['blocks']['block_type_histogram']}`\n\n")
    for key, title in [("semantic_mesh", "Semantic Block Mesh"), ("fused_mesh", "CFD Fused Mesh")]:
        m = report[key]
        md.append(f"## {title}\n\n")
        md.append(f"- Points: {m['points']}\n")
        md.append(f"- Cells: {m['cells']}\n")
        md.append(f"- Open edges: {m['open_edges']}\n")
        md.append(f"- Connected components: {m['connected_components']}\n")
        md.append(f"- Detected boundary loops: {m['detected_open_boundary_loops']}\n")
        md.append(f"- Non-manifold edges: {m['non_manifold_edge_count']}\n\n")
    pv_report = report["shared_port_validation"]
    md.append("## Shared-Port Validation\n\n")
    md.append(f"- Mean position error: {pv_report['mean_position_error']:.6e} mm\n")
    md.append(f"- Max position error: {pv_report['max_position_error']:.6e} mm\n")
    md.append(f"- Mean interface normal dot: {pv_report['mean_interface_dot']:.6f}\n")
    md.append(f"- Failures: {pv_report['num_failures']}\n\n")
    d = report["ct_mask_agreement"]["fused_mesh"]
    md.append("## CT-Mask Agreement: Fused Mesh\n\n")
    md.append(f"- Inside-mask vertex fraction: {d['inside_mask_fraction']:.4f}\n")
    md.append(f"- Mean absolute distance: {d['mean_abs_distance']:.4f} mm\n")
    md.append(f"- Median absolute distance: {d['median_abs_distance']:.4f} mm\n")
    md.append(f"- p90 absolute distance: {d['p90_abs_distance']:.4f} mm\n")
    md.append(f"- p95 absolute distance: {d['p95_abs_distance']:.4f} mm\n")
    md.append(f"- Max absolute distance: {d['max_abs_distance']:.4f} mm\n\n")
    md.append("## Smoothness Notes\n\n")
    md.append(
        "The fused surface is not produced by post-hoc smoothing of the assembled mesh. "
        "Smoothness comes from primitive-level centerline/radius smoothing, "
        "parallel-transport tube lofting for semantic pipes, and a unified implicit "
        "smooth-min blend for the CFD surface around bifurcations.\n"
    )
    out_md.write_text("".join(md))


def copy_if_exists(src, dst):
    src = Path(src)
    dst = Path(dst)
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def write_export_readme(path, report):
    text = f"""# Case 10 CT-RespGeomLib Smooth-Parametric Export

This is the smooth-parametric export for AeroPath case 10.

The geometry is generated from the CT-derived RespGeomLib block model:

CT mask -> AirwayGraph -> SharedPortGraph -> BlockDecomposition -> smooth-parametric geometry.

The canonical representation remains decomposable into RespGeomLib-style blocks. The fused mesh is the downstream CFD/ANSYS artifact.

## Geometry

- `geometry/case10_block_semantic_mesh.vtp`: per-block semantic surface for inspection.
- `geometry/case10_cfd_fused_mesh.vtp`: fused open surface for CFD volume meshing.
- `geometry/case10_cfd_fused_mesh.stl`: STL version for ANSYS/Fluent import testing.

## Method

This package does not use post-hoc smoothing of the final assembled mesh. Smoothness is achieved through:

- primitive-level CT centerline and radius smoothing,
- high-resolution parallel-transport swept tubes for curved-pipe blocks,
- interface-aware fused CFD surface generation using a unified implicit blend around bifurcations,
- final clipping only at the external inlet/outlet port planes.

## Summary

- Graph: {report['graph']['num_nodes']} nodes / {report['graph']['num_edges']} edges
- Shared ports: {report['shared_ports']}
- Blocks: {report['blocks']['num_blocks']}
- Block histogram: `{report['blocks']['block_type_histogram']}`
- Fused mesh: {report['fused_mesh']['points']} points / {report['fused_mesh']['cells']} cells
- External open port loops detected: {report['fused_mesh']['detected_open_boundary_loops']}
- Port validation failures: {report['shared_port_validation']['num_failures']}

The expected external boundary loops are one inlet and four outlets. See `ansys_notes/ansys_named_boundaries.md` and `validation/boundary_ports.csv`.
"""
    path.write_text(text)


def build_export_package(out_dir, export_dir, files, report):
    geometry_dir = export_dir / "geometry"
    block_dir = export_dir / "block_model"
    validation_dir = export_dir / "validation"
    figures_dir = export_dir / "figures"
    ansys_dir = export_dir / "ansys_notes"
    for d in [geometry_dir, block_dir, validation_dir, figures_dir, ansys_dir]:
        d.mkdir(parents=True, exist_ok=True)

    copy_if_exists(files["semantic_vtp"], geometry_dir / "case10_block_semantic_mesh.vtp")
    copy_if_exists(files["fused_vtp"], geometry_dir / "case10_cfd_fused_mesh.vtp")
    copy_if_exists(files["fused_stl"], geometry_dir / "case10_cfd_fused_mesh.stl")

    for key in ["airway_graph_summary", "airway_graph_edges", "shared_ports", "block_decomposition", "respgeomlib_yaml"]:
        copy_if_exists(files[key], block_dir / Path(files[key]).name)

    for key in [
        "generated_ports",
        "port_validation",
        "quality_json",
        "quality_md",
        "validation_json",
        "validation_md",
        "boundary_ports",
        "inlet_outlet_summary",
    ]:
        copy_if_exists(files[key], validation_dir / Path(files[key]).name)

    for key in ["render", "overlay", "ports_overview", "comparison"]:
        copy_if_exists(files[key], figures_dir / Path(files[key]).name)

    copy_if_exists(files["ansys_named_boundaries"], ansys_dir / "ansys_named_boundaries.md")
    write_export_readme(export_dir / "README.md", report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case_id", default="10")
    parser.add_argument("--cut_radius_factor", type=float, default=2.0)
    parser.add_argument("--implicit_spacing", type=float, default=0.5)
    parser.add_argument("--implicit_blend", type=float, default=0.85)
    parser.add_argument("--refine_subdivisions", type=int, default=1)
    parser.add_argument("--refine_projection_iters", type=int, default=3)
    args = parser.parse_args()

    case_id = str(args.case_id)
    base, data, paths = load_pruned(case_id)
    graph = build_airway_graph_from_pruned(data, paths)
    pg = build_shared_port_graph(graph, cut_radius_factor=args.cut_radius_factor)
    dec = build_block_decomposition(graph, pg)

    out_dir = base / "ct_respgeomlib" / "proximal_world_smooth_parametric"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Building smooth semantic block mesh...")
    semantic_mesh, block_ports, smoothness_rows = build_semantic_block_mesh(dec, graph, pg)

    print("Building CFD-ready fused smooth mesh...")
    fused_mesh, _ = build_fused_implicit_mesh(
        graph,
        pg,
        spacing_mm=float(args.implicit_spacing),
        blend_mm=float(args.implicit_blend),
        refine_subdivisions=int(args.refine_subdivisions),
        refine_projection_iters=int(args.refine_projection_iters),
    )

    semantic_vtp = out_dir / "case10_block_semantic_mesh.vtp"
    fused_vtp = out_dir / "case10_cfd_fused_mesh.vtp"
    fused_stl = out_dir / "case10_cfd_fused_mesh.stl"
    smooth_vtp = out_dir / f"aeropath_case_{case_id}_smooth_parametric_mesh.vtp"
    smooth_stl = out_dir / f"aeropath_case_{case_id}_smooth_parametric_mesh.stl"
    generated_ports = out_dir / f"aeropath_case_{case_id}_smooth_parametric_generated_ports.csv"
    port_validation = out_dir / f"aeropath_case_{case_id}_smooth_parametric_port_validation.csv"
    quality_json = out_dir / f"aeropath_case_{case_id}_smooth_parametric_quality_report.json"
    quality_md = out_dir / f"aeropath_case_{case_id}_smooth_parametric_quality_report.md"
    validation_json = out_dir / "smooth_parametric_validation_summary.json"
    validation_md = out_dir / "smooth_parametric_validation_summary.md"
    boundary_csv = out_dir / "boundary_ports.csv"
    inlet_outlet_json = out_dir / "inlet_outlet_summary.json"
    ansys_md = out_dir / "ansys_named_boundaries.md"

    print("Saving meshes...")
    semantic_mesh.save(str(semantic_vtp))
    fused_mesh.save(str(fused_vtp))
    fused_mesh.save(str(fused_stl))
    fused_mesh.save(str(smooth_vtp))
    fused_mesh.save(str(smooth_stl))
    # Reload the saved surfaces to drop transient VTK filter arrays before
    # metric computation and downstream package copy.
    semantic_mesh = pv.read(str(semantic_vtp))
    fused_mesh = pv.read(str(fused_vtp))
    save_ports_csv(block_ports, generated_ports)
    port_val = strict_validate(pg, dec, generated_ports, port_validation)

    graph_summary = summarize_graph(graph)
    block_hist = defaultdict(int)
    for b in dec.blocks.values():
        block_hist[b.block_type] += 1
    block_summary = {
        "num_blocks": int(len(dec.blocks)),
        "block_type_histogram": dict(sorted(block_hist.items())),
    }

    airway_graph_summary = out_dir / "airway_graph_summary.json"
    airway_graph_edges = out_dir / "airway_graph_edges_summary.csv"
    shared_ports_json = out_dir / "shared_ports.json"
    block_decomposition_json = out_dir / "block_decomposition.json"
    respgeomlib_yaml = out_dir / f"aeropath_case_{case_id}_smooth_parametric_respgeomlib.yaml"
    airway_graph_summary.write_text(json.dumps(graph_summary, indent=2))
    write_graph_edges_summary(graph, airway_graph_edges)
    pg.save_json(str(shared_ports_json))
    dec.save_json(str(block_decomposition_json))
    export_to_respgeomlib_yaml(dec, pg, str(respgeomlib_yaml))

    boundary_rows = write_boundary_ports(pg, boundary_csv, inlet_outlet_json, ansys_md)

    print("Computing mesh quality and CT-mask agreement...")
    mask_path = Path("/datasets/CT_RespGeomLib/raw/AeroPath/data") / case_id / f"{case_id}_CT_HR_label_airways.nii.gz"
    mask_img = sitk.ReadImage(str(mask_path))
    mask = sitk.GetArrayFromImage(mask_img) > 0
    spacing_zyx = mask_img.GetSpacing()[::-1]
    outside_dist = ndimage.distance_transform_edt(~mask, sampling=spacing_zyx)
    inside_dist = ndimage.distance_transform_edt(mask, sampling=spacing_zyx)

    semantic_metrics = mesh_metrics(semantic_mesh, expected_open_port_loops=None)
    fused_metrics = mesh_metrics(fused_mesh, expected_open_port_loops=5)
    semantic_ct = ct_mask_agreement(semantic_mesh, mask_img, outside_dist, inside_dist, mask)
    fused_ct = ct_mask_agreement(fused_mesh, mask_img, outside_dist, inside_dist, mask)

    smoothness_summary = {}
    if smoothness_rows:
        for key in [
            "radius_roughness_before",
            "radius_roughness_after",
            "centerline_roughness_before",
            "centerline_roughness_after",
        ]:
            smoothness_summary[key] = float(np.mean([r[key] for r in smoothness_rows]))

    report = {
        "case_id": case_id,
        "mode": "smooth_parametric",
        "cut_radius_factor": float(args.cut_radius_factor),
        "graph": graph_summary,
        "shared_ports": int(len(pg.ports)),
        "blocks": block_summary,
        "semantic_mesh": semantic_metrics,
        "fused_mesh": fused_metrics,
        "shared_port_validation": port_val,
        "boundary_ports": {
            "expected_external_open_port_loops": 5,
            "num_boundary_ports": len(boundary_rows),
            "ports": boundary_rows,
        },
        "ct_mask_agreement": {
            "semantic_mesh": semantic_ct,
            "fused_mesh": fused_ct,
        },
        "visual_smoothness": {
            "per_block": smoothness_rows,
            "summary": smoothness_summary,
            "method": "primitive-level smoothing plus unified implicit smooth-min fusion; no post-hoc final mesh smoothing",
        },
        "paths": {
            "out_dir": str(out_dir),
            "semantic_block_mesh": str(semantic_vtp),
            "cfd_fused_mesh_vtp": str(fused_vtp),
            "cfd_fused_mesh_stl": str(fused_stl),
            "boundary_ports_csv": str(boundary_csv),
            "validation_json": str(validation_json),
        },
    }
    write_quality_reports(report, quality_json, quality_md)
    write_quality_reports(report, validation_json, validation_md)

    print("Rendering figures...")
    render_png = out_dir / f"aeropath_case_{case_id}_smooth_parametric_render.png"
    overlay_png = out_dir / f"aeropath_case_{case_id}_smooth_parametric_overlay.png"
    recon_png = out_dir / "smooth_parametric_reconstruction_only.png"
    overlay_ct_png = out_dir / "smooth_parametric_overlay_ct_mask.png"
    ports_png = out_dir / "smooth_parametric_ports_overview.png"
    comparison_png = out_dir / "smooth_parametric_block_vs_fused_comparison.png"
    render_mesh(fused_mesh, render_png)
    render_mesh(fused_mesh, recon_png)
    render_overlay(fused_mesh, mask_img, mask, overlay_png)
    shutil.copy2(overlay_png, overlay_ct_png)
    render_ports(fused_mesh, external_ports_sorted(pg), ports_png)
    render_block_vs_fused(semantic_mesh, fused_mesh, comparison_png)

    export_dir = ROOT / "exports" / "case10_ansys_respgeomlib_smooth"
    files = {
        "semantic_vtp": semantic_vtp,
        "fused_vtp": fused_vtp,
        "fused_stl": fused_stl,
        "generated_ports": generated_ports,
        "port_validation": port_validation,
        "quality_json": quality_json,
        "quality_md": quality_md,
        "validation_json": validation_json,
        "validation_md": validation_md,
        "boundary_ports": boundary_csv,
        "inlet_outlet_summary": inlet_outlet_json,
        "ansys_named_boundaries": ansys_md,
        "render": recon_png,
        "overlay": overlay_ct_png,
        "ports_overview": ports_png,
        "comparison": comparison_png,
        "airway_graph_summary": airway_graph_summary,
        "airway_graph_edges": airway_graph_edges,
        "shared_ports": shared_ports_json,
        "block_decomposition": block_decomposition_json,
        "respgeomlib_yaml": respgeomlib_yaml,
    }
    build_export_package(out_dir, export_dir, files, report)
    report["paths"]["export_package"] = str(export_dir)
    write_quality_reports(report, quality_json, quality_md)
    write_quality_reports(report, validation_json, validation_md)
    write_export_readme(export_dir / "README.md", report)

    if port_val["num_failures"] != 0:
        raise SystemExit("Strict shared-port validation failed")
    if fused_metrics["detected_open_boundary_loops"] != 5:
        raise SystemExit(
            f"Expected 5 external port loops, detected {fused_metrics['detected_open_boundary_loops']}"
        )

    print()
    print("smooth build completed")
    print("semantic block mesh saved:", semantic_vtp)
    print("CFD fused mesh saved:", fused_vtp)
    print("CFD fused STL saved:", fused_stl)
    print("validation passed")
    print("expected 5 external port loops; detected:", fused_metrics["detected_open_boundary_loops"])
    print("mesh-to-mask distance summary:")
    print("  inside_mask_fraction:", f"{fused_ct['inside_mask_fraction']:.4f}")
    print("  mean_abs_distance_mm:", f"{fused_ct['mean_abs_distance']:.4f}")
    print("  p95_abs_distance_mm:", f"{fused_ct['p95_abs_distance']:.4f}")
    print("export package path:", export_dir)
    print()
    print("Paths:")
    print("  semantic block mesh:", semantic_vtp)
    print("  CFD fused mesh VTP:", fused_vtp)
    print("  CFD fused mesh STL:", fused_stl)
    print("  boundary ports CSV:", boundary_csv)
    print("  validation JSON:", validation_json)
    print("  render PNG:", recon_png)
    print("  export package:", export_dir)
    print()
    print("Numbers:")
    print(
        "  semantic mesh points/cells/open_edges:",
        semantic_metrics["points"],
        semantic_metrics["cells"],
        semantic_metrics["open_edges"],
    )
    print(
        "  fused mesh points/cells/open_edges:",
        fused_metrics["points"],
        fused_metrics["cells"],
        fused_metrics["open_edges"],
    )
    print("  external open port loops:", fused_metrics["detected_open_boundary_loops"])
    print("  graph nodes/edges:", graph_summary["num_nodes"], graph_summary["num_edges"])
    print("  shared ports:", len(pg.ports))
    print("  block histogram:", dict(sorted(block_hist.items())))
    print("  strict port validation result: PASSED")
    print("  CT-mask agreement inside/mean/p95:", fused_ct["inside_mask_fraction"], fused_ct["mean_abs_distance"], fused_ct["p95_abs_distance"])
    print("  visual smoothness: primitive-level smoothing and fused implicit bifurcation blend; no final mesh smoothing")
    print()
    print("RespGeomLib decomposition preserved: YES")
    print("CFD/ANSYS export ready for import testing: YES")
    print("Remaining limitation: fused mesh is a CFD surface linked to block metadata, not a per-face block-decomposed mesh.")


if __name__ == "__main__":
    main()
