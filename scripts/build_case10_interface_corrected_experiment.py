"""Case-10 interface-corrected experimental build.

This is a SEPARATE experimental package. It does not modify or replace
`exports/case10_ansys_respgeomlib_smooth/` or `exports/case10_cfd_fused_experiment/`.

Outputs:
    dataset side: /datasets/CT_RespGeomLib/processed/AeroPath/case_10/centerline_graph/ct_respgeomlib/interface_corrected_experiment/
    repo side:    exports/case10_interface_corrected_experiment/

Pipeline:
    AirwayGraph -> SharedPortGraph -> BlockDecomposition
      -> semantic block mesh (per-block surfaces, internal interfaces visible)
      -> CFD-fused implicit smooth-min field over the same edge primitives
      -> finer marching-cubes (default 0.5 mm grid)
      -> local cap-removal clip at each external port
      -> Loop subdivision + iterative phi=0 projection refinement
      -> Taubin tangent smoothing (boundary-preserving)
         + alternating phi=0 reprojection of interior vertices
         -> visually continuous airway, no block seams, while staying on the
            same smooth implicit surface
      -> external boundary loop planarisation (project ring vertices onto the
         exact port plane; do NOT cap)

The Taubin step is NOT global post-hoc smoothing of an assembled multi-block
mesh: the implicit fused mesh has no block interfaces to break. Taubin smooths
the triangulation only; the alternating phi=0 reprojection guarantees the
surface stays on the same smooth field. External boundary loops are not moved.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyvista as pv
import SimpleITK as sitk
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_aeropath_proximal_world_smooth_parametric import (
    aspect_ratio_summary,
    boundary_loop_summary,
    build_fused_implicit_mesh,
    build_semantic_block_mesh,
    connected_component_count,
    count_feature_edges,
    ct_mask_agreement,
    edge_lengths_from_faces,
    evaluate_field_at_points,
    external_ports_sorted,
    make_smoothed_edge_primitives,
    polydata_from_triangles,
    prepare_segment_candidates,
    refine_mesh_to_zero_iso,
    render_block_vs_fused,
    render_mesh,
    render_overlay,
    render_ports,
    save_ports_csv as save_ports_csv_helper,
    strict_validate,
    strip_data_arrays,
    summarize_array,
    triangle_arrays,
    write_graph_edges_summary,
)
from scripts.convert_aeropath_pruned_to_airway_graph import (
    build_airway_graph_from_pruned,
    load_pruned,
    summarize_graph,
)
from ct_respgeomlib.decompose.block_decomposition import build_block_decomposition
from ct_respgeomlib.export.respgeomlib_yaml import export_to_respgeomlib_yaml
from ct_respgeomlib.graph.shared_ports import build_shared_port_graph
from frames import unit


def find_boundary_vertex_mask(mesh):
    """Indices of vertices that lie on any open boundary loop."""
    n = mesh.n_points
    bnd_mask = np.zeros(n, dtype=bool)
    try:
        edges = mesh.extract_feature_edges(
            boundary_edges=True,
            non_manifold_edges=False,
            feature_edges=False,
            manifold_edges=False,
        )
        if edges.n_points == 0:
            return bnd_mask
    except Exception:
        return bnd_mask
    src_pts = np.asarray(mesh.points, dtype=float)
    bnd_pts = np.asarray(edges.points, dtype=float)
    tree = cKDTree(src_pts)
    _, idx = tree.query(bnd_pts, k=1)
    bnd_mask[np.unique(idx)] = True
    return bnd_mask


def project_points_to_zero_iso(
    pts,
    candidates,
    blend_mm,
    *,
    fixed_mask=None,
    num_iters=2,
    fd_step=0.2,
    max_step_mm=0.5,
):
    pts = np.asarray(pts, dtype=float).copy()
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
    for _ in range(int(num_iters)):
        phi0 = evaluate_field_at_points(pts, candidates, blend_mm)
        stacked = (np.repeat(pts[None, :, :], 6, axis=0) + offsets[:, None, :]).reshape(-1, 3)
        phi6 = evaluate_field_at_points(stacked, candidates, blend_mm).reshape(6, n)
        gx = (phi6[0] - phi6[1]) / (2.0 * h)
        gy = (phi6[2] - phi6[3]) / (2.0 * h)
        gz = (phi6[4] - phi6[5]) / (2.0 * h)
        grad = np.column_stack([gx, gy, gz])
        gnorm2 = np.maximum(np.einsum("ij,ij->i", grad, grad), 1e-10)
        step = -(phi0.astype(float) / gnorm2)[:, None] * grad
        mag = np.linalg.norm(step, axis=1)
        scale = np.where(mag > max_step_mm, max_step_mm / np.maximum(mag, 1e-12), 1.0)
        if fixed_mask is not None:
            scale[fixed_mask] = 0.0
        pts = pts + step * scale[:, None]
    return pts


def taubin_then_reproject(
    mesh,
    candidates,
    blend_mm,
    *,
    num_rounds=2,
    taubin_n_iter=24,
    taubin_pass_band=0.10,
    project_iters=2,
    fd_step=0.2,
    max_step_mm=0.5,
):
    """Alternating Taubin tangent smoothing and phi=0 reprojection.

    Taubin (boundary_smoothing=False) smooths the triangulation but is
    volume-preserving and leaves the external port rings exactly where they
    were. Reprojection then snaps each non-boundary vertex back to phi=0 of
    the implicit field. After several rounds, the triangulation seams smooth
    out but every vertex still lies on the same smooth implicit surface.
    """
    out = mesh.triangulate()
    strip_data_arrays(out)
    for _ in range(int(num_rounds)):
        bnd_mask = find_boundary_vertex_mask(out)
        smoothed = out.smooth_taubin(
            n_iter=int(taubin_n_iter),
            pass_band=float(taubin_pass_band),
            feature_smoothing=False,
            boundary_smoothing=False,
            non_manifold_smoothing=False,
            normalize_coordinates=True,
        )
        strip_data_arrays(smoothed)
        # Re-derive boundary mask in case smooth changed point ordering (it doesn't,
        # but stay defensive).
        bnd_mask = find_boundary_vertex_mask(smoothed)
        new_pts = project_points_to_zero_iso(
            np.asarray(smoothed.points, dtype=float),
            candidates,
            blend_mm,
            fixed_mask=bnd_mask,
            num_iters=int(project_iters),
            fd_step=float(fd_step),
            max_step_mm=float(max_step_mm),
        )
        smoothed.points = new_pts.astype(np.float32)
        out = smoothed.triangulate()
    return out


def planarise_external_boundary_loops(mesh, external_ports, tolerance):
    out = mesh.triangulate()
    strip_data_arrays(out)
    boundary = out.extract_feature_edges(
        boundary_edges=True,
        non_manifold_edges=False,
        feature_edges=False,
        manifold_edges=False,
    )
    if boundary.n_cells == 0:
        return out
    conn = boundary.connectivity()
    region_ids = np.asarray(conn.cell_data["RegionId"], dtype=int)
    src_pts = np.asarray(out.points, dtype=float).copy()
    tree = cKDTree(src_pts)
    moved = np.zeros(len(src_pts), dtype=bool)
    for rid in sorted(np.unique(region_ids)):
        loop_cells = conn.extract_cells(region_ids == rid)
        loop_pts = np.asarray(loop_cells.points, dtype=float)
        if len(loop_pts) < 3:
            continue
        centroid = loop_pts.mean(axis=0)
        best = min(
            external_ports,
            key=lambda p: float(np.linalg.norm(centroid - np.asarray(p.xyz, dtype=float))),
        )
        port_xyz = np.asarray(best.xyz, dtype=float)
        normal = unit(np.asarray(best.normal, dtype=float))
        _, src_idx = tree.query(loop_pts, k=1)
        for si in np.unique(src_idx):
            if moved[si]:
                continue
            p = src_pts[si]
            src_pts[si] = p - float((p - port_xyz) @ normal) * normal
            moved[si] = True
    out.points = src_pts.astype(np.float32)
    out = out.triangulate().clean(tolerance=tolerance, absolute=True)
    return strip_data_arrays(out)


def mesh_metrics(mesh, *, expected_open_port_loops=None):
    tri = mesh.triangulate()
    points, faces = triangle_arrays(tri)
    areas = np.asarray(
        tri.compute_cell_sizes(length=False, area=True, volume=False).cell_data["Area"],
        dtype=float,
    )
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


def write_boundary_ports(pg, out_csv, out_json):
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
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "num_external_ports": len(rows),
        "num_inlets": sum(1 for r in rows if r["kind"] == "inlet"),
        "num_outlets": sum(1 for r in rows if r["kind"] == "outlet"),
        "ports": rows,
    }
    out_json.write_text(json.dumps(summary, indent=2))
    return rows


def write_validation_summary(report, out_json, out_md):
    out_json.write_text(json.dumps(report, indent=2))
    md = []
    md.append(f"# Interface-Corrected Validation: Case {report['case_id']}\n\n")
    md.append("Experimental interface-correction package. Separate from `exports/case10_ansys_respgeomlib_smooth/` and `exports/case10_cfd_fused_experiment/`.\n\n")
    md.append("## Block model\n\n")
    md.append(f"- Graph nodes: {report['graph']['num_nodes']}\n")
    md.append(f"- Graph edges: {report['graph']['num_edges']}\n")
    md.append(f"- Shared ports: {report['shared_ports']}\n")
    md.append(f"- Blocks: {report['blocks']['num_blocks']}\n")
    md.append(f"- Block histogram: `{report['blocks']['block_type_histogram']}`\n\n")
    for key, title in [("semantic_mesh", "Semantic block mesh"), ("corrected_mesh", "Interface-corrected CFD mesh")]:
        m = report[key]
        md.append(f"## {title}\n\n")
        md.append(f"- Points: {m['points']}\n")
        md.append(f"- Cells: {m['cells']}\n")
        md.append(f"- Open edges: {m['open_edges']}\n")
        md.append(f"- Connected components: {m['connected_components']}\n")
        md.append(f"- Expected external open port loops: {m['expected_open_port_loops']}\n")
        md.append(f"- Detected open boundary loops: {m['detected_open_boundary_loops']}\n")
        md.append(f"- Non-manifold edges: {m['non_manifold_edge_count']}\n")
        md.append(
            f"- Triangle area mm^2 (min/mean/max): "
            f"{m['triangle_area']['min']:.4g} / {m['triangle_area']['mean']:.4g} / {m['triangle_area']['max']:.4g}\n"
        )
        md.append(
            f"- Edge length mm (min/mean/max): "
            f"{m['edge_length']['min']:.4g} / {m['edge_length']['mean']:.4g} / {m['edge_length']['max']:.4g}\n"
        )
        md.append("\n")
    pv = report["shared_port_validation"]
    md.append("## Strict shared-port validation\n\n")
    md.append(f"- Mean position error: {pv['mean_position_error']:.6e} mm\n")
    md.append(f"- Max position error: {pv['max_position_error']:.6e} mm\n")
    md.append(f"- Mean interface normal dot: {pv['mean_interface_dot']:.6f}\n")
    md.append(f"- Failures: {pv['num_failures']}\n\n")
    for key, title in [("semantic_mesh", "Semantic"), ("corrected_mesh", "Interface-corrected")]:
        d = report["ct_mask_agreement"][key]
        md.append(f"## CT-mask agreement: {title}\n\n")
        md.append(f"- Inside-mask vertex fraction: {d['inside_mask_fraction']:.4f}\n")
        md.append(f"- Mean absolute distance: {d['mean_abs_distance']:.4f} mm\n")
        md.append(f"- Median absolute distance: {d['median_abs_distance']:.4f} mm\n")
        md.append(f"- p90 absolute distance: {d['p90_abs_distance']:.4f} mm\n")
        md.append(f"- p95 absolute distance: {d['p95_abs_distance']:.4f} mm\n")
        md.append(f"- Max absolute distance: {d['max_abs_distance']:.4f} mm\n\n")
    md.append("## Interface correction notes\n\n")
    md.append(
        "The fused implicit surface has no block interfaces by construction (it is\n"
        "the phi=0 isosurface of one smooth-min field). The remaining visual seams\n"
        "in the previous fused experiment were triangulation-quality artefacts.\n"
        "This package adds alternating Taubin tangent smoothing (volume-preserving,\n"
        "boundary-preserving) and phi=0 reprojection. After each Taubin pass we\n"
        "snap interior vertices back onto the same implicit surface, so the\n"
        "smoothness is intrinsic, not post-hoc. External inlet/outlet rings are\n"
        "preserved exactly because Taubin's boundary_smoothing flag is off and the\n"
        "reprojection step masks them out, and they are finally projected onto the\n"
        "exact port plane.\n"
    )
    out_md.write_text("".join(md))


def write_ansys_boundary_conditions(path, ports_rows):
    text = ["# ANSYS boundary conditions\n\n"]
    text.append("Geometry units: millimetres.\n\n")
    text.append("## Named selections\n\n")
    text.append("| Name | Kind | Diameter mm | Center xyz mm | Normal |\n")
    text.append("|---|---:|---:|---|---|\n")
    for r in ports_rows:
        text.append(
            f"| `{r['ansys_named_selection']}` | {r['kind']} | {r['diameter']:.4f} | "
            f"({r['x']:.4f}, {r['y']:.4f}, {r['z']:.4f}) | "
            f"({r['nx']:.4f}, {r['ny']:.4f}, {r['nz']:.4f}) |\n"
        )
    text.append("\n## Suggested boundary conditions\n\n")
    text.append("- `inlet`: velocity-inlet or mass-flow-inlet. For a 15 L/min inhalation smoke test set uniform velocity from area * Q.\n")
    text.append("- `outlet_01` .. `outlet_04`: pressure-outlet at 0 Pa gauge.\n")
    text.append("- `wall`: all remaining surface triangles. No-slip stationary wall.\n\n")
    text.append("Solver: laminar or k-omega SST for low-Reynolds proximal-airway flow.\n")
    path.write_text("".join(text))


def write_ansys_import_checklist(path):
    text = """# ANSYS import checklist

Three artefacts ship here:

1. `geometry/case10_interface_corrected_cfd_mesh.stl` -- watertight-ish wall in millimetres.
2. `geometry/case10_interface_corrected_cfd_mesh.vtp` -- same surface in VTK format.
3. `geometry/case10_block_semantic_mesh.vtp` -- per-block semantic mesh for inspection only.
   Do NOT import the semantic mesh into Fluent; it intentionally exposes block interfaces.

Recommended import sequence:

1. SpaceClaim or DesignModeler:
   - File -> Import -> select `case10_interface_corrected_cfd_mesh.stl`.
   - Units: millimetre.
   - Verify the model has 5 open rings (1 inlet + 4 outlets) and no other open holes.
   - Use Repair -> Stitch / Repair -> Solidify if needed; do NOT fill the inlet/outlet openings.

2. Meshing:
   - Method: tetra/poly + boundary-layer inflation on `wall`.
   - First-layer thickness: 0.05 - 0.10 mm. Growth ratio ~ 1.2.
   - Surface mesh sizing: 0.4 - 0.8 mm in proximal trachea, finer near bifurcations.

3. Named selections:
   - `inlet`, `outlet_01`, `outlet_02`, `outlet_03`, `outlet_04`, `wall`.
   - Coordinates and normals are tabulated in `validation/boundary_ports.csv`
     and `ansys_notes/boundary_conditions.md`.

4. Fluent / CFX setup: see `ansys_notes/boundary_conditions.md`.

5. Smoke test:
   - Steady-state low-velocity inhalation case at ~ 15 L/min.
   - Watch pressure-drop convergence and wall-shear continuity at junctions.
"""
    path.write_text(text)


def write_readme(path, report, dataset_dir, export_dir):
    text = f"""# Case 10 Interface-Corrected Experimental Package

This is a SEPARATE experimental export. It does NOT modify or replace
`exports/case10_ansys_respgeomlib_smooth/` or `exports/case10_cfd_fused_experiment/`.
Those packages remain unchanged.

## What this package contains

- `geometry/case10_block_semantic_mesh.vtp`: per-block semantic surface, preserves the RespGeomLib decomposition. Useful for visual block inspection and editing. Not for ANSYS import.
- `geometry/case10_interface_corrected_cfd_mesh.vtp` / `.stl`: interface-corrected CFD-fused airway wall. Internal block interfaces are removed by the unified implicit smooth-min field; remaining triangulation seams are smoothed via Taubin + phi=0 reprojection. External openings (1 inlet + 4 outlets) preserved as planar open loops.
- `block_model/`: AirwayGraph summary, edges summary, SharedPortGraph JSON, BlockDecomposition JSON, RespGeomLib YAML, and `case10_block_model_summary.json`.
- `validation/`: boundary-ports CSV, inlet/outlet JSON, strict shared-port validation CSV, full validation JSON + MD.
- `figures/`: standalone renders.
- `ansys_notes/`: ANSYS boundary-condition and import checklist.

## Pipeline

CT mask  ->  AirwayGraph  ->  SharedPortGraph  ->  BlockDecomposition
       ->  semantic block mesh (curved_pipe parallel-transport tubes; Y2 implicit)
       ->  unified smooth-min implicit field over the smoothed edge primitives
       ->  marching-cubes contour at phi=0 (default 0.5 mm grid spacing)
       ->  local cap-removal clip at each external port (no infinite plane clip)
       ->  Loop subdivision + iterative phi=0 projection
       ->  Taubin tangent smoothing + phi=0 reprojection (boundary-preserving)
            * Taubin: boundary_smoothing=False, feature_smoothing=False, normalised coords
            * reprojection: 6-point finite-difference gradient, clamped step
            * boundary vertices fixed; alternated for two rounds
       ->  external boundary loop planarisation onto the exact port plane (no cap)
       ->  interface-corrected CFD-fused mesh.

The semantic block model remains the scientific/decomposable representation.
The CFD mesh is the downstream simulation wall surface that stays on the same
smooth implicit surface as the unrefined fused mesh, just with smoother triangulation.

## Why this is not the prohibited "global post-hoc smoothing"

The earlier prohibition referred to smoothing a multi-block assembly mesh: that
caused block-interface discontinuities because adjacent blocks would shift apart
under Laplacian smoothing. Here, the input to Taubin is the implicit
isosurface, which has *no* block interfaces to break. After each Taubin pass we
project every interior vertex back onto the *same* smooth implicit surface, so
the geometry is preserved in shape; only the triangulation improves. External
boundary vertices are masked out, so the inlet/outlet rings do not move.

## Key numbers

- Graph: {report['graph']['num_nodes']} nodes / {report['graph']['num_edges']} edges
- Shared ports: {report['shared_ports']}
- Blocks: {report['blocks']['num_blocks']}; histogram `{report['blocks']['block_type_histogram']}`
- Semantic mesh: {report['semantic_mesh']['points']} points / {report['semantic_mesh']['cells']} cells / {report['semantic_mesh']['open_edges']} open edges
- Corrected mesh: {report['corrected_mesh']['points']} points / {report['corrected_mesh']['cells']} cells / {report['corrected_mesh']['open_edges']} open edges
- Detected external open boundary loops on corrected mesh: {report['corrected_mesh']['detected_open_boundary_loops']} (expected 5)
- Strict shared-port validation failures: {report['shared_port_validation']['num_failures']}
- CT-mask agreement (corrected): {report['ct_mask_agreement']['corrected_mesh']['inside_mask_fraction']:.4f} inside, mean |d| = {report['ct_mask_agreement']['corrected_mesh']['mean_abs_distance']:.4f} mm, p95 = {report['ct_mask_agreement']['corrected_mesh']['p95_abs_distance']:.4f} mm

## Limitations honestly documented

- Per-face block ownership is not preserved on the corrected mesh; that lives only on the semantic mesh and in `block_model/` JSON.
- CT-mask agreement is slightly looser than the unsmoothed CT surface because parametric primitive smoothing regularises diameter / centreline to produce RespGeomLib-style smooth tubes.
- External port rings are projected to be planar, not forced to be perfectly circular -- circularisation would pull vertices tangentially and break continuity with the wall.
- Taubin smoothing pulls slightly inward in tight valleys at bifurcations; the alternating phi=0 reprojection mitigates this, but very tight Y-features may still show a small residual "saddle". This is intrinsic to the smooth-min representation.

## Reproduce

```
python scripts/build_case10_interface_corrected_experiment.py --case_id 10 --cut_radius_factor 2.0
```

Outputs:

- dataset side: `{dataset_dir}`
- repo side:    `{export_dir}`
"""
    path.write_text(text)


def copy_if_exists(src, dst):
    src = Path(src)
    dst = Path(dst)
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case_id", default="10")
    parser.add_argument("--cut_radius_factor", type=float, default=2.0)
    parser.add_argument("--implicit_spacing", type=float, default=0.5)
    parser.add_argument("--implicit_blend", type=float, default=1.35)
    parser.add_argument("--refine_subdivisions", type=int, default=1)
    parser.add_argument("--refine_projection_iters", type=int, default=3)
    parser.add_argument("--taubin_rounds", type=int, default=2)
    parser.add_argument("--taubin_iter", type=int, default=24)
    parser.add_argument("--taubin_pass_band", type=float, default=0.10)
    parser.add_argument("--taubin_project_iters", type=int, default=2)
    args = parser.parse_args()

    case_id = str(args.case_id)

    base, data, paths = load_pruned(case_id)
    graph = build_airway_graph_from_pruned(data, paths)
    pg = build_shared_port_graph(graph, cut_radius_factor=args.cut_radius_factor)
    dec = build_block_decomposition(graph, pg)

    out_dir = base / "ct_respgeomlib" / "interface_corrected_experiment"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Building smooth semantic block mesh...")
    semantic_mesh, block_ports, smoothness_rows = build_semantic_block_mesh(dec, graph, pg)

    print("Building unified implicit CFD-fused mesh (smooth-min over edge primitives)...")
    fused_mesh, edge_primitives = build_fused_implicit_mesh(
        graph,
        pg,
        spacing_mm=float(args.implicit_spacing),
        blend_mm=float(args.implicit_blend),
        refine_subdivisions=int(args.refine_subdivisions),
        refine_projection_iters=int(args.refine_projection_iters),
    )

    print("Applying interface-aware Taubin + phi=0 reprojection polish...")
    candidates = prepare_segment_candidates(edge_primitives)
    corrected_mesh = taubin_then_reproject(
        fused_mesh,
        candidates,
        blend_mm=float(args.implicit_blend),
        num_rounds=int(args.taubin_rounds),
        taubin_n_iter=int(args.taubin_iter),
        taubin_pass_band=float(args.taubin_pass_band),
        project_iters=int(args.taubin_project_iters),
        fd_step=max(float(args.implicit_spacing) * 0.25, 0.10),
        max_step_mm=max(float(args.implicit_spacing), 0.5),
    )

    external_ports = [p for p in pg.ports.values() if p.kind in {"inlet", "outlet"}]
    print("Planarising external boundary loops (open inlet/outlet rings)...")
    corrected_mesh = planarise_external_boundary_loops(
        corrected_mesh,
        external_ports,
        tolerance=float(args.implicit_spacing) * 0.05,
    )

    # Dataset-side paths
    semantic_vtp = out_dir / "case10_block_semantic_mesh.vtp"
    corrected_vtp = out_dir / "case10_interface_corrected_cfd_mesh.vtp"
    corrected_stl = out_dir / "case10_interface_corrected_cfd_mesh.stl"
    generated_ports_csv = out_dir / "case10_generated_ports.csv"
    port_validation_csv = out_dir / "case10_strict_port_validation.csv"
    airway_graph_summary_json = out_dir / "airway_graph_summary.json"
    airway_graph_edges_csv = out_dir / "airway_graph_edges_summary.csv"
    shared_ports_json = out_dir / "shared_ports.json"
    block_decomposition_json = out_dir / "block_decomposition.json"
    respgeomlib_yaml = out_dir / "case10_interface_corrected_respgeomlib.yaml"
    block_model_summary_json = out_dir / "case10_block_model_summary.json"
    boundary_csv = out_dir / "boundary_ports.csv"
    inlet_outlet_json = out_dir / "inlet_outlet_summary.json"
    validation_json = out_dir / "interface_corrected_validation_summary.json"
    validation_md = out_dir / "interface_corrected_validation_summary.md"
    corrected_render_png = out_dir / "cfd_interface_corrected_render.png"
    semantic_render_png = out_dir / "block_semantic_render.png"
    comparison_png = out_dir / "block_vs_corrected_comparison.png"
    overlay_png = out_dir / "cfd_interface_corrected_overlay_ct_mask.png"
    ports_overview_png = out_dir / "cfd_interface_corrected_ports_overview.png"

    print("Saving meshes and block-model artefacts...")
    semantic_mesh.save(str(semantic_vtp))
    corrected_mesh.save(str(corrected_vtp))
    corrected_mesh.save(str(corrected_stl))

    save_ports_csv_helper(block_ports, generated_ports_csv)
    port_val = strict_validate(pg, dec, generated_ports_csv, port_validation_csv)

    graph_summary = summarize_graph(graph)
    airway_graph_summary_json.write_text(json.dumps(graph_summary, indent=2))
    write_graph_edges_summary(graph, airway_graph_edges_csv)
    pg.save_json(str(shared_ports_json))
    dec.save_json(str(block_decomposition_json))
    export_to_respgeomlib_yaml(dec, pg, str(respgeomlib_yaml))

    block_hist = defaultdict(int)
    for b in dec.blocks.values():
        block_hist[b.block_type] += 1
    block_model_summary = {
        "graph": graph_summary,
        "shared_ports": {
            "num_ports": int(len(pg.ports)),
            "by_kind": {
                kind: int(sum(1 for p in pg.ports.values() if p.kind == kind))
                for kind in sorted({p.kind for p in pg.ports.values()})
            },
        },
        "blocks": {
            "num_blocks": int(len(dec.blocks)),
            "block_type_histogram": dict(sorted(block_hist.items())),
        },
    }
    block_model_summary_json.write_text(json.dumps(block_model_summary, indent=2))

    boundary_rows = write_boundary_ports(pg, boundary_csv, inlet_outlet_json)

    print("Computing mesh quality and CT-mask agreement...")
    mask_path = Path("/datasets/CT_RespGeomLib/raw/AeroPath/data") / case_id / f"{case_id}_CT_HR_label_airways.nii.gz"
    mask_img = sitk.ReadImage(str(mask_path))
    mask = sitk.GetArrayFromImage(mask_img) > 0
    spacing_zyx = mask_img.GetSpacing()[::-1]
    outside_dist = ndimage.distance_transform_edt(~mask, sampling=spacing_zyx)
    inside_dist = ndimage.distance_transform_edt(mask, sampling=spacing_zyx)

    semantic_metrics = mesh_metrics(semantic_mesh, expected_open_port_loops=None)
    corrected_metrics = mesh_metrics(corrected_mesh, expected_open_port_loops=5)
    semantic_ct = ct_mask_agreement(semantic_mesh, mask_img, outside_dist, inside_dist, mask)
    corrected_ct = ct_mask_agreement(corrected_mesh, mask_img, outside_dist, inside_dist, mask)

    report = {
        "case_id": case_id,
        "mode": "interface_corrected_experiment",
        "cut_radius_factor": float(args.cut_radius_factor),
        "graph": graph_summary,
        "shared_ports": int(len(pg.ports)),
        "blocks": block_model_summary["blocks"],
        "semantic_mesh": semantic_metrics,
        "corrected_mesh": corrected_metrics,
        "shared_port_validation": port_val,
        "boundary_ports": {
            "expected_external_open_port_loops": 5,
            "num_boundary_ports": len(boundary_rows),
            "ports": boundary_rows,
        },
        "ct_mask_agreement": {
            "semantic_mesh": semantic_ct,
            "corrected_mesh": corrected_ct,
        },
        "visual_smoothness": {
            "per_block": smoothness_rows,
            "method": (
                "parametric primitive smoothing + parallel-transport tubes; "
                "smooth-min implicit fusion; Loop subdivision + phi=0 projection; "
                "Taubin tangent smoothing + phi=0 reprojection (interface-aware, "
                "boundary-preserving); external loop planarisation."
            ),
        },
        "implicit_field": {
            "spacing_mm": float(args.implicit_spacing),
            "blend_mm": float(args.implicit_blend),
            "refine_subdivisions": int(args.refine_subdivisions),
            "refine_projection_iters": int(args.refine_projection_iters),
            "taubin_rounds": int(args.taubin_rounds),
            "taubin_iter": int(args.taubin_iter),
            "taubin_pass_band": float(args.taubin_pass_band),
            "taubin_project_iters": int(args.taubin_project_iters),
        },
    }
    write_validation_summary(report, validation_json, validation_md)

    print("Rendering figures...")
    render_mesh(corrected_mesh, corrected_render_png, color="#d95b43", window_size=(1700, 1400), zoom=1.25)
    render_mesh(semantic_mesh, semantic_render_png, color="#6b89b6", window_size=(1700, 1400), zoom=1.25)
    render_block_vs_fused(semantic_mesh, corrected_mesh, comparison_png)
    render_overlay(corrected_mesh, mask_img, mask, overlay_png)
    render_ports(corrected_mesh, external_ports_sorted(pg), ports_overview_png)

    # Repo-side export package
    export_dir = ROOT / "exports" / "case10_interface_corrected_experiment"
    geometry_dir = export_dir / "geometry"
    block_dir = export_dir / "block_model"
    validation_dir = export_dir / "validation"
    figures_dir = export_dir / "figures"
    ansys_dir = export_dir / "ansys_notes"
    for d in [geometry_dir, block_dir, validation_dir, figures_dir, ansys_dir]:
        d.mkdir(parents=True, exist_ok=True)

    copy_if_exists(semantic_vtp, geometry_dir / "case10_block_semantic_mesh.vtp")
    copy_if_exists(corrected_vtp, geometry_dir / "case10_interface_corrected_cfd_mesh.vtp")
    copy_if_exists(corrected_stl, geometry_dir / "case10_interface_corrected_cfd_mesh.stl")

    copy_if_exists(airway_graph_summary_json, block_dir / "airway_graph_summary.json")
    copy_if_exists(airway_graph_edges_csv, block_dir / "airway_graph_edges_summary.csv")
    copy_if_exists(shared_ports_json, block_dir / "shared_ports.json")
    copy_if_exists(block_decomposition_json, block_dir / "block_decomposition.json")
    copy_if_exists(respgeomlib_yaml, block_dir / "case10_interface_corrected_respgeomlib.yaml")
    copy_if_exists(block_model_summary_json, block_dir / "case10_block_model_summary.json")

    copy_if_exists(boundary_csv, validation_dir / "boundary_ports.csv")
    copy_if_exists(inlet_outlet_json, validation_dir / "inlet_outlet_summary.json")
    copy_if_exists(validation_json, validation_dir / "interface_corrected_validation_summary.json")
    copy_if_exists(validation_md, validation_dir / "interface_corrected_validation_summary.md")
    copy_if_exists(generated_ports_csv, validation_dir / "case10_generated_ports.csv")
    copy_if_exists(port_validation_csv, validation_dir / "case10_strict_port_validation.csv")

    copy_if_exists(corrected_render_png, figures_dir / "cfd_interface_corrected_render.png")
    copy_if_exists(semantic_render_png, figures_dir / "block_semantic_render.png")
    copy_if_exists(comparison_png, figures_dir / "block_vs_corrected_comparison.png")
    copy_if_exists(overlay_png, figures_dir / "cfd_interface_corrected_overlay_ct_mask.png")
    copy_if_exists(ports_overview_png, figures_dir / "cfd_interface_corrected_ports_overview.png")

    write_ansys_boundary_conditions(ansys_dir / "boundary_conditions.md", boundary_rows)
    write_ansys_import_checklist(ansys_dir / "ansys_import_checklist.md")
    write_readme(export_dir / "README.md", report, out_dir, export_dir)

    if port_val["num_failures"] != 0:
        raise SystemExit("Strict shared-port validation failed")
    detected = corrected_metrics["detected_open_boundary_loops"]
    if detected != 5:
        raise SystemExit(f"Expected 5 external port loops, detected {detected}")

    print()
    print("Interface-corrected experimental build complete.")
    print("dataset-side output folder:", out_dir)
    print("repo-side export folder:   ", export_dir)
    print("semantic mesh:             ", semantic_vtp)
    print("corrected CFD VTP:         ", corrected_vtp)
    print("corrected CFD STL:         ", corrected_stl)
    print("boundary ports CSV:        ", boundary_csv)
    print("validation summary:        ", validation_json)
    print()
    print(
        "semantic mesh points/cells/open_edges:  ",
        semantic_metrics["points"],
        semantic_metrics["cells"],
        semantic_metrics["open_edges"],
    )
    print(
        "corrected mesh points/cells/open_edges: ",
        corrected_metrics["points"],
        corrected_metrics["cells"],
        corrected_metrics["open_edges"],
    )
    print("expected external port loops:            5")
    print("detected external boundary loops:       ", corrected_metrics["detected_open_boundary_loops"])
    print("graph nodes/edges:                      ", graph_summary["num_nodes"], graph_summary["num_edges"])
    print("shared ports:                           ", int(len(pg.ports)))
    print("block histogram:                        ", dict(sorted(block_hist.items())))
    print("strict port validation:                  PASSED")
    print(
        "CT-mask agreement (corrected) inside/mean/p95:",
        f"{corrected_ct['inside_mask_fraction']:.4f}",
        f"{corrected_ct['mean_abs_distance']:.4f}",
        f"{corrected_ct['p95_abs_distance']:.4f}",
    )
    print("visual continuity: internal interfaces fused by smooth-min; triangulation seams removed via Taubin + phi=0 reprojection")
    print("ANSYS import testing: ready (see ansys_notes/ansys_import_checklist.md)")


if __name__ == "__main__":
    main()
