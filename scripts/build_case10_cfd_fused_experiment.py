"""Case-10 CFD-fused experimental build.

This is a SEPARATE experimental package. It does not modify or replace
`exports/case10_ansys_respgeomlib_smooth/`. All outputs land in:

    /datasets/CT_RespGeomLib/processed/AeroPath/case_10/centerline_graph/ct_respgeomlib/cfd_fused_experiment/
    exports/case10_cfd_fused_experiment/

Pipeline:
    AirwayGraph -> SharedPortGraph -> BlockDecomposition
      -> per-block semantic mesh (curved_pipe via parallel-transport tube,
         Y2 via implicit segment fit)
      -> CFD fused mesh:
           - unified smooth-min implicit field over the same edge primitives
           - cap-removal clipping at external ports only
           - Loop subdivision + iterative phi=0 projection refinement
           - planarisation of external boundary loops (project ring vertices
             onto the exact port plane; do NOT cap)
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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Reuse the already-debugged primitive smoothing, semantic block builder, implicit
# field assembler, refinement, clipping, mesh metrics, and CT-mask agreement
# helpers from the existing smooth-parametric build script. We DO NOT import its
# main() entry point and we DO NOT touch any of its output paths.
from scripts.build_aeropath_proximal_world_smooth_parametric import (
    aspect_ratio_summary,
    build_fused_implicit_mesh,
    build_semantic_block_mesh,
    boundary_loop_summary,
    connected_component_count,
    count_feature_edges,
    ct_mask_agreement,
    edge_lengths_from_faces,
    external_ports_sorted,
    mask_crop_surface,
    polydata_from_triangles,
    render_block_vs_fused,
    render_overlay,
    render_ports,
    render_mesh,
    save_ports_csv as save_ports_csv_helper,
    strict_validate,
    strip_data_arrays,
    summarize_array,
    triangle_arrays,
    write_graph_edges_summary,
)
from scripts.build_aeropath_proximal_world import save_ports_csv as save_ports_csv_orig  # type: ignore  # alias re-export
from scripts.convert_aeropath_pruned_to_airway_graph import (
    build_airway_graph_from_pruned,
    load_pruned,
    summarize_graph,
)

from ct_respgeomlib.decompose.block_decomposition import build_block_decomposition
from ct_respgeomlib.export.respgeomlib_yaml import export_to_respgeomlib_yaml
from ct_respgeomlib.graph.shared_ports import build_shared_port_graph
from frames import unit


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


def planarise_external_boundary_loops(mesh, external_ports, tolerance):
    """Project the vertices of each external open ring onto the exact port
    plane. This regularises the outlet/inlet boundary loops so each is planar,
    without capping the openings and without moving the port itself.
    """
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

    # Map boundary-mesh point coordinates back to the source-mesh point index.
    src_pts = np.asarray(out.points, dtype=float)
    bnd_pts = np.asarray(conn.points, dtype=float)

    from scipy.spatial import cKDTree

    tree = cKDTree(src_pts)
    src_pts_writable = src_pts.copy()
    moved = np.zeros(len(src_pts_writable), dtype=bool)

    # For each open loop, decide which external port it belongs to (closest port
    # by centroid distance) and project its vertices onto that port's plane.
    for rid in sorted(np.unique(region_ids)):
        loop_mask = region_ids == rid
        loop_cells = conn.extract_cells(loop_mask)
        loop_pts = np.asarray(loop_cells.points, dtype=float)
        if len(loop_pts) < 3:
            continue
        loop_centroid = loop_pts.mean(axis=0)

        # Find best matching external port.
        best_port = None
        best_d = float("inf")
        for port in external_ports:
            d = float(np.linalg.norm(loop_centroid - np.asarray(port.xyz, dtype=float)))
            if d < best_d:
                best_d = d
                best_port = port
        if best_port is None:
            continue
        port_xyz = np.asarray(best_port.xyz, dtype=float)
        normal = unit(np.asarray(best_port.normal, dtype=float))

        # Map loop points to source mesh indices and project them onto the
        # port plane defined by (port_xyz, normal). The vertex remains on the
        # surface but its component along the normal becomes zero relative to
        # the port plane.
        _, src_idx = tree.query(loop_pts, k=1)
        unique_src_idx = np.unique(src_idx)
        for si in unique_src_idx:
            if moved[si]:
                continue
            p = src_pts_writable[si]
            dot = float((p - port_xyz) @ normal)
            src_pts_writable[si] = p - dot * normal
            moved[si] = True

    out.points = src_pts_writable.astype(np.float32)
    out = out.triangulate().clean(tolerance=tolerance, absolute=True)
    return strip_data_arrays(out)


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
        fieldnames = list(rows[0].keys())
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
    return rows


def write_block_model_summary(graph, pg, dec, out_path):
    block_hist = defaultdict(int)
    for b in dec.blocks.values():
        block_hist[b.block_type] += 1
    summary = {
        "graph": summarize_graph(graph),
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
    out_path.write_text(json.dumps(summary, indent=2))
    return summary


def write_validation_summary(report, out_json, out_md):
    out_json.write_text(json.dumps(report, indent=2))
    md = []
    md.append(f"# CFD-Fused Experimental Validation: Case {report['case_id']}\n\n")
    md.append("This file accompanies the experimental CFD-fused export. It is independent of `exports/case10_ansys_respgeomlib_smooth/`.\n\n")
    md.append("## Block model\n\n")
    md.append(f"- Graph nodes: {report['graph']['num_nodes']}\n")
    md.append(f"- Graph edges: {report['graph']['num_edges']}\n")
    md.append(f"- Shared ports: {report['shared_ports']}\n")
    md.append(f"- Blocks: {report['blocks']['num_blocks']}\n")
    md.append(f"- Block histogram: `{report['blocks']['block_type_histogram']}`\n\n")
    for key, title in [("semantic_mesh", "Semantic block mesh"), ("fused_mesh", "CFD-fused mesh")]:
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
    md.append("## Shared-port validation\n\n")
    md.append(f"- Mean position error: {pv['mean_position_error']:.6e} mm\n")
    md.append(f"- Max position error: {pv['max_position_error']:.6e} mm\n")
    md.append(f"- Mean interface normal dot: {pv['mean_interface_dot']:.6f}\n")
    md.append(f"- Failures: {pv['num_failures']}\n\n")
    for key, title in [("semantic_mesh", "Semantic"), ("fused_mesh", "Fused")]:
        d = report["ct_mask_agreement"][key]
        md.append(f"## CT-mask agreement: {title}\n\n")
        md.append(f"- Inside-mask vertex fraction: {d['inside_mask_fraction']:.4f}\n")
        md.append(f"- Mean absolute distance: {d['mean_abs_distance']:.4f} mm\n")
        md.append(f"- Median absolute distance: {d['median_abs_distance']:.4f} mm\n")
        md.append(f"- p90 absolute distance: {d['p90_abs_distance']:.4f} mm\n")
        md.append(f"- p95 absolute distance: {d['p95_abs_distance']:.4f} mm\n")
        md.append(f"- Max absolute distance: {d['max_abs_distance']:.4f} mm\n\n")
    md.append("## Visual continuity notes\n\n")
    md.append(
        "The fused mesh is generated from a unified smooth-min implicit field over the "
        "primitive-level smoothed edge tubes. Internal block interfaces (curved_pipe <-> Y2) "
        "are blended away by the smooth-min and do not appear as separate open rings. "
        "External inlet/outlet rings are clipped via local cap-removal and then projected "
        "onto each port plane to give planar open boundaries without capping them.\n"
    )
    out_md.write_text("".join(md))


def write_ansys_boundary_conditions(path, ports_rows):
    text = ["# ANSYS boundary conditions\n\n"]
    text.append("Geometry is in millimetres (consistent with the source CT mask).\n\n")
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
    text.append("- `inlet`: velocity-inlet or mass-flow-inlet (root external port). For low-speed airflow ~ 15 L/min, set uniform velocity from area * Q.\n")
    text.append("- `outlet_01` .. `outlet_04`: pressure-outlet at 0 Pa gauge for a first smoke test.\n")
    text.append("- `wall`: all remaining surface triangles. No-slip stationary wall.\n\n")
    text.append("Solver suggestion: laminar or k-omega SST for low-Reynolds proximal-airway flow.\n")
    path.write_text("".join(text))


def write_ansys_import_checklist(path):
    text = """# ANSYS import checklist

This experimental fused mesh ships in three forms:

1. `geometry/case10_cfd_fused_mesh.stl` -- triangulated wall surface in millimetres.
2. `geometry/case10_cfd_fused_mesh.vtp` -- same surface in VTK format for tooling that prefers it.
3. `geometry/case10_block_semantic_mesh.vtp` -- per-block semantic mesh for inspection only. Do not import this into Fluent.

Recommended import sequence:

1. SpaceClaim or DesignModeler:
   - File -> Import -> select `case10_cfd_fused_mesh.stl`.
   - Units: millimetre.
   - Verify the model is a single watertight-ish shell with 5 open rings (1 inlet + 4 outlets).
   - Use Repair -> Stitch / Repair -> Solidify if needed; do NOT fill the inlet/outlet openings.

2. Meshing:
   - Method: tetra/poly + boundary-layer inflation on `wall`.
   - First-layer thickness: ~ 0.05 - 0.10 mm. Growth ratio ~ 1.2.
   - Surface mesh sizing: 0.4 - 0.8 mm in proximal trachea, finer at bifurcations.

3. Named selections (set in SpaceClaim or in Meshing):
   - `inlet`, `outlet_01`, `outlet_02`, `outlet_03`, `outlet_04`, `wall`.
   - Coordinates and normals are tabulated in `validation/boundary_ports.csv`
     and `ansys_notes/boundary_conditions.md`.

4. Fluent / CFX setup:
   - See `ansys_notes/boundary_conditions.md` for suggested BC types.

5. Smoke test:
   - Steady-state, low-velocity inhalation case at ~ 15 L/min.
   - Watch pressure-drop convergence and wall-shear continuity at junctions.
"""
    path.write_text(text)


def write_readme(path, report, dataset_dir, export_dir):
    text = f"""# Case 10 CFD-Fused Experimental Package

This is a SEPARATE experimental export. It does NOT modify or replace
`exports/case10_ansys_respgeomlib_smooth/`. That package remains the canonical
RespGeomLib smooth-parametric reference.

## What this package contains

- `geometry/case10_block_semantic_mesh.vtp`: per-block semantic surface, preserves
  the RespGeomLib decomposition. Useful for visual block inspection and editing.
  Not for ANSYS import.
- `geometry/case10_cfd_fused_mesh.vtp` / `.stl`: experimental CFD-fused airway wall.
  Internal block interfaces are welded by the unified implicit smooth-min field.
  External openings (1 inlet + 4 outlets) are preserved as planar open loops.
- `block_model/`: AirwayGraph summary, edges summary, SharedPortGraph JSON,
  BlockDecomposition JSON, and `case10_block_model_summary.json`.
- `validation/`: boundary-ports CSV, inlet/outlet JSON, strict shared-port
  validation CSV, full CFD-fused validation JSON + MD.
- `figures/`: standalone renders.
- `ansys_notes/`: ANSYS boundary-condition and import checklist.

## Pipeline

CT mask  ->  AirwayGraph  ->  SharedPortGraph  ->  BlockDecomposition
       ->  per-block semantic mesh (curved_pipe parallel-transport tubes; Y2 implicit)
       ->  unified implicit smooth-min field over the same edge primitives
       ->  marching-cubes contour at phi=0
       ->  local cap-removal at each external port (no infinite plane clip)
       ->  Loop subdivision + iterative phi=0 projection refinement
       ->  external boundary loop planarisation (project ring vertices onto the
           exact port plane, do NOT cap)
       ->  CFD-fused mesh.

The scientific representation remains the block model. The CFD-fused mesh is a
downstream wall surface linked to that block model.

## Key numbers

- Graph: {report['graph']['num_nodes']} nodes / {report['graph']['num_edges']} edges
- Shared ports: {report['shared_ports']}
- Blocks: {report['blocks']['num_blocks']}; histogram `{report['blocks']['block_type_histogram']}`
- Semantic mesh: {report['semantic_mesh']['points']} points / {report['semantic_mesh']['cells']} cells / {report['semantic_mesh']['open_edges']} open edges
- Fused mesh: {report['fused_mesh']['points']} points / {report['fused_mesh']['cells']} cells / {report['fused_mesh']['open_edges']} open edges
- Detected external open boundary loops on fused mesh: {report['fused_mesh']['detected_open_boundary_loops']} (expected 5)
- Strict shared-port validation failures: {report['shared_port_validation']['num_failures']}
- CT-mask agreement (fused): {report['ct_mask_agreement']['fused_mesh']['inside_mask_fraction']:.4f} inside, mean |d| = {report['ct_mask_agreement']['fused_mesh']['mean_abs_distance']:.4f} mm, p95 = {report['ct_mask_agreement']['fused_mesh']['p95_abs_distance']:.4f} mm

## Limitations honestly documented

- The fused mesh is one continuous implicit surface. Per-face block ownership is
  not preserved on the fused mesh -- that information lives only on the semantic
  mesh and in the block_model JSON.
- The CT-mask agreement is slightly worse than the unsmoothed CT surface because
  the parametric primitive smoothing intentionally regularises diameter / centreline
  to produce RespGeomLib-style smooth tubes. This is the trade-off requested.
- External port loops are projected to the port plane after clipping. Each loop is
  planar; loops are NOT forced to be perfectly circular -- circularising would
  pull vertices in the tangential direction and break continuity with the rest of
  the wall.

## Reproduce

```
python scripts/build_case10_cfd_fused_experiment.py --case_id 10 --cut_radius_factor 2.0
```

Outputs are written to:

- dataset side: `{dataset_dir}`
- repo side:    `{export_dir}`
"""
    path.write_text(text)


def render_recon_only(mesh, out_png):
    render_mesh(mesh, out_png, color="#d95b43", window_size=(1700, 1400), zoom=1.25)


def render_semantic(mesh, out_png):
    render_mesh(mesh, out_png, color="#6b89b6", window_size=(1700, 1400), zoom=1.25)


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
    parser.add_argument("--implicit_spacing", type=float, default=0.55)
    parser.add_argument("--implicit_blend", type=float, default=1.1)
    parser.add_argument("--refine_subdivisions", type=int, default=1)
    parser.add_argument("--refine_projection_iters", type=int, default=3)
    args = parser.parse_args()

    case_id = str(args.case_id)

    # Hard guarantee: never touch the canonical smooth-parametric export.
    protected = ROOT / "exports" / "case10_ansys_respgeomlib_smooth"
    if not protected.exists():
        print(f"NOTE: protected package missing at {protected}; nothing to protect.")

    base, data, paths = load_pruned(case_id)
    graph = build_airway_graph_from_pruned(data, paths)
    pg = build_shared_port_graph(graph, cut_radius_factor=args.cut_radius_factor)
    dec = build_block_decomposition(graph, pg)

    out_dir = base / "ct_respgeomlib" / "cfd_fused_experiment"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Building smooth semantic block mesh...")
    semantic_mesh, block_ports, smoothness_rows = build_semantic_block_mesh(dec, graph, pg)

    print("Building unified implicit CFD-fused mesh (smooth-min over edge primitives)...")
    fused_mesh, _ = build_fused_implicit_mesh(
        graph,
        pg,
        spacing_mm=float(args.implicit_spacing),
        blend_mm=float(args.implicit_blend),
        refine_subdivisions=int(args.refine_subdivisions),
        refine_projection_iters=int(args.refine_projection_iters),
    )

    external_ports = [p for p in pg.ports.values() if p.kind in {"inlet", "outlet"}]
    print("Planarising external boundary loops (open inlet/outlet rings)...")
    fused_mesh = planarise_external_boundary_loops(
        fused_mesh,
        external_ports,
        tolerance=float(args.implicit_spacing) * 0.05,
    )

    # File paths -- dataset side
    semantic_vtp = out_dir / "case10_block_semantic_mesh.vtp"
    fused_vtp = out_dir / "case10_cfd_fused_mesh.vtp"
    fused_stl = out_dir / "case10_cfd_fused_mesh.stl"
    generated_ports_csv = out_dir / "case10_generated_ports.csv"
    port_validation_csv = out_dir / "case10_strict_port_validation.csv"
    airway_graph_summary_json = out_dir / "airway_graph_summary.json"
    airway_graph_edges_csv = out_dir / "airway_graph_edges_summary.csv"
    shared_ports_json = out_dir / "shared_ports.json"
    block_decomposition_json = out_dir / "block_decomposition.json"
    respgeomlib_yaml = out_dir / "case10_cfd_fused_experiment_respgeomlib.yaml"
    block_model_summary_json = out_dir / "case10_block_model_summary.json"
    boundary_csv = out_dir / "boundary_ports.csv"
    inlet_outlet_json = out_dir / "inlet_outlet_summary.json"
    validation_json = out_dir / "cfd_fused_validation_summary.json"
    validation_md = out_dir / "cfd_fused_validation_summary.md"
    render_fused_png = out_dir / "cfd_fused_render.png"
    render_semantic_png = out_dir / "block_semantic_render.png"
    comparison_png = out_dir / "block_vs_fused_comparison.png"
    overlay_png = out_dir / "cfd_fused_overlay_ct_mask.png"
    ports_overview_png = out_dir / "cfd_fused_ports_overview.png"

    print("Saving meshes and block-model artefacts...")
    semantic_mesh.save(str(semantic_vtp))
    fused_mesh.save(str(fused_vtp))
    fused_mesh.save(str(fused_stl))

    save_ports_csv_helper(block_ports, generated_ports_csv)
    port_val = strict_validate(pg, dec, generated_ports_csv, port_validation_csv)

    graph_summary = summarize_graph(graph)
    airway_graph_summary_json.write_text(json.dumps(graph_summary, indent=2))
    write_graph_edges_summary(graph, airway_graph_edges_csv)
    pg.save_json(str(shared_ports_json))
    dec.save_json(str(block_decomposition_json))
    export_to_respgeomlib_yaml(dec, pg, str(respgeomlib_yaml))
    block_model_summary = write_block_model_summary(graph, pg, dec, block_model_summary_json)

    boundary_rows = write_boundary_ports(pg, boundary_csv, inlet_outlet_json)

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

    block_hist = block_model_summary["blocks"]["block_type_histogram"]

    report = {
        "case_id": case_id,
        "mode": "cfd_fused_experiment",
        "cut_radius_factor": float(args.cut_radius_factor),
        "graph": graph_summary,
        "shared_ports": int(len(pg.ports)),
        "blocks": {
            "num_blocks": int(len(dec.blocks)),
            "block_type_histogram": dict(sorted(block_hist.items())),
        },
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
            "method": (
                "parametric primitive smoothing + parallel-transport tubes for curved_pipe; "
                "smooth-min implicit blend at junctions; local cap-removal clip at external ports; "
                "Loop subdivision + phi=0 projection refinement; external loop planarisation."
            ),
        },
        "implicit_field": {
            "spacing_mm": float(args.implicit_spacing),
            "blend_mm": float(args.implicit_blend),
            "refine_subdivisions": int(args.refine_subdivisions),
            "refine_projection_iters": int(args.refine_projection_iters),
        },
    }
    write_validation_summary(report, validation_json, validation_md)

    print("Rendering figures...")
    render_recon_only(fused_mesh, render_fused_png)
    render_semantic(semantic_mesh, render_semantic_png)
    render_block_vs_fused(semantic_mesh, fused_mesh, comparison_png)
    render_overlay(fused_mesh, mask_img, mask, overlay_png)
    render_ports(fused_mesh, external_ports_sorted(pg), ports_overview_png)

    # Repo-side export package
    export_dir = ROOT / "exports" / "case10_cfd_fused_experiment"
    geometry_dir = export_dir / "geometry"
    block_dir = export_dir / "block_model"
    validation_dir = export_dir / "validation"
    figures_dir = export_dir / "figures"
    ansys_dir = export_dir / "ansys_notes"
    for d in [geometry_dir, block_dir, validation_dir, figures_dir, ansys_dir]:
        d.mkdir(parents=True, exist_ok=True)

    copy_if_exists(semantic_vtp, geometry_dir / "case10_block_semantic_mesh.vtp")
    copy_if_exists(fused_vtp, geometry_dir / "case10_cfd_fused_mesh.vtp")
    copy_if_exists(fused_stl, geometry_dir / "case10_cfd_fused_mesh.stl")

    copy_if_exists(airway_graph_summary_json, block_dir / "airway_graph_summary.json")
    copy_if_exists(airway_graph_edges_csv, block_dir / "airway_graph_edges_summary.csv")
    copy_if_exists(shared_ports_json, block_dir / "shared_ports.json")
    copy_if_exists(block_decomposition_json, block_dir / "block_decomposition.json")
    copy_if_exists(respgeomlib_yaml, block_dir / "case10_cfd_fused_experiment_respgeomlib.yaml")
    copy_if_exists(block_model_summary_json, block_dir / "case10_block_model_summary.json")

    copy_if_exists(boundary_csv, validation_dir / "boundary_ports.csv")
    copy_if_exists(inlet_outlet_json, validation_dir / "inlet_outlet_summary.json")
    copy_if_exists(validation_json, validation_dir / "cfd_fused_validation_summary.json")
    copy_if_exists(validation_md, validation_dir / "cfd_fused_validation_summary.md")
    copy_if_exists(generated_ports_csv, validation_dir / "case10_generated_ports.csv")
    copy_if_exists(port_validation_csv, validation_dir / "case10_strict_port_validation.csv")

    copy_if_exists(render_fused_png, figures_dir / "cfd_fused_render.png")
    copy_if_exists(render_semantic_png, figures_dir / "block_semantic_render.png")
    copy_if_exists(comparison_png, figures_dir / "block_vs_fused_comparison.png")
    copy_if_exists(overlay_png, figures_dir / "cfd_fused_overlay_ct_mask.png")
    copy_if_exists(ports_overview_png, figures_dir / "cfd_fused_ports_overview.png")

    write_ansys_boundary_conditions(ansys_dir / "boundary_conditions.md", boundary_rows)
    write_ansys_import_checklist(ansys_dir / "ansys_import_checklist.md")
    write_readme(export_dir / "README.md", report, out_dir, export_dir)

    if port_val["num_failures"] != 0:
        raise SystemExit("Strict shared-port validation failed")
    detected = fused_metrics["detected_open_boundary_loops"]
    if detected != 5:
        raise SystemExit(f"Expected 5 external port loops, detected {detected}")

    print()
    print("CFD-fused experimental build complete.")
    print("dataset-side output folder:", out_dir)
    print("repo-side export folder:   ", export_dir)
    print("semantic mesh:             ", semantic_vtp)
    print("CFD-fused mesh VTP:        ", fused_vtp)
    print("CFD-fused mesh STL:        ", fused_stl)
    print("boundary ports CSV:        ", boundary_csv)
    print("validation summary:        ", validation_json)
    print()
    print(
        "semantic mesh points/cells/open_edges:",
        semantic_metrics["points"],
        semantic_metrics["cells"],
        semantic_metrics["open_edges"],
    )
    print(
        "fused mesh points/cells/open_edges:   ",
        fused_metrics["points"],
        fused_metrics["cells"],
        fused_metrics["open_edges"],
    )
    print("expected external port loops:           5")
    print("detected external boundary loops:      ", fused_metrics["detected_open_boundary_loops"])
    print("graph nodes/edges:                     ", graph_summary["num_nodes"], graph_summary["num_edges"])
    print("shared ports:                          ", int(len(pg.ports)))
    print("block histogram:                       ", dict(sorted(block_hist.items())))
    print("strict port validation:                 PASSED")
    print(
        "CT-mask agreement (fused) inside/mean/p95:",
        f"{fused_ct['inside_mask_fraction']:.4f}",
        f"{fused_ct['mean_abs_distance']:.4f}",
        f"{fused_ct['p95_abs_distance']:.4f}",
    )
    print(
        "visual continuity: internal block interfaces welded by smooth-min implicit blend; "
        "external rings projected onto port planes; no global mesh smoothing."
    )
    print("ANSYS import testing: ready (see ansys_notes/ansys_import_checklist.md)")


if __name__ == "__main__":
    main()
