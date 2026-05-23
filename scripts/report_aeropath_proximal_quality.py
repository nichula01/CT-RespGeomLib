from pathlib import Path
import argparse
import csv
import json
from collections import defaultdict

import numpy as np
import pyvista as pv
import SimpleITK as sitk
from scipy import ndimage, interpolate


def load_csv_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def physical_to_continuous_zyx(points_xyz, img):
    spacing = np.asarray(img.GetSpacing(), dtype=float)
    origin = np.asarray(img.GetOrigin(), dtype=float)
    direction = np.asarray(img.GetDirection(), dtype=float).reshape(3, 3)

    rel = (points_xyz - origin[None, :])
    index_xyz = (np.linalg.inv(direction) @ rel.T).T / spacing[None, :]

    # scipy arrays are z,y,x
    return np.vstack([index_xyz[:, 2], index_xyz[:, 1], index_xyz[:, 0]])


def sample_volume(vol_zyx, coords_zyx, default_value=1e6):
    return ndimage.map_coordinates(
        vol_zyx.astype(float),
        coords_zyx,
        order=1,
        mode="constant",
        cval=default_value,
    )


def summarize_port_validation(csv_path):
    rows = load_csv_rows(csv_path)
    errors = np.array([float(r["position_error"]) for r in rows], dtype=float)

    return {
        "num_port_occurrences": int(len(rows)),
        "mean_port_position_error_mm": float(errors.mean()) if len(errors) else 0.0,
        "max_port_position_error_mm": float(errors.max()) if len(errors) else 0.0,
    }


def summarize_blocks(block_json):
    data = json.loads(Path(block_json).read_text())
    hist = defaultdict(int)

    for b in data["blocks"].values():
        hist[b["block_type"]] += 1

    return {
        "num_blocks": int(data["num_blocks"]),
        "block_type_histogram": dict(sorted(hist.items())),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case_id", default="10")
    args = parser.parse_args()

    case_id = str(args.case_id)

    case_root = Path("/datasets/CT_RespGeomLib/raw/AeroPath/data") / case_id
    mask_path = case_root / f"{case_id}_CT_HR_label_airways.nii.gz"

    proc_root = Path("/datasets/CT_RespGeomLib/processed/AeroPath") / f"case_{case_id}" / "centerline_graph"
    smoke_dir = proc_root / "ct_respgeomlib" / "proximal_world_smoke"

    mesh_path = smoke_dir / f"aeropath_case_{case_id}_proximal_world_mesh.vtp"
    port_validation_csv = smoke_dir / f"aeropath_case_{case_id}_world_strict_port_validation.csv"
    block_json = proc_root / "ct_respgeomlib" / "block_decomposition.json"
    graph_json = proc_root / "ct_respgeomlib" / "airway_graph_summary.json"

    out_json = smoke_dir / f"aeropath_case_{case_id}_quality_report.json"
    out_md = smoke_dir / f"aeropath_case_{case_id}_quality_report.md"

    print("Loading mesh:", mesh_path)
    mesh = pv.read(str(mesh_path))

    print("Loading airway mask:", mask_path)
    img = sitk.ReadImage(str(mask_path))
    mask = sitk.GetArrayFromImage(img) > 0
    spacing_zyx = img.GetSpacing()[::-1]

    print("Computing mask distance maps...")
    outside_dist = ndimage.distance_transform_edt(~mask, sampling=spacing_zyx)
    inside_dist = ndimage.distance_transform_edt(mask, sampling=spacing_zyx)

    pts = np.asarray(mesh.points, dtype=float)
    coords_zyx = physical_to_continuous_zyx(pts, img)

    mask_sample = sample_volume(mask.astype(float), coords_zyx, default_value=0.0)
    outside_sample = sample_volume(outside_dist, coords_zyx, default_value=1e6)
    inside_sample = sample_volume(inside_dist, coords_zyx, default_value=1e6)

    inside_vertex = mask_sample >= 0.5
    signed_dist = np.where(inside_vertex, -inside_sample, outside_sample)
    abs_surface_dist = np.abs(signed_dist)

    graph_summary = json.loads(Path(graph_json).read_text())
    block_summary = summarize_blocks(block_json)
    port_summary = summarize_port_validation(port_validation_csv)

    # Mesh open edges: open ports are expected. This is not necessarily a failure.
    try:
        n_open_edges = int(mesh.n_open_edges)
    except Exception:
        n_open_edges = None

    report = {
        "case_id": case_id,
        "mesh": {
            "points": int(mesh.n_points),
            "cells": int(mesh.n_cells),
            "open_edges": n_open_edges,
            "bounds": [float(x) for x in mesh.bounds],
        },
        "graph": graph_summary,
        "blocks": block_summary,
        "shared_port_validation": port_summary,
        "ct_mask_surface_distance_mm": {
            "mesh_vertices": int(len(pts)),
            "inside_mask_fraction": float(np.mean(inside_vertex)),
            "mean_abs_distance": float(np.mean(abs_surface_dist)),
            "median_abs_distance": float(np.median(abs_surface_dist)),
            "p90_abs_distance": float(np.percentile(abs_surface_dist, 90)),
            "p95_abs_distance": float(np.percentile(abs_surface_dist, 95)),
            "max_abs_distance": float(np.max(abs_surface_dist)),
        },
    }

    out_json.write_text(json.dumps(report, indent=2))

    md = []
    md.append(f"# AeroPath Case {case_id} CT-RespGeomLib Proximal Reconstruction Report\n")
    md.append("## Mesh\n")
    md.append(f"- Points: {report['mesh']['points']}\n")
    md.append(f"- Cells: {report['mesh']['cells']}\n")
    md.append(f"- Open edges: {report['mesh']['open_edges']}  \n")
    md.append("  Note: open edges are expected at inlet/outlet ports.\n")

    md.append("\n## Graph and Blocks\n")
    md.append(f"- Nodes: {graph_summary['num_nodes']}\n")
    md.append(f"- Edges: {graph_summary['num_edges']}\n")
    md.append(f"- Roots: {graph_summary['num_roots']}\n")
    md.append(f"- Outlets: {graph_summary['num_outlets']}\n")
    md.append(f"- Branch nodes: {graph_summary['num_branch_nodes']}\n")
    md.append(f"- Blocks: {block_summary['num_blocks']}\n")
    md.append(f"- Block histogram: `{block_summary['block_type_histogram']}`\n")

    md.append("\n## Shared-Port Validation\n")
    md.append(f"- Checked port occurrences: {port_summary['num_port_occurrences']}\n")
    md.append(f"- Mean position error: {port_summary['mean_port_position_error_mm']:.6e} mm\n")
    md.append(f"- Max position error: {port_summary['max_port_position_error_mm']:.6e} mm\n")

    d = report["ct_mask_surface_distance_mm"]
    md.append("\n## Mesh-to-CT-Mask Boundary Distance\n")
    md.append(f"- Inside-mask vertex fraction: {d['inside_mask_fraction']:.4f}\n")
    md.append(f"- Mean absolute distance: {d['mean_abs_distance']:.4f} mm\n")
    md.append(f"- Median absolute distance: {d['median_abs_distance']:.4f} mm\n")
    md.append(f"- 90th percentile absolute distance: {d['p90_abs_distance']:.4f} mm\n")
    md.append(f"- 95th percentile absolute distance: {d['p95_abs_distance']:.4f} mm\n")
    md.append(f"- Max absolute distance: {d['max_abs_distance']:.4f} mm\n")

    out_md.write_text("".join(md))

    print()
    print("Saved:")
    print(" ", out_json)
    print(" ", out_md)

    print()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
