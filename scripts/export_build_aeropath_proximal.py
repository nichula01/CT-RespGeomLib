from pathlib import Path
import argparse
import csv
import sys
import numpy as np
import pyvista as pv

sys.path.append(str(Path(__file__).resolve().parent))

from convert_aeropath_pruned_to_airway_graph import load_pruned, build_airway_graph_from_pruned
from ct_respgeomlib.graph.shared_ports import build_shared_port_graph
from ct_respgeomlib.decompose.block_decomposition import build_block_decomposition
from ct_respgeomlib.export.respgeomlib_yaml import (
    export_to_respgeomlib_yaml,
    find_root_block,
    block_output_port_index,
    sanitize_id,
)
from tree_builder import load_specs_from_yaml, build_tree, merge_built_segments


def unit(v, eps=1e-12):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < eps:
        raise ValueError("Cannot normalize near-zero vector")
    return v / n


def save_generated_ports_csv(built, out_csv):
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["segment_id", "port_index", "x", "y", "z", "nx", "ny", "nz"])

        for seg_id, seg in built.items():
            for i, p in enumerate(seg.ports_world):
                pos = np.asarray(p.position, dtype=float).reshape(3)
                direction = np.asarray(p.direction, dtype=float).reshape(3)
                writer.writerow([
                    seg_id, i,
                    float(pos[0]), float(pos[1]), float(pos[2]),
                    float(direction[0]), float(direction[1]), float(direction[2]),
                ])


def load_generated_ports(path):
    ports = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            key = (r["segment_id"], int(r["port_index"]))
            ports[key] = {
                "xyz": np.array([float(r["x"]), float(r["y"]), float(r["z"])]),
                "normal": np.array([float(r["nx"]), float(r["ny"]), float(r["nz"])]),
            }
    return ports


def strict_validate(pg, dec, generated_csv, out_csv):
    generated = load_generated_ports(generated_csv)

    expected = {}
    for block in dec.blocks.values():
        seg_id = sanitize_id(block.id)

        for pid in block.input_ports:
            expected.setdefault(pid, []).append((seg_id, 0, "input"))

        for pid in block.output_ports:
            idx = block_output_port_index(block, pid)
            expected.setdefault(pid, []).append((seg_id, idx, "output"))

    rows = []
    errors = []
    interface_dots = []
    failures = []

    for pid, occurrences in expected.items():
        target = pg.ports[pid]
        target_xyz = np.asarray(target.xyz, dtype=float)

        normals = []

        for seg_id, port_index, role in occurrences:
            key = (seg_id, port_index)
            if key not in generated:
                failures.append(f"Missing generated port {key} for {pid}")
                continue

            gen = generated[key]
            err = float(np.linalg.norm(gen["xyz"] - target_xyz))
            errors.append(err)
            normals.append(unit(gen["normal"]))

            rows.append({
                "shared_port_id": pid,
                "shared_kind": target.kind,
                "segment_id": seg_id,
                "port_index": port_index,
                "role": role,
                "position_error": err,
            })

            if err > 1e-4:
                failures.append(f"Position error too high for {pid} at {key}: {err}")

        if len(normals) == 2:
            dot = float(np.dot(normals[0], normals[1]))
            interface_dots.append(dot)
            if dot > -0.95:
                failures.append(f"Interface normals not opposite for {pid}: dot={dot}")

    with open(out_csv, "w", newline="") as f:
        fieldnames = [
            "shared_port_id", "shared_kind", "segment_id",
            "port_index", "role", "position_error"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return {
        "num_expected_shared_ports": len(expected),
        "num_checked_occurrences": len(rows),
        "mean_position_error": float(np.mean(errors)) if errors else 0.0,
        "max_position_error": float(np.max(errors)) if errors else 0.0,
        "mean_interface_dot": float(np.mean(interface_dots)) if interface_dots else None,
        "max_interface_dot": float(np.max(interface_dots)) if interface_dots else None,
        "num_failures": len(failures),
        "failures": failures[:20],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case_id", default="10")
    parser.add_argument("--cut_radius_factor", type=float, default=2.0)
    args = parser.parse_args()

    case_id = str(args.case_id)

    base, data, paths = load_pruned(case_id)
    g = build_airway_graph_from_pruned(data, paths)
    pg = build_shared_port_graph(g, cut_radius_factor=args.cut_radius_factor)
    dec = build_block_decomposition(g, pg)

    out_dir = base / "ct_respgeomlib" / "proximal_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_yaml = out_dir / f"aeropath_case_{case_id}_proximal_respgeomlib.yaml"
    export_to_respgeomlib_yaml(dec, pg, str(out_yaml))

    root_block = find_root_block(dec, pg)
    root_input = pg.ports[root_block.input_ports[0]].xyz
    root_output = pg.ports[root_block.output_ports[0]].xyz

    root_origin = np.asarray(root_input, dtype=float)
    root_z_world = unit(np.asarray(root_output, dtype=float) - root_origin)

    specs = load_specs_from_yaml(str(out_yaml))
    built = build_tree(specs, root_origin=root_origin, root_z_world=root_z_world)
    points, faces = merge_built_segments(built)

    faces_flat = np.hstack([np.full((faces.shape[0], 1), 3, dtype=int), faces]).ravel()
    mesh = pv.PolyData(points, faces_flat)
    mesh.clean(inplace=True)

    out_vtp = out_dir / f"aeropath_case_{case_id}_proximal_mesh.vtp"
    out_stl = out_dir / f"aeropath_case_{case_id}_proximal_mesh.stl"
    out_ports = out_dir / f"aeropath_case_{case_id}_generated_ports.csv"
    out_validation = out_dir / f"aeropath_case_{case_id}_strict_port_validation.csv"

    mesh.save(str(out_vtp))
    mesh.save(str(out_stl))
    save_generated_ports_csv(built, out_ports)

    val = strict_validate(pg, dec, out_ports, out_validation)

    print("AeroPath proximal CT-RespGeomLib smoke test")
    print("=" * 60)
    print("case_id:", case_id)
    print("nodes:", len(g.nodes))
    print("edges:", len(g.edges))
    print("shared_ports:", len(pg.ports))
    print("blocks:", len(dec.blocks))

    hist = {}
    for b in dec.blocks.values():
        hist[b.block_type] = hist.get(b.block_type, 0) + 1
    print("block_hist:", hist)

    print("mesh_points:", mesh.n_points)
    print("mesh_cells:", mesh.n_cells)
    print("root_origin:", root_origin.tolist())
    print("root_z_world:", root_z_world.tolist())

    print()
    print("Validation:")
    for k, v in val.items():
        if k != "failures":
            print(" ", k, ":", v)

    if val["failures"]:
        print("First failures:")
        for f in val["failures"]:
            print(" -", f)
        raise SystemExit(1)

    print()
    print("Saved:")
    print(" ", out_yaml)
    print(" ", out_vtp)
    print(" ", out_stl)
    print(" ", out_ports)
    print(" ", out_validation)
    print()
    print("VALIDATION PASSED")


if __name__ == "__main__":
    main()
