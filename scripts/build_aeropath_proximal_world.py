from pathlib import Path
import argparse
import csv
import numpy as np
import pyvista as pv

from scripts.convert_aeropath_pruned_to_airway_graph import load_pruned, build_airway_graph_from_pruned
from ct_respgeomlib.graph.shared_ports import build_shared_port_graph
from ct_respgeomlib.decompose.block_decomposition import build_block_decomposition
from ct_respgeomlib.export.respgeomlib_yaml import block_output_port_index, sanitize_id

from segments import build_curved_pipe_segment, build_pipe_segment, build_y2_segment
from frames import Frame, unit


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


def transform_segment(seg, frame):
    pts = np.asarray(seg.points, dtype=float) @ frame.R.T + frame.origin

    ports = []
    for p in seg.ports:
        pos = np.asarray(p.position, dtype=float).reshape(1, 3) @ frame.R.T + frame.origin
        direction = frame.R @ np.asarray(p.direction, dtype=float).reshape(3)
        ports.append({
            "position": pos.reshape(3),
            "direction": direction.reshape(3),
        })

    return pts, np.asarray(seg.faces, dtype=int), ports


def direction_to_theta_phi(direction_world, R):
    d = unit(direction_world)
    d_local = R.T @ d
    d_local = unit(d_local)

    theta = np.degrees(np.arccos(np.clip(d_local[2], -1.0, 1.0)))
    phi = np.degrees(np.arctan2(d_local[1], d_local[0]))

    return float(theta), float(phi)


def build_block_world(block, pg):
    if block.block_type == "curved_pipe":
        pts = np.asarray(block.params["centerline_xyz"], dtype=float)
        radii = np.asarray(block.params["radii"], dtype=float)

        p0 = pg.ports[block.input_ports[0]]
        p1 = pg.ports[block.output_ports[0]]

        pts[0] = np.asarray(p0.xyz, dtype=float)
        pts[-1] = np.asarray(p1.xyz, dtype=float)
        radii[0] = float(p0.radius)
        radii[-1] = float(p1.radius)

        # Use shared-port normals for exact interface-frame consistency.
        # Segment port 0 direction = start_dir.
        # Segment port 1 direction = -end_dir, so end_dir must be -output_normal.
        start_dir = np.asarray(p0.normal, dtype=float)
        end_dir = -np.asarray(p1.normal, dtype=float)

        seg = build_curved_pipe_segment(
            centerline=pts,
            radii=radii,
            n_theta=64,
            start_dir=start_dir,
            end_dir=end_dir,
        )

        return np.asarray(seg.points), np.asarray(seg.faces), [
            {"position": np.asarray(p.position).reshape(3), "direction": np.asarray(p.direction).reshape(3)}
            for p in seg.ports
        ]

    if block.block_type == "straight_pipe":
        p0 = pg.ports[block.input_ports[0]]
        p1 = pg.ports[block.output_ports[0]]

        v = np.asarray(p1.xyz, dtype=float) - np.asarray(p0.xyz, dtype=float)
        L = float(np.linalg.norm(v))

        seg = build_pipe_segment(
            length=L,
            d_in=float(2.0 * p0.radius),
            d_out=float(2.0 * p1.radius),
        )

        frame = frame_from_z(p0.xyz, v)
        return transform_segment(seg, frame)

    if block.block_type == "Y2":
        parent = pg.ports[block.input_ports[0]]
        child1 = pg.ports[block.output_ports[0]]
        child2 = pg.ports[block.output_ports[1]]

        center = np.asarray(block.params["junction_center_xyz"], dtype=float)
        p_parent = np.asarray(parent.xyz, dtype=float)

        trunk_vec = center - p_parent
        Ltrunk = float(np.linalg.norm(trunk_vec))
        frame = frame_from_z(p_parent, trunk_vec)

        c1_vec = np.asarray(child1.xyz, dtype=float) - center
        c2_vec = np.asarray(child2.xyz, dtype=float) - center

        L1 = float(np.linalg.norm(c1_vec))
        L2 = float(np.linalg.norm(c2_vec))

        theta1, phi1 = direction_to_theta_phi(c1_vec, frame.R)
        theta2, phi2 = direction_to_theta_phi(c2_vec, frame.R)

        seg = build_y2_segment(
            length_trunk=Ltrunk,
            length_child1=L1,
            length_child2=L2,
            d_trunk=float(2.0 * parent.radius),
            d_child1=float(2.0 * child1.radius),
            d_child2=float(2.0 * child2.radius),
            theta1_deg=theta1,
            phi1_deg=phi1,
            theta2_deg=theta2,
            phi2_deg=phi2,
            blend_length=0.0,
        )

        return transform_segment(seg, frame)

    raise ValueError(f"Unsupported block type: {block.block_type}")


def save_ports_csv(block_ports, out_csv):
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["segment_id", "port_index", "x", "y", "z", "nx", "ny", "nz"])

        for seg_id, ports in block_ports.items():
            for i, p in enumerate(ports):
                pos = np.asarray(p["position"], dtype=float).reshape(3)
                direction = np.asarray(p["direction"], dtype=float).reshape(3)
                writer.writerow([
                    seg_id,
                    i,
                    float(pos[0]), float(pos[1]), float(pos[2]),
                    float(direction[0]), float(direction[1]), float(direction[2]),
                ])


def load_generated_ports(path):
    ports = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            ports[(r["segment_id"], int(r["port_index"]))] = {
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
    dots = []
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
            dots.append(dot)
            if dot > -0.95:
                failures.append(f"Interface normals not opposite for {pid}: dot={dot}")

    with open(out_csv, "w", newline="") as f:
        fieldnames = ["shared_port_id", "shared_kind", "segment_id", "port_index", "role", "position_error"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return {
        "num_expected_shared_ports": len(expected),
        "num_checked_occurrences": len(rows),
        "mean_position_error": float(np.mean(errors)) if errors else 0.0,
        "max_position_error": float(np.max(errors)) if errors else 0.0,
        "mean_interface_dot": float(np.mean(dots)) if dots else None,
        "max_interface_dot": float(np.max(dots)) if dots else None,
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

    out_dir = base / "ct_respgeomlib" / "proximal_world_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_points = []
    all_faces = []
    block_ports = {}
    offset = 0

    for bid, block in dec.blocks.items():
        seg_id = sanitize_id(bid)
        pts, faces, ports = build_block_world(block, pg)

        all_points.append(pts)
        all_faces.append(faces + offset)
        block_ports[seg_id] = ports
        offset += pts.shape[0]

    points = np.vstack(all_points)
    faces = np.vstack(all_faces)

    faces_flat = np.hstack([np.full((faces.shape[0], 1), 3, dtype=int), faces]).ravel()
    mesh = pv.PolyData(points, faces_flat)
    mesh.clean(inplace=True)

    out_vtp = out_dir / f"aeropath_case_{case_id}_proximal_world_mesh.vtp"
    out_stl = out_dir / f"aeropath_case_{case_id}_proximal_world_mesh.stl"
    out_ports = out_dir / f"aeropath_case_{case_id}_world_generated_ports.csv"
    out_validation = out_dir / f"aeropath_case_{case_id}_world_strict_port_validation.csv"

    mesh.save(str(out_vtp))
    mesh.save(str(out_stl))
    save_ports_csv(block_ports, out_ports)

    val = strict_validate(pg, dec, out_ports, out_validation)

    hist = {}
    for b in dec.blocks.values():
        hist[b.block_type] = hist.get(b.block_type, 0) + 1

    print("AeroPath proximal CT-world smoke test")
    print("=" * 60)
    print("case_id:", case_id)
    print("nodes:", len(g.nodes))
    print("edges:", len(g.edges))
    print("shared_ports:", len(pg.ports))
    print("blocks:", len(dec.blocks))
    print("block_hist:", hist)
    print("mesh_points:", mesh.n_points)
    print("mesh_cells:", mesh.n_cells)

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
    print(" ", out_vtp)
    print(" ", out_stl)
    print(" ", out_ports)
    print(" ", out_validation)
    print()
    print("VALIDATION PASSED")


if __name__ == "__main__":
    main()
