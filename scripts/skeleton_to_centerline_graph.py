from pathlib import Path
import argparse
import json
import csv
from collections import defaultdict, deque

import numpy as np
import SimpleITK as sitk
from scipy import ndimage


NEIGHBORS_26 = [
    (dz, dy, dx)
    for dz in [-1, 0, 1]
    for dy in [-1, 0, 1]
    for dx in [-1, 0, 1]
    if not (dz == 0 and dy == 0 and dx == 0)
]


def unit(v, eps=1e-12):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < eps:
        return v
    return v / n


def load_npz(case_id):
    path = Path("/datasets/CT_RespGeomLib/processed/AeroPath") / f"case_{case_id}" / "airway_skeleton_raw.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    return np.load(path)


def coords_to_set(coords):
    return {tuple(map(int, c)) for c in coords.tolist()}


def compute_degree_map(coord_set):
    deg = {}
    for c in coord_set:
        z, y, x = c
        d = 0
        for dz, dy, dx in NEIGHBORS_26:
            if (z + dz, y + dy, x + dx) in coord_set:
                d += 1
        deg[c] = d
    return deg


def connected_components_on_subset(subset, coord_set):
    """
    Connected components using 26-neighbor connectivity restricted to subset.
    """
    subset = set(subset)
    visited = set()
    comps = []

    for start in sorted(subset):
        if start in visited:
            continue

        q = deque([start])
        visited.add(start)
        comp = []

        while q:
            c = q.popleft()
            comp.append(c)
            z, y, x = c

            for dz, dy, dx in NEIGHBORS_26:
                nb = (z + dz, y + dy, x + dx)
                if nb in subset and nb not in visited:
                    visited.add(nb)
                    q.append(nb)

        comps.append(comp)

    return comps


def voxel_to_xyz_mm(crop_coord_zyx, crop_start_zyx, spacing_xyz, origin_xyz, direction):
    """
    Convert crop-local z,y,x voxel coord into physical-ish world xyz using ITK geometry.

    This uses index = global x,y,z and applies origin + direction @ (index * spacing).
    """
    z, y, x = map(float, crop_coord_zyx)
    z0, y0, x0 = map(float, crop_start_zyx)

    index_xyz = np.array([x + x0, y + y0, z + z0], dtype=float)
    spacing_xyz = np.array(spacing_xyz, dtype=float)
    origin_xyz = np.array(origin_xyz, dtype=float)
    D = np.array(direction, dtype=float).reshape(3, 3)

    return origin_xyz + D @ (index_xyz * spacing_xyz)


def path_length_mm(path_coords, crop_start_zyx, spacing_xyz, origin_xyz, direction):
    if len(path_coords) < 2:
        return 0.0
    xyz = np.array([
        voxel_to_xyz_mm(c, crop_start_zyx, spacing_xyz, origin_xyz, direction)
        for c in path_coords
    ])
    return float(np.sum(np.linalg.norm(np.diff(xyz, axis=0), axis=1)))


def trace_edges(coord_set, deg, critical_to_node):
    """
    Trace graph edges from node clusters through degree-2 skeleton chains.

    critical_to_node maps critical voxels to node_id.
    """
    edges = []
    visited_half_edges = set()

    # Start from every critical voxel and every neighbor
    for c, src_node in sorted(critical_to_node.items()):
        z, y, x = c

        for dz, dy, dx in NEIGHBORS_26:
            nb = (z + dz, y + dy, x + dx)
            if nb not in coord_set:
                continue

            half = (c, nb)
            if half in visited_half_edges:
                continue

            # Case 1: neighbor is another critical node voxel
            if nb in critical_to_node:
                dst_node = critical_to_node[nb]
                if dst_node == src_node:
                    visited_half_edges.add((c, nb))
                    visited_half_edges.add((nb, c))
                    continue

                key = tuple(sorted([src_node, dst_node]))
                # Direct adjacency between two node clusters.
                edges.append({
                    "src": src_node,
                    "dst": dst_node,
                    "path": [c, nb],
                    "kind": "direct_node_adjacency",
                })
                visited_half_edges.add((c, nb))
                visited_half_edges.add((nb, c))
                continue

            # Case 2: trace through degree-2 chain
            path = [c, nb]
            prev = c
            cur = nb
            visited_half_edges.add((c, nb))

            while True:
                if cur in critical_to_node:
                    dst_node = critical_to_node[cur]
                    if dst_node != src_node:
                        edges.append({
                            "src": src_node,
                            "dst": dst_node,
                            "path": path.copy(),
                            "kind": "skeleton_chain",
                        })
                    break

                cur_deg = deg.get(cur, 0)

                if cur_deg != 2:
                    # Unexpected non-critical non-chain voxel.
                    # Make it a dangling trace stop.
                    break

                cz, cy, cx = cur
                nbs = []
                for odz, ody, odx in NEIGHBORS_26:
                    q = (cz + odz, cy + ody, cx + odx)
                    if q in coord_set and q != prev:
                        nbs.append(q)

                if len(nbs) == 0:
                    break

                # Prefer critical neighbor if available; otherwise first.
                next_voxel = None
                for q in nbs:
                    if q in critical_to_node:
                        next_voxel = q
                        break
                if next_voxel is None:
                    next_voxel = nbs[0]

                visited_half_edges.add((cur, next_voxel))
                visited_half_edges.add((next_voxel, cur))

                prev, cur = cur, next_voxel
                path.append(cur)

    return edges


def deduplicate_edges(raw_edges):
    """
    Many traces start from multiple voxels inside the same critical cluster.
    Keep the shortest unique node pair edge for now.
    """
    best = {}

    for e in raw_edges:
        a, b = e["src"], e["dst"]
        if a == b:
            continue
        key = tuple(sorted([a, b]))
        L = len(e["path"])
        if key not in best or L < len(best[key]["path"]):
            best[key] = e

    return list(best.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case_id", default="10")
    parser.add_argument("--min_edge_voxels", type=int, default=3)
    args = parser.parse_args()

    case_id = str(args.case_id)
    proc_dir = Path("/datasets/CT_RespGeomLib/processed/AeroPath") / f"case_{case_id}"
    out_dir = proc_dir / "centerline_graph"
    out_dir.mkdir(parents=True, exist_ok=True)

    npz = load_npz(case_id)

    coords_crop = npz["skeleton_coords_crop_zyx"].astype(int)
    radii = npz["skeleton_radius_mm"].astype(float)
    crop_start = npz["crop_start_zyx"].astype(int)
    spacing_xyz = npz["spacing_xyz"].astype(float)

    # Load original image for proper origin/direction.
    img_path = Path("/datasets/CT_RespGeomLib/raw/AeroPath/data") / case_id / f"{case_id}_CT_HR_label_airways.nii.gz"
    img = sitk.ReadImage(str(img_path))
    origin_xyz = np.array(img.GetOrigin(), dtype=float)
    direction = np.array(img.GetDirection(), dtype=float)

    coord_set = coords_to_set(coords_crop)
    radius_by_coord = {
        tuple(map(int, c)): float(r)
        for c, r in zip(coords_crop, radii)
    }

    print("Skeleton voxels:", len(coord_set))

    deg = compute_degree_map(coord_set)

    # Critical voxels become node clusters:
    # endpoints degree 1, branch/junction voxels degree >=3.
    critical = [c for c, d in deg.items() if d != 2]

    endpoint_voxels = [c for c, d in deg.items() if d == 1]
    branch_voxels = [c for c, d in deg.items() if d >= 3]

    print("Endpoint voxels:", len(endpoint_voxels))
    print("Branch voxels:", len(branch_voxels))
    print("Critical voxels:", len(critical))

    comps = connected_components_on_subset(critical, coord_set)

    print("Critical components / graph nodes:", len(comps))

    nodes = {}
    critical_to_node = {}

    for i, comp in enumerate(comps):
        node_id = f"N{i:04d}"
        comp_arr = np.array(comp, dtype=float)
        comp_degrees = np.array([deg[c] for c in comp], dtype=int)
        comp_radii = np.array([radius_by_coord[c] for c in comp], dtype=float)

        mean_coord = comp_arr.mean(axis=0)
        mean_xyz = voxel_to_xyz_mm(mean_coord, crop_start, spacing_xyz, origin_xyz, direction)

        if np.any(comp_degrees >= 3):
            node_type = "junction"
        elif np.any(comp_degrees == 1):
            node_type = "endpoint"
        else:
            node_type = "critical"

        nodes[node_id] = {
            "id": node_id,
            "type": node_type,
            "num_voxels": int(len(comp)),
            "degree_min": int(comp_degrees.min()),
            "degree_max": int(comp_degrees.max()),
            "degree_mean": float(comp_degrees.mean()),
            "coord_crop_zyx_mean": mean_coord.tolist(),
            "xyz_mm": mean_xyz.tolist(),
            "radius_mm_mean": float(comp_radii.mean()),
            "radius_mm_median": float(np.median(comp_radii)),
            "radius_mm_max": float(comp_radii.max()),
        }

        for c in comp:
            critical_to_node[c] = node_id

    raw_edges = trace_edges(coord_set, deg, critical_to_node)
    edges = deduplicate_edges(raw_edges)

    # Remove tiny noisy edges.
    edges = [e for e in edges if len(e["path"]) >= args.min_edge_voxels]

    edge_rows = []
    edge_npz = {}

    for i, e in enumerate(edges):
        edge_id = f"E{i:04d}"
        path = e["path"]
        path_arr = np.array(path, dtype=int)
        path_xyz = np.array([
            voxel_to_xyz_mm(c, crop_start, spacing_xyz, origin_xyz, direction)
            for c in path
        ], dtype=float)
        path_r = np.array([radius_by_coord.get(tuple(c), np.nan) for c in path], dtype=float)

        L = float(np.sum(np.linalg.norm(np.diff(path_xyz, axis=0), axis=1))) if len(path_xyz) > 1 else 0.0

        edge_npz[f"{edge_id}_coords_crop_zyx"] = path_arr.astype(np.int32)
        edge_npz[f"{edge_id}_coords_xyz_mm"] = path_xyz.astype(np.float32)
        edge_npz[f"{edge_id}_radii_mm"] = path_r.astype(np.float32)

        edge_rows.append({
            "id": edge_id,
            "src": e["src"],
            "dst": e["dst"],
            "kind": e["kind"],
            "num_voxels": int(len(path)),
            "length_mm": L,
            "radius_start_mm": float(path_r[0]) if len(path_r) else np.nan,
            "radius_end_mm": float(path_r[-1]) if len(path_r) else np.nan,
            "radius_mean_mm": float(np.nanmean(path_r)) if len(path_r) else np.nan,
            "src_type": nodes[e["src"]]["type"],
            "dst_type": nodes[e["dst"]]["type"],
        })

    graph_json = {
        "case_id": case_id,
        "num_nodes": len(nodes),
        "num_edges": len(edge_rows),
        "num_endpoint_nodes": int(sum(1 for n in nodes.values() if n["type"] == "endpoint")),
        "num_junction_nodes": int(sum(1 for n in nodes.values() if n["type"] == "junction")),
        "spacing_xyz": spacing_xyz.tolist(),
        "origin_xyz": origin_xyz.tolist(),
        "direction": direction.tolist(),
        "crop_start_zyx": crop_start.tolist(),
        "nodes": nodes,
        "edges": edge_rows,
    }

    with open(out_dir / "centerline_graph_raw.json", "w") as f:
        json.dump(graph_json, f, indent=2)

    with open(out_dir / "nodes.csv", "w", newline="") as f:
        fieldnames = [
            "id", "type", "num_voxels", "degree_min", "degree_max", "degree_mean",
            "x_mm", "y_mm", "z_mm", "radius_mm_mean", "radius_mm_median", "radius_mm_max"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for n in nodes.values():
            x, y, z = n["xyz_mm"]
            writer.writerow({
                "id": n["id"],
                "type": n["type"],
                "num_voxels": n["num_voxels"],
                "degree_min": n["degree_min"],
                "degree_max": n["degree_max"],
                "degree_mean": n["degree_mean"],
                "x_mm": x,
                "y_mm": y,
                "z_mm": z,
                "radius_mm_mean": n["radius_mm_mean"],
                "radius_mm_median": n["radius_mm_median"],
                "radius_mm_max": n["radius_mm_max"],
            })

    with open(out_dir / "edges.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(edge_rows[0].keys()) if edge_rows else [
            "id", "src", "dst", "kind", "num_voxels", "length_mm",
            "radius_start_mm", "radius_end_mm", "radius_mean_mm", "src_type", "dst_type"
        ])
        writer.writeheader()
        writer.writerows(edge_rows)

    np.savez_compressed(out_dir / "edge_paths.npz", **edge_npz)

    lengths = np.array([e["length_mm"] for e in edge_rows], dtype=float)

    print()
    print("Compressed raw centerline graph:")
    print(" nodes:", len(nodes))
    print(" edges:", len(edge_rows))
    print(" endpoint nodes:", graph_json["num_endpoint_nodes"])
    print(" junction nodes:", graph_json["num_junction_nodes"])

    if len(lengths):
        print(" edge length mm min/median/max:", float(lengths.min()), float(np.median(lengths)), float(lengths.max()))

    print()
    print("Saved:")
    print(" ", out_dir / "centerline_graph_raw.json")
    print(" ", out_dir / "nodes.csv")
    print(" ", out_dir / "edges.csv")
    print(" ", out_dir / "edge_paths.npz")


if __name__ == "__main__":
    main()
