from pathlib import Path
import argparse
import json
import csv
import heapq
from collections import defaultdict, deque
import numpy as np


def load_graph(case_id):
    root = Path("/datasets/CT_RespGeomLib/processed/AeroPath") / f"case_{case_id}" / "centerline_graph"
    with open(root / "centerline_graph_raw.json") as f:
        data = json.load(f)
    return root, data


def build_adj(data):
    adj = defaultdict(list)
    edge_by_id = {}

    for e in data["edges"]:
        eid = e["id"]
        edge_by_id[eid] = e
        a, b = e["src"], e["dst"]
        L = float(e["length_mm"])
        adj[a].append((b, eid, L))
        adj[b].append((a, eid, L))

    return adj, edge_by_id


def choose_root_node(data):
    """
    Tracheal inlet is usually an endpoint with the largest local airway radius.
    """
    candidates = []
    for nid, n in data["nodes"].items():
        if n["type"] == "endpoint":
            score = (
                float(n.get("radius_mm_max", 0.0)),
                float(n.get("radius_mm_mean", 0.0)),
                float(n["xyz_mm"][2]),
            )
            candidates.append((score, nid, n))

    candidates.sort(reverse=True, key=lambda x: x[0])

    if not candidates:
        raise RuntimeError("No endpoint nodes found")

    return candidates[0][1], candidates[:15]


def shortest_path_tree(data, root_id):
    adj, edge_by_id = build_adj(data)

    dist = {root_id: 0.0}
    parent = {root_id: None}
    parent_edge = {root_id: None}
    pq = [(0.0, root_id)]

    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue

        for v, eid, L in adj[u]:
            nd = d + L
            if v not in dist or nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                parent_edge[v] = eid
                heapq.heappush(pq, (nd, v))

    return dist, parent, parent_edge


def children_from_parent(parent):
    children = defaultdict(list)
    for node, par in parent.items():
        if par is not None:
            children[par].append(node)
    return children


def compute_depths(root_id, children):
    depth = {root_id: 0}
    q = deque([root_id])
    while q:
        u = q.popleft()
        for v in children.get(u, []):
            depth[v] = depth[u] + 1
            q.append(v)
    return depth


def terminal_prune_keep_set(data, root_id, parent, parent_edge, min_terminal_length_mm, min_terminal_radius_mm):
    """
    Iteratively remove terminal branches that are likely tiny spurs.
    Keeps root always.
    """
    nodes = set(parent.keys())
    edge_by_id = {e["id"]: e for e in data["edges"]}

    changed = True
    while changed:
        changed = False
        children = children_from_parent({n: p for n, p in parent.items() if n in nodes})
        leaves = [n for n in nodes if n != root_id and len(children.get(n, [])) == 0]

        remove = []
        for leaf in leaves:
            eid = parent_edge.get(leaf)
            if eid is None:
                continue

            e = edge_by_id[eid]
            L = float(e["length_mm"])
            r_mean = float(e["radius_mean_mm"])

            if L < min_terminal_length_mm or r_mean < min_terminal_radius_mm:
                remove.append(leaf)

        if remove:
            for n in remove:
                nodes.remove(n)
            changed = True

    return nodes


def make_pruned_edges(data, keep_nodes, parent, parent_edge, max_depth):
    edge_by_id = {e["id"]: e for e in data["edges"]}
    children = children_from_parent(parent)
    root_id = [n for n, p in parent.items() if p is None][0]
    depth = compute_depths(root_id, children)

    kept_edges = []
    for n in keep_nodes:
        if n == root_id:
            continue
        if max_depth is not None and depth.get(n, 999999) > max_depth:
            continue
        p = parent.get(n)
        eid = parent_edge.get(n)
        if p in keep_nodes and eid is not None:
            e = dict(edge_by_id[eid])
            e["parent"] = p
            e["child"] = n
            e["rooted_depth_child"] = depth.get(n, None)
            kept_edges.append(e)

    kept_node_ids = {root_id}
    for e in kept_edges:
        kept_node_ids.add(e["parent"])
        kept_node_ids.add(e["child"])

    return kept_node_ids, kept_edges, depth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case_id", default="10")
    parser.add_argument("--max_depth", type=int, default=8)
    parser.add_argument("--min_terminal_length_mm", type=float, default=8.0)
    parser.add_argument("--min_terminal_radius_mm", type=float, default=0.75)
    args = parser.parse_args()

    graph_dir, data = load_graph(args.case_id)
    out_dir = graph_dir / "pruned"
    out_dir.mkdir(parents=True, exist_ok=True)

    root_id, root_candidates = choose_root_node(data)

    print("Root candidate selected:", root_id)
    print("Top endpoint candidates by radius:")
    for score, nid, n in root_candidates[:10]:
        print(
            " ",
            nid,
            "score=", score,
            "xyz=", [round(float(v), 3) for v in n["xyz_mm"]],
            "type=", n["type"],
        )

    dist, parent, parent_edge = shortest_path_tree(data, root_id)

    keep_nodes = terminal_prune_keep_set(
        data,
        root_id,
        parent,
        parent_edge,
        min_terminal_length_mm=args.min_terminal_length_mm,
        min_terminal_radius_mm=args.min_terminal_radius_mm,
    )

    kept_node_ids, kept_edges, depth = make_pruned_edges(
        data,
        keep_nodes,
        parent,
        parent_edge,
        max_depth=args.max_depth,
    )

    kept_nodes = {nid: data["nodes"][nid] for nid in kept_node_ids}

    out = {
        "case_id": args.case_id,
        "root_id": root_id,
        "max_depth": args.max_depth,
        "min_terminal_length_mm": args.min_terminal_length_mm,
        "min_terminal_radius_mm": args.min_terminal_radius_mm,
        "num_nodes": len(kept_nodes),
        "num_edges": len(kept_edges),
        "nodes": kept_nodes,
        "edges": kept_edges,
    }

    with open(out_dir / "centerline_graph_pruned.json", "w") as f:
        json.dump(out, f, indent=2)

    with open(out_dir / "nodes_pruned.csv", "w", newline="") as f:
        fieldnames = [
            "id", "type", "depth", "x_mm", "y_mm", "z_mm",
            "radius_mm_mean", "radius_mm_median", "radius_mm_max"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for nid, n in sorted(kept_nodes.items(), key=lambda kv: depth.get(kv[0], 999999)):
            x, y, z = n["xyz_mm"]
            writer.writerow({
                "id": nid,
                "type": n["type"],
                "depth": depth.get(nid, ""),
                "x_mm": x,
                "y_mm": y,
                "z_mm": z,
                "radius_mm_mean": n["radius_mm_mean"],
                "radius_mm_median": n["radius_mm_median"],
                "radius_mm_max": n["radius_mm_max"],
            })

    with open(out_dir / "edges_pruned.csv", "w", newline="") as f:
        fieldnames = [
            "id", "parent", "child", "rooted_depth_child", "kind",
            "num_voxels", "length_mm",
            "radius_start_mm", "radius_end_mm", "radius_mean_mm",
            "src", "dst", "src_type", "dst_type"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for e in kept_edges:
            writer.writerow({k: e.get(k, "") for k in fieldnames})

    degree = defaultdict(int)
    for e in kept_edges:
        degree[e["parent"]] += 1
        degree[e["child"]] += 1

    endpoints = [n for n in kept_nodes if degree[n] == 1]
    branch_nodes = [n for n in kept_nodes if degree[n] >= 3]

    print()
    print("Pruned/rooted graph:")
    print(" nodes:", len(kept_nodes))
    print(" edges:", len(kept_edges))
    print(" endpoints:", len(endpoints))
    print(" branch_nodes degree>=3:", len(branch_nodes))
    print(" max_depth_observed:", max(depth.get(n, 0) for n in kept_nodes))

    lengths = np.array([float(e["length_mm"]) for e in kept_edges], dtype=float)
    if len(lengths):
        print(" edge length mm min/median/max:", float(lengths.min()), float(np.median(lengths)), float(lengths.max()))

    print()
    print("Saved:")
    print(" ", out_dir / "centerline_graph_pruned.json")
    print(" ", out_dir / "nodes_pruned.csv")
    print(" ", out_dir / "edges_pruned.csv")


if __name__ == "__main__":
    main()
