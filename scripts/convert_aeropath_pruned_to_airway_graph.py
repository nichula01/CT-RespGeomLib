from pathlib import Path
import argparse
import json
from collections import defaultdict
import numpy as np

from ct_respgeomlib.graph.airway_graph import AirwayGraph, AirwayNode, AirwayEdge
from ct_respgeomlib.graph.shared_ports import build_shared_port_graph
from ct_respgeomlib.decompose.block_decomposition import build_block_decomposition


def load_pruned(case_id):
    base = Path("/datasets/CT_RespGeomLib/processed/AeroPath") / f"case_{case_id}" / "centerline_graph"
    pruned_json = base / "pruned" / "centerline_graph_pruned.json"
    edge_npz = base / "edge_paths.npz"

    with open(pruned_json) as f:
        data = json.load(f)

    paths = np.load(edge_npz)
    return base, data, paths


def oriented_edge_path(edge, paths):
    eid = edge["id"]
    xyz = paths[f"{eid}_coords_xyz_mm"].astype(float)
    radii = paths[f"{eid}_radii_mm"].astype(float)

    if edge["parent"] == edge["src"] and edge["child"] == edge["dst"]:
        return xyz, radii

    if edge["parent"] == edge["dst"] and edge["child"] == edge["src"]:
        return xyz[::-1].copy(), radii[::-1].copy()

    raise ValueError(
        f"Cannot orient edge {eid}: src={edge['src']} dst={edge['dst']} "
        f"parent={edge['parent']} child={edge['child']}"
    )


def compact_unary_chains(data, paths):
    """
    Collapse pass-through nodes with exactly one child into longer anatomical branches.

    Kept nodes:
    - root
    - branch nodes with >=2 children
    - outlet nodes with 0 children

    Removed nodes:
    - intermediate single-child nodes
    """
    root_id = data["root_id"]

    children_by_parent = defaultdict(list)
    for e in data["edges"]:
        children_by_parent[e["parent"]].append(e)

    child_count = {nid: len(children_by_parent.get(nid, [])) for nid in data["nodes"]}

    def keep_node(nid):
        return nid == root_id or child_count.get(nid, 0) != 1

    kept_node_ids = {nid for nid in data["nodes"] if keep_node(nid)}
    compact_edges = []

    ce_idx = 0

    for start in sorted(kept_node_ids):
        for first_edge in children_by_parent.get(start, []):
            source_edges = []
            parts_xyz = []
            parts_r = []

            cur_edge = first_edge

            while True:
                xyz, radii = oriented_edge_path(cur_edge, paths)

                if len(parts_xyz) == 0:
                    parts_xyz.append(xyz)
                    parts_r.append(radii)
                else:
                    parts_xyz.append(xyz[1:])
                    parts_r.append(radii[1:])

                source_edges.append(cur_edge["id"])
                cur_child = cur_edge["child"]

                if keep_node(cur_child):
                    full_xyz = np.vstack(parts_xyz)
                    full_r = np.concatenate(parts_r)

                    length = float(np.sum(np.linalg.norm(np.diff(full_xyz, axis=0), axis=1)))

                    compact_edges.append({
                        "id": f"CE{ce_idx:04d}",
                        "parent": start,
                        "child": cur_child,
                        "centerline_xyz": full_xyz,
                        "radii_mm": full_r,
                        "length_mm": length,
                        "source_edges": source_edges,
                        "rooted_depth_child": cur_edge.get("rooted_depth_child"),
                    })
                    ce_idx += 1
                    break

                next_edges = children_by_parent.get(cur_child, [])
                if len(next_edges) != 1:
                    raise RuntimeError(
                        f"Unary compaction failed at node {cur_child}: "
                        f"expected 1 child edge, found {len(next_edges)}"
                    )

                cur_edge = next_edges[0]

    used_nodes = {root_id}
    for e in compact_edges:
        used_nodes.add(e["parent"])
        used_nodes.add(e["child"])

    return used_nodes, compact_edges, child_count


def build_airway_graph_from_pruned(data, paths):
    kept_node_ids, compact_edges, original_child_count = compact_unary_chains(data, paths)

    new_child_count = defaultdict(int)
    for e in compact_edges:
        new_child_count[e["parent"]] += 1

    g = AirwayGraph()

    for nid in sorted(kept_node_ids):
        n = data["nodes"][nid]
        xyz = np.array(n["xyz_mm"], dtype=float)

        if nid == data["root_id"] or new_child_count[nid] >= 2:
            radius = float(n.get("radius_mm_max", n.get("radius_mm_mean", 1.0)))
        else:
            radius = float(n.get("radius_mm_mean", n.get("radius_mm_max", 1.0)))

        if nid == data["root_id"]:
            label = "trachea_inlet"
        elif new_child_count[nid] >= 2:
            label = f"junction_{new_child_count[nid]}children"
        elif new_child_count[nid] == 0:
            label = "outlet"
        else:
            label = "intermediate"

        g.add_node(
            AirwayNode(
                id=nid,
                xyz=xyz,
                radius=radius,
                generation=None,
                label=label,
                meta={
                    "source_type": n.get("type"),
                    "original_child_count": int(original_child_count.get(nid, 0)),
                    "compacted_child_count": int(new_child_count.get(nid, 0)),
                    "radius_mm_mean": n.get("radius_mm_mean"),
                    "radius_mm_median": n.get("radius_mm_median"),
                    "radius_mm_max": n.get("radius_mm_max"),
                },
            )
        )

    for e in compact_edges:
        xyz = np.asarray(e["centerline_xyz"], dtype=float)
        radii = np.asarray(e["radii_mm"], dtype=float)

        g.add_edge(
            AirwayEdge(
                id=e["id"],
                parent=e["parent"],
                child=e["child"],
                centerline=xyz,
                radii=radii,
                generation=e.get("rooted_depth_child"),
                label=f"branch_depth_{e.get('rooted_depth_child')}",
                meta={
                    "length_mm": e["length_mm"],
                    "source_edges": e["source_edges"],
                },
            )
        )

    return g


def summarize_graph(g):
    child_counts = {nid: len(g.children_of(nid)) for nid in g.nodes}

    hist = defaultdict(int)
    for nid, c in child_counts.items():
        if c >= 2:
            hist[str(c)] += 1

    return {
        "num_nodes": len(g.nodes),
        "num_edges": len(g.edges),
        "num_roots": len(g.root_nodes()),
        "num_outlets": len(g.outlet_nodes()),
        "num_branch_nodes": len(g.branch_nodes()),
        "junction_child_count_histogram": dict(sorted(hist.items(), key=lambda kv: int(kv[0]))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case_id", default="10")
    parser.add_argument("--cut_radius_factor", type=float, default=2.0)
    args = parser.parse_args()

    base, data, paths = load_pruned(args.case_id)

    g = build_airway_graph_from_pruned(data, paths)
    summary = summarize_graph(g)

    out_dir = base / "ct_respgeomlib"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Converted AeroPath pruned graph to AirwayGraph")
    print("=" * 60)
    for k, v in summary.items():
        print(k + ":", v)

    pg = build_shared_port_graph(g, cut_radius_factor=args.cut_radius_factor)
    dec = build_block_decomposition(g, pg)

    block_hist = defaultdict(int)
    for b in dec.blocks.values():
        block_hist[b.block_type] += 1

    print()
    print("Shared ports:", len(pg.ports))
    print("Blocks:", len(dec.blocks))
    print("Block type histogram:", dict(sorted(block_hist.items())))

    root_blocks = []
    for b in dec.blocks.values():
        if b.input_ports and pg.ports[b.input_ports[0]].kind == "inlet":
            root_blocks.append(b.id)
    print("Root blocks:", root_blocks)

    unsupported = [b.id for b in dec.blocks.values() if b.block_type == "general_junction"]
    print("Unsupported general junction blocks:", len(unsupported))

    pg.save_json(str(out_dir / "shared_ports.json"))
    dec.save_json(str(out_dir / "block_decomposition.json"))

    with open(out_dir / "airway_graph_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(out_dir / "airway_graph_edges_summary.csv", "w") as f:
        f.write("edge_id,parent,child,length_mm,d_in_mm,d_out_mm,num_points\n")
        for e in g.edges.values():
            f.write(
                f"{e.id},{e.parent},{e.child},{e.length:.6f},"
                f"{e.d_in:.6f},{e.d_out:.6f},{e.centerline.shape[0]}\n"
            )

    print()
    print("Saved:")
    print(" ", out_dir / "airway_graph_summary.json")
    print(" ", out_dir / "shared_ports.json")
    print(" ", out_dir / "block_decomposition.json")
    print(" ", out_dir / "airway_graph_edges_summary.csv")


if __name__ == "__main__":
    main()
