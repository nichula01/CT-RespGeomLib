from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case_id", default="10")
    args = parser.parse_args()

    case_id = str(args.case_id)
    out_dir = (
        Path("/datasets/CT_RespGeomLib/processed/AeroPath")
        / f"case_{case_id}"
        / "centerline_graph"
        / "ct_respgeomlib"
        / "proximal_world_smooth_parametric"
    )
    report_path = out_dir / "smooth_parametric_validation_summary.json"
    report = json.loads(report_path.read_text())

    failures = int(report["shared_port_validation"]["num_failures"])
    loops = report["fused_mesh"]["detected_open_boundary_loops"]
    expected_loops = report["fused_mesh"]["expected_open_port_loops"]

    print("Smooth-parametric AeroPath proximal quality report")
    print("=" * 60)
    print("case_id:", case_id)
    print("report:", report_path)
    print("semantic_mesh points/cells/open_edges:", report["semantic_mesh"]["points"], report["semantic_mesh"]["cells"], report["semantic_mesh"]["open_edges"])
    print("fused_mesh points/cells/open_edges:", report["fused_mesh"]["points"], report["fused_mesh"]["cells"], report["fused_mesh"]["open_edges"])
    print("external_open_port_loops:", loops, "expected:", expected_loops)
    print("strict_port_validation_failures:", failures)
    print("mean_port_position_error_mm:", report["shared_port_validation"]["mean_position_error"])
    print("max_port_position_error_mm:", report["shared_port_validation"]["max_position_error"])
    print("mean_interface_dot:", report["shared_port_validation"]["mean_interface_dot"])

    d = report["ct_mask_agreement"]["fused_mesh"]
    print("mesh_to_mask inside_fraction:", d["inside_mask_fraction"])
    print("mesh_to_mask mean_abs_distance_mm:", d["mean_abs_distance"])
    print("mesh_to_mask p95_abs_distance_mm:", d["p95_abs_distance"])
    print("export_package:", report["paths"].get("export_package"))

    if failures:
        raise SystemExit("smooth validation failed: shared-port failures present")
    if loops != expected_loops:
        raise SystemExit(f"smooth validation failed: expected {expected_loops} loops, detected {loops}")
    print("VALIDATION PASSED")


if __name__ == "__main__":
    main()
