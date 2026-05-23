from pathlib import Path
import argparse
import numpy as np
import pyvista as pv


def clean_polydata(mesh: pv.PolyData) -> pv.PolyData:
    mesh = mesh.extract_surface().triangulate()
    mesh = mesh.clean(tolerance=1e-8, absolute=True)
    return mesh


def recompute_smooth_normals(mesh: pv.PolyData) -> pv.PolyData:
    """
    Recompute point normals for smoother visualization.
    This often removes harsh faceting in screenshots.
    """
    return mesh.compute_normals(
        point_normals=True,
        cell_normals=False,
        split_vertices=False,
        consistent_normals=True,
        auto_orient_normals=True,
        feature_angle=180.0,
        inplace=False,
    )


def smooth_mesh(mesh: pv.PolyData, n_iter: int, pass_band: float) -> pv.PolyData:
    """
    Taubin smoothing reduces high-frequency banding with less shrinkage
    than simple Laplacian smoothing.

    boundary_smoothing=False is important because our inlet/outlet ports
    must remain stable.
    """
    sm = mesh.smooth_taubin(
        n_iter=int(n_iter),
        pass_band=float(pass_band),
        boundary_smoothing=False,
        feature_smoothing=False,
        inplace=False,
    )
    sm = clean_polydata(sm)
    sm = recompute_smooth_normals(sm)
    return sm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case_id", default="10")
    parser.add_argument("--n_iter", type=int, default=120)
    parser.add_argument("--pass_band", type=float, default=0.035)
    args = parser.parse_args()

    case_id = str(args.case_id)

    smoke_dir = (
        Path("/datasets/CT_RespGeomLib/processed/AeroPath")
        / f"case_{case_id}"
        / "centerline_graph"
        / "ct_respgeomlib"
        / "proximal_world_smoke"
    )

    in_vtp = smoke_dir / f"aeropath_case_{case_id}_proximal_world_mesh.vtp"

    out_vtp = smoke_dir / f"aeropath_case_{case_id}_proximal_world_mesh_VISUAL_SMOOTH.vtp"
    out_stl = smoke_dir / f"aeropath_case_{case_id}_proximal_world_mesh_VISUAL_SMOOTH.stl"

    print("Loading:", in_vtp)
    mesh = pv.read(str(in_vtp))
    mesh = clean_polydata(mesh)

    print("Input mesh:")
    print("  points:", mesh.n_points)
    print("  cells :", mesh.n_cells)
    try:
        print("  open_edges:", mesh.n_open_edges)
    except Exception:
        pass

    print()
    print("Applying Taubin smoothing...")
    print("  n_iter   :", args.n_iter)
    print("  pass_band:", args.pass_band)

    sm = smooth_mesh(mesh, n_iter=args.n_iter, pass_band=args.pass_band)

    print()
    print("Smoothed mesh:")
    print("  points:", sm.n_points)
    print("  cells :", sm.n_cells)
    try:
        print("  open_edges:", sm.n_open_edges)
    except Exception:
        pass

    sm.save(str(out_vtp))
    sm.save(str(out_stl))

    print()
    print("Saved:")
    print(" ", out_vtp)
    print(" ", out_stl)


if __name__ == "__main__":
    main()
