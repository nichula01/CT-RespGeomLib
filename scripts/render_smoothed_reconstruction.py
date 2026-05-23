from pathlib import Path
import argparse
import pyvista as pv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case_id", default="10")
    args = parser.parse_args()

    case_id = str(args.case_id)

    smoke_dir = (
        Path("/datasets/CT_RespGeomLib/processed/AeroPath")
        / f"case_{case_id}"
        / "centerline_graph"
        / "ct_respgeomlib"
        / "proximal_world_smoke"
    )

    mesh_path = smoke_dir / f"aeropath_case_{case_id}_proximal_world_mesh_VISUAL_SMOOTH.vtp"
    out_png = smoke_dir / f"aeropath_case_{case_id}_proximal_world_mesh_VISUAL_SMOOTH_render.png"

    mesh = pv.read(str(mesh_path))

    p = pv.Plotter(off_screen=True, window_size=(1600, 2000))
    p.set_background("white")

    try:
        p.enable_anti_aliasing("ssaa")
        p.enable_eye_dome_lighting()
    except Exception:
        pass

    p.add_mesh(
        mesh,
        color="tomato",
        opacity=1.0,
        smooth_shading=True,
        specular=0.25,
        specular_power=20,
    )

    p.camera_position = "iso"
    p.camera.zoom(1.35)
    p.screenshot(str(out_png))

    print("Saved:", out_png)


if __name__ == "__main__":
    main()
