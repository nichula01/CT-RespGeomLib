"""
Render final Case 10 mesh with annotated inlet/outlet port markers.
Saves a PNG to exports/case10_ansys_respgeomlib/figures/.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pyvista as pv

ROOT = Path(__file__).resolve().parent.parent

MESH_VTP = ROOT / "exports/case10_ansys_respgeomlib/geometry/aeropath_case_10_proximal_world_mesh.vtp"
PORTS_CSV = ROOT / "exports/case10_ansys_respgeomlib/validation/aeropath_case_10_world_generated_ports.csv"
OUT_PNG = ROOT / "exports/case10_ansys_respgeomlib/figures/case10_ansys_ports_overview.png"

OUT_PNG.parent.mkdir(parents=True, exist_ok=True)


def load_ports_csv(path):
    ports = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row["segment_id"], int(row["port_index"]))
            ports[key] = {
                "xyz": np.array([float(row["x"]), float(row["y"]), float(row["z"])]),
                "normal": np.array([float(row["nx"]), float(row["ny"]), float(row["nz"])]),
            }
    return ports


def main():
    mesh = pv.read(str(MESH_VTP))
    ports = load_ports_csv(PORTS_CSV)

    # Collect unique port positions (deduplicate by proximity).
    unique_ports: list[dict] = []
    for p in ports.values():
        xyz = p["xyz"]
        is_dup = any(np.linalg.norm(xyz - up["xyz"]) < 0.5 for up in unique_ports)
        if not is_dup:
            unique_ports.append(p)

    # Identify root (inlet) as the most positive Z (or highest Z) port.
    zvals = [p["xyz"][2] for p in unique_ports]
    root_idx = int(np.argmax(zvals))

    pl = pv.Plotter(off_screen=True, window_size=(1600, 1200))
    pl.set_background("white")

    pl.add_mesh(
        mesh,
        color="#d0d8e8",
        opacity=0.55,
        show_edges=False,
        lighting=True,
        smooth_shading=True,
    )

    r_marker = 3.0
    for i, p in enumerate(unique_ports):
        sphere = pv.Sphere(radius=r_marker, center=p["xyz"].tolist())
        color = "#cc2222" if i == root_idx else "#22aa44"
        pl.add_mesh(sphere, color=color, lighting=True)

        # Draw a short arrow in the normal direction.
        arrow_tip = p["xyz"] + np.asarray(p["normal"]) * 8.0
        line = pv.Line(p["xyz"].tolist(), arrow_tip.tolist())
        line_color = "#cc2222" if i == root_idx else "#22aa44"
        pl.add_mesh(line, color=line_color, line_width=3)

    pl.camera_position = "xz"
    pl.camera.elevation = 20
    pl.camera.zoom(0.85)

    pl.screenshot(str(OUT_PNG), transparent_background=False)
    print("Saved:", OUT_PNG)


if __name__ == "__main__":
    main()
