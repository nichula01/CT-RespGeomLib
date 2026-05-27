# ANSYS import checklist

Three artefacts ship here:

1. `geometry/case10_interface_corrected_cfd_mesh.stl` -- watertight-ish wall in millimetres.
2. `geometry/case10_interface_corrected_cfd_mesh.vtp` -- same surface in VTK format.
3. `geometry/case10_block_semantic_mesh.vtp` -- per-block semantic mesh for inspection only.
   Do NOT import the semantic mesh into Fluent; it intentionally exposes block interfaces.

Recommended import sequence:

1. SpaceClaim or DesignModeler:
   - File -> Import -> select `case10_interface_corrected_cfd_mesh.stl`.
   - Units: millimetre.
   - Verify the model has 5 open rings (1 inlet + 4 outlets) and no other open holes.
   - Use Repair -> Stitch / Repair -> Solidify if needed; do NOT fill the inlet/outlet openings.

2. Meshing:
   - Method: tetra/poly + boundary-layer inflation on `wall`.
   - First-layer thickness: 0.05 - 0.10 mm. Growth ratio ~ 1.2.
   - Surface mesh sizing: 0.4 - 0.8 mm in proximal trachea, finer near bifurcations.

3. Named selections:
   - `inlet`, `outlet_01`, `outlet_02`, `outlet_03`, `outlet_04`, `wall`.
   - Coordinates and normals are tabulated in `validation/boundary_ports.csv`
     and `ansys_notes/boundary_conditions.md`.

4. Fluent / CFX setup: see `ansys_notes/boundary_conditions.md`.

5. Smoke test:
   - Steady-state low-velocity inhalation case at ~ 15 L/min.
   - Watch pressure-drop convergence and wall-shear continuity at junctions.
