# ANSYS / Fluent Import Checklist — Case 10

## Geometry import

- [ ] Import `geometry/aeropath_case_10_proximal_world_mesh.stl` (or `.vtp`) into SpaceClaim / Discovery / ICEM CFD
- [ ] Verify units: **millimeters** — set unit system to mm at import time
- [ ] Repair / merge coincident vertices only if gap > 1e-4 mm (the model is watertight at internal ports by design)
- [ ] Do **not** apply global mesh smoothing at assembly level — the mesh is already generated from the shared-port block model

## Port identification

- [ ] Open `validation/aeropath_case_10_world_generated_ports.csv`
- [ ] For each open boundary loop, match its centroid to the nearest port position in the CSV
- [ ] Identify the **inlet** as the most proximal / largest-radius port (root node)
- [ ] Identify **outlet_01 … outlet_04** as the four terminal ports
- [ ] Create named selections:
  - `inlet`
  - `outlet_01`, `outlet_02`, `outlet_03`, `outlet_04`
  - `wall`

## Meshing

- [ ] Generate surface mesh (target edge length ≈ 0.5–1.0 mm)
- [ ] Generate tetrahedral volume mesh with boundary layer inflation near wall
- [ ] Check non-manifold edges in mesh report (expect 0)
- [ ] Check open boundaries — should match exactly 5 (1 inlet + 4 outlets)
- [ ] Verify mesh quality: min orthogonality > 0.1, max aspect ratio < 30

## Solver setup (Fluent — smoke test)

- [ ] Solver: pressure-based steady-state
- [ ] Turbulence model: k-ω SST or laminar
- [ ] Assign velocity inlet at `inlet` (normal to boundary, 0.2 m/s)
- [ ] Assign pressure outlet at each `outlet_*` (0 Pa gauge)
- [ ] Assign no-slip wall at `wall`
- [ ] Initialize and run 200–500 iterations

## Verification

- [ ] Confirm mass flow balance: sum of outlet mass flows ≈ inlet mass flow (< 0.1% imbalance)
- [ ] Inspect velocity magnitude field — expect smooth parabolic-ish profiles in each segment
- [ ] Inspect wall shear stress — expect higher values at bends / bifurcations
- [ ] Save case and data files

## Notes

- The geometry has 896 open edges distributed across 5 port loops. This is expected.
- The STL is generated from the RespGeomLib shared-port block model; each segment interface is geometrically exact.
- For detailed port positions and normals, refer to `validation/aeropath_case_10_world_strict_port_validation.csv`.
