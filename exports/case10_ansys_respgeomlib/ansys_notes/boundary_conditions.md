# Boundary Conditions — Case 10 CT-RespGeomLib

## Geometry description

The STL/VTP file is a triangulated surface mesh representing the **airway lumen wall**
of the proximal human airway (AeroPath Case 10), reconstructed from CT imaging
via the RespGeomLib block decomposition pipeline.

The mesh is intentionally **open** at each airway port (inlet and outlets).
Open edges are expected: they correspond to the cross-sectional interfaces of the
proximal truncation plane and the terminal outlet branches.

## Open port count

- 1 tracheal inlet (root port)
- 4 terminal outlet ports (left/right primary bronchi and sub-branches)

Port positions and outward normals are listed in:

    validation/aeropath_case_10_world_generated_ports.csv

Strict port validation (position and normal consistency) is listed in:

    validation/aeropath_case_10_world_strict_port_validation.csv

## Units

All coordinates are in **millimeters (mm)**, matching the original CT voxel space.

## Boundary condition assignment in ANSYS/Fluent

| Boundary       | Description                                      | BC type (Fluent)            |
|----------------|--------------------------------------------------|-----------------------------|
| **inlet**      | Tracheal root port (largest opening, most proximal) | Velocity inlet or mass flow inlet |
| **outlet_01…N**| Terminal bronchial openings (4 ports)            | Pressure outlet (0 Pa gauge) |
| **wall**       | Airway lumen surface between open ports          | No-slip wall                |

To identify which open edge loop corresponds to which port, match the centroid of
each open boundary loop to the positions in the generated ports CSV.

## Fluid properties (suggested smoke test)

For a low-speed incompressible steady-state smoke test:

- Fluid: air at 37 °C body temperature
  - Density: 1.12 kg/m³
  - Dynamic viscosity: 1.87×10⁻⁵ Pa·s
- Inlet velocity: 0.2 m/s (typical quiet breathing)
- Turbulence model: laminar or k-ω SST (transitional)
- Gravity: optional (neglect for initial smoke test)

## Future improvements

1. Export separate named boundary patches (face groups) for inlet, each outlet, and wall.
2. Tag each open loop with the port ID from the shared-port graph.
3. Export a Fluent mesh file (.msh) with pre-labelled boundary zones.
