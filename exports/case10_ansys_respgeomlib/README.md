# Case 10 CT-RespGeomLib ANSYS/RespGeomLib Export Package

## 1. Purpose

This package demonstrates **dual compatibility** of the CT-RespGeomLib reconstruction pipeline:

1. **CFD/ANSYS-style mesh export** — a clean surface mesh suitable for volume meshing and CFD simulation in ANSYS Fluent, OpenFOAM, or similar solvers.
2. **Decomposable RespGeomLib-style block representation** — a semantic, editable model built from `curved_pipe`, `Y2`, and `Y3` primitives connected through shared-port interfaces.

The mesh is **generated from** the shared-port block model — not the other way around.
The block model remains the canonical semantic/editable representation.
The STL/VTP is the downstream simulation artifact.

## 2. Source CT case

- **Dataset:** AeroPath (publicly available airway CT dataset)
- **Case ID:** 10
- **CT volume:** `/datasets/CT_RespGeomLib/raw/AeroPath/data/10/10_CT_HR.nii.gz`
- **Airway mask:** `/datasets/CT_RespGeomLib/raw/AeroPath/data/10/10_CT_HR_label_airways.nii.gz`

## 3. What this package demonstrates

- Extraction of a centerline graph from the CT airway mask
- Pruning to proximal airways and conversion to an `AirwayGraph`
- Shared-port constraint graph (`SharedPortGraph`) ensuring geometrically consistent interfaces
- Block decomposition into RespGeomLib-style primitives
- Curved-pipe meshing using parallel-transport frames (stable, twist-free)
- Strict shared-port validation: mean position error < 1e-15 mm, all 14 shared ports verified
- CT-mask agreement: 95% of vertices within 3.6 mm of the CT airway surface
- Output mesh ready for ANSYS/Fluent import

## 4. Folder structure

```
exports/case10_ansys_respgeomlib/
├── geometry/               # Final mesh files (VTP and STL)
├── block_model/            # Semantic block representation files
├── validation/             # Port and quality validation outputs
├── figures/                # Visualizations and paper figures
├── ansys_notes/            # ANSYS/CFD import guidance
└── README.md               # This file
```

## 5. Geometry output

| File | Description |
|------|-------------|
| `geometry/aeropath_case_10_proximal_world_mesh.vtp` | Full resolution VTP surface mesh (PyVista/VTK format) |
| `geometry/aeropath_case_10_proximal_world_mesh.stl` | STL surface mesh (ANSYS/Fluent compatible) |
| `geometry/case10_ct_respgeomlib_final.vtp` | Symlink alias to the VTP above |
| `geometry/case10_ct_respgeomlib_final.stl` | Symlink alias to the STL above |

**Mesh statistics:**
- Points: 30,170
- Cells: 59,432
- Open edges: 896 (expected — these are the 5 inlet/outlet port openings)
- Units: millimeters

> **Do not use VISUAL_SMOOTH outputs.** Final mesh smoothing should occur at the primitive
> generation level (inside each block builder), not by post-smoothing the assembled mesh.

## 6. RespGeomLib block model output

| File | Description |
|------|-------------|
| `block_model/airway_graph_summary.json` | Graph node/edge counts, root/outlet info |
| `block_model/shared_ports.json` | All 14 shared-port interface definitions |
| `block_model/block_decomposition.json` | Full block decomposition with params |
| `block_model/airway_graph_edges_summary.csv` | Per-edge centerline and radius data |
| `block_model/case10_ct_respgeomlib_block_model_summary.json` | Human-readable block model summary |

**Block decomposition summary:**
- Nodes: 8 | Edges: 7
- Shared ports: 14
- Blocks: 10
- Block type histogram: `curved_pipe: 7, Y2: 3`
- Root block: `block_curved_pipe_CE0006_0`

## 7. Validation summary

| Metric | Value |
|--------|-------|
| Shared ports validated | 14 |
| Port occurrences checked | 23 |
| Mean port position error | 3.9e-17 mm |
| Max port position error | 8.9e-16 mm |
| Mean interface normal dot | -1.000000 |
| Validation failures | **0** |
| Inside-mask vertex fraction | 94.97% |
| Mean mesh-to-CT-mask distance | 1.78 mm |
| p95 mesh-to-CT-mask distance | 3.64 mm |

**Status: VALIDATION PASSED**

See `validation/case10_export_summary.md` for the full report.

## 8. ANSYS/CFD usage notes

See `ansys_notes/boundary_conditions.md` for:
- Geometry and port description
- Boundary condition assignment (inlet, outlets, wall)
- Suggested fluid properties for a smoke test

See `ansys_notes/ansys_import_checklist.md` for a step-by-step import checklist.

**Quick summary:**
- Import the STL in millimeters
- Identify 1 inlet (tracheal root, most proximal/largest port)
- Identify 4 outlets (terminal bronchial ports)
- Assign wall to the remaining lumen surface
- Generate volume mesh and run incompressible airflow

Port positions and normals: `validation/aeropath_case_10_world_generated_ports.csv`

## 9. Important limitations

- This is a **proximal airway model** only — distal bronchioles are truncated.
- The reconstruction is based on the CT airway mask segmentation quality.
- Wall thickness is not modelled (lumen surface only — rigid wall assumption for CFD).
- 94.97% of surface vertices are inside the CT airway mask; ~5% near-boundary vertices may be slightly outside due to the block-model geometry.
- The block decomposition uses a `cut_radius_factor=2.0` pruning threshold.

## 10. Reproducibility commands

```bash
cd /storage2/ChangeDetection/human-airway-model
source .venv_ct/bin/activate
export PYTHONPATH=$PWD

# Step 1: Build airway graph from pruned centerline
python scripts/convert_aeropath_pruned_to_airway_graph.py --case_id 10 --cut_radius_factor 2.0

# Step 2: Build shared-port world mesh and validate
python scripts/build_aeropath_proximal_world.py --case_id 10 --cut_radius_factor 2.0

# Step 3: Generate quality report
python scripts/report_aeropath_proximal_quality.py --case_id 10

# Step 4: (Optional) Render ANSYS port overview figure
python scripts/render_case10_ansys_ports.py
```

Outputs are saved to:
- Processed data: `/datasets/CT_RespGeomLib/processed/AeroPath/case_10/centerline_graph/ct_respgeomlib/proximal_world_smoke/`
- Export package: `/storage2/ChangeDetection/human-airway-model/exports/case10_ansys_respgeomlib/`
