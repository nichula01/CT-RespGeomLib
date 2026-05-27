# Case 10 Interface-Corrected Experimental Package

This is a SEPARATE experimental export. It does NOT modify or replace
`exports/case10_ansys_respgeomlib_smooth/` or `exports/case10_cfd_fused_experiment/`.
Those packages remain unchanged.

## What this package contains

- `geometry/case10_block_semantic_mesh.vtp`: per-block semantic surface, preserves the RespGeomLib decomposition. Useful for visual block inspection and editing. Not for ANSYS import.
- `geometry/case10_interface_corrected_cfd_mesh.vtp` / `.stl`: interface-corrected CFD-fused airway wall. Internal block interfaces are removed by the unified implicit smooth-min field; remaining triangulation seams are smoothed via Taubin + phi=0 reprojection. External openings (1 inlet + 4 outlets) preserved as planar open loops.
- `block_model/`: AirwayGraph summary, edges summary, SharedPortGraph JSON, BlockDecomposition JSON, RespGeomLib YAML, and `case10_block_model_summary.json`.
- `validation/`: boundary-ports CSV, inlet/outlet JSON, strict shared-port validation CSV, full validation JSON + MD.
- `figures/`: standalone renders.
- `ansys_notes/`: ANSYS boundary-condition and import checklist.

## Pipeline

CT mask  ->  AirwayGraph  ->  SharedPortGraph  ->  BlockDecomposition
       ->  semantic block mesh (curved_pipe parallel-transport tubes; Y2 implicit)
       ->  unified smooth-min implicit field over the smoothed edge primitives
       ->  marching-cubes contour at phi=0 (default 0.5 mm grid spacing)
       ->  local cap-removal clip at each external port (no infinite plane clip)
       ->  Loop subdivision + iterative phi=0 projection
       ->  Taubin tangent smoothing + phi=0 reprojection (boundary-preserving)
            * Taubin: boundary_smoothing=False, feature_smoothing=False, normalised coords
            * reprojection: 6-point finite-difference gradient, clamped step
            * boundary vertices fixed; alternated for two rounds
       ->  external boundary loop planarisation onto the exact port plane (no cap)
       ->  interface-corrected CFD-fused mesh.

The semantic block model remains the scientific/decomposable representation.
The CFD mesh is the downstream simulation wall surface that stays on the same
smooth implicit surface as the unrefined fused mesh, just with smoother triangulation.

## Why this is not the prohibited "global post-hoc smoothing"

The earlier prohibition referred to smoothing a multi-block assembly mesh: that
caused block-interface discontinuities because adjacent blocks would shift apart
under Laplacian smoothing. Here, the input to Taubin is the implicit
isosurface, which has *no* block interfaces to break. After each Taubin pass we
project every interior vertex back onto the *same* smooth implicit surface, so
the geometry is preserved in shape; only the triangulation improves. External
boundary vertices are masked out, so the inlet/outlet rings do not move.

## Key numbers

- Graph: 8 nodes / 7 edges
- Shared ports: 14
- Blocks: 10; histogram `{'Y2': 3, 'curved_pipe': 7}`
- Semantic mesh: 122772 points / 244188 cells / 1344 open edges
- Corrected mesh: 261194 points / 521326 cells / 1110 open edges
- Detected external open boundary loops on corrected mesh: 5 (expected 5)
- Strict shared-port validation failures: 0
- CT-mask agreement (corrected): 0.9281 inside, mean |d| = 1.7463 mm, p95 = 3.3470 mm

## Limitations honestly documented

- Per-face block ownership is not preserved on the corrected mesh; that lives only on the semantic mesh and in `block_model/` JSON.
- CT-mask agreement is slightly looser than the unsmoothed CT surface because parametric primitive smoothing regularises diameter / centreline to produce RespGeomLib-style smooth tubes.
- External port rings are projected to be planar, not forced to be perfectly circular -- circularisation would pull vertices tangentially and break continuity with the wall.
- Taubin smoothing pulls slightly inward in tight valleys at bifurcations; the alternating phi=0 reprojection mitigates this, but very tight Y-features may still show a small residual "saddle". This is intrinsic to the smooth-min representation.

## Reproduce

```
python scripts/build_case10_interface_corrected_experiment.py --case_id 10 --cut_radius_factor 2.0
```

Outputs:

- dataset side: `/datasets/CT_RespGeomLib/processed/AeroPath/case_10/centerline_graph/ct_respgeomlib/interface_corrected_experiment`
- repo side:    `/storage2/ChangeDetection/human-airway-model/exports/case10_interface_corrected_experiment`
