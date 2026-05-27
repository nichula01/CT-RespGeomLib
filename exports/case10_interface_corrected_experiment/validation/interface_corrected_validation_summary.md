# Interface-Corrected Validation: Case 10

Experimental interface-correction package. Separate from `exports/case10_ansys_respgeomlib_smooth/` and `exports/case10_cfd_fused_experiment/`.

## Block model

- Graph nodes: 8
- Graph edges: 7
- Shared ports: 14
- Blocks: 10
- Block histogram: `{'Y2': 3, 'curved_pipe': 7}`

## Semantic block mesh

- Points: 122772
- Cells: 244188
- Open edges: 1344
- Connected components: 10
- Expected external open port loops: None
- Detected open boundary loops: 14
- Non-manifold edges: 0
- Triangle area mm^2 (min/mean/max): 2.271e-06 / 0.05681 / 3.651
- Edge length mm (min/mean/max): 0.0001181 / 0.3722 / 14.37

## Interface-corrected CFD mesh

- Points: 261194
- Cells: 521326
- Open edges: 1110
- Connected components: 1
- Expected external open port loops: 5
- Detected open boundary loops: 5
- Non-manifold edges: 0
- Triangle area mm^2 (min/mean/max): 0 / 0.02103 / 0.253
- Edge length mm (min/mean/max): 0.02522 / 0.2268 / 1.753

## Strict shared-port validation

- Mean position error: 3.861645e-17 mm
- Max position error: 8.881784e-16 mm
- Mean interface normal dot: -1.000000
- Failures: 0

## CT-mask agreement: Semantic

- Inside-mask vertex fraction: 0.9466
- Mean absolute distance: 1.6542 mm
- Median absolute distance: 1.5364 mm
- p90 absolute distance: 2.7819 mm
- p95 absolute distance: 3.1944 mm
- Max absolute distance: 8.6108 mm

## CT-mask agreement: Interface-corrected

- Inside-mask vertex fraction: 0.9281
- Mean absolute distance: 1.7463 mm
- Median absolute distance: 1.6676 mm
- p90 absolute distance: 2.8527 mm
- p95 absolute distance: 3.3470 mm
- Max absolute distance: 5.6027 mm

## Interface correction notes

The fused implicit surface has no block interfaces by construction (it is
the phi=0 isosurface of one smooth-min field). The remaining visual seams
in the previous fused experiment were triangulation-quality artefacts.
This package adds alternating Taubin tangent smoothing (volume-preserving,
boundary-preserving) and phi=0 reprojection. After each Taubin pass we
snap interior vertices back onto the same implicit surface, so the
smoothness is intrinsic, not post-hoc. External inlet/outlet rings are
preserved exactly because Taubin's boundary_smoothing flag is off and the
reprojection step masks them out, and they are finally projected onto the
exact port plane.
