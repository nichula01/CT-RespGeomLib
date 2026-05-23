# Case 10 CT-RespGeomLib Export Summary

## Mesh Statistics
- **Points:** 30,170
- **Cells:** 59,432
- **Open edges:** 896 (expected — inlet/outlet ports are open boundaries)

## Graph Statistics
- **Nodes:** 8
- **Edges:** 7
- **Roots:** 1
- **Outlets:** 4

## Block Decomposition
- **Shared ports:** 14
- **Blocks:** 10
- **Block type histogram:**
  - Y2: 3
  - curved_pipe: 7

## Strict Port Validation
- **Port occurrences checked:** 23
- **Mean position error:** 3.86e-17 mm
- **Max position error:** 8.88e-16 mm
- **Mean interface normal dot:** -1.000000
- **Failures:** 0
- **Status:** ✓ PASSED

## CT-Mask Agreement
- **Inside-mask vertex fraction:** 0.9497 (95.0%)
- **Mean mesh-to-mask distance:** 1.780 mm
- **Median:** 1.592 mm
- **p90:** 3.097 mm
- **p95:** 3.645 mm
- **Max:** 8.611 mm

## Conclusion

VALIDATION PASSED: all 14 shared ports verified with num_failures=0, max position error < 1e-15 mm, mean interface dot = -1.0.

The package is ready for ANSYS/Fluent import testing and RespGeomLib block model inspection.
