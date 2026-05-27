# ANSYS boundary conditions

Geometry units: millimetres.

## Named selections

| Name | Kind | Diameter mm | Center xyz mm | Normal |
|---|---:|---:|---|---|
| `inlet` | inlet | 15.5298 | (-4.2500, -43.1930, 12.2500) | (-0.7071, -0.7071, -0.0000) |
| `outlet_01` | outlet | 11.0392 | (-42.9150, 32.0280, -120.2500) | (-0.7071, -0.7071, 0.0000) |
| `outlet_02` | outlet | 7.4613 | (56.2080, 37.6520, -115.2500) | (0.7071, 0.7071, 0.0000) |
| `outlet_03` | outlet | 9.2371 | (63.2380, 14.4530, -107.7500) | (0.7071, -0.7071, 0.0000) |
| `outlet_04` | outlet | 7.5252 | (-47.8360, 22.8890, -90.2500) | (-0.7071, -0.7071, 0.0000) |

## Suggested boundary conditions

- `inlet`: velocity-inlet or mass-flow-inlet. For a 15 L/min inhalation smoke test set uniform velocity from area * Q.
- `outlet_01` .. `outlet_04`: pressure-outlet at 0 Pa gauge.
- `wall`: all remaining surface triangles. No-slip stationary wall.

Solver: laminar or k-omega SST for low-Reynolds proximal-airway flow.
