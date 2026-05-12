# Hydrodynamic Environment Scalar Fitting

`rt_bridge` changes hydrodynamic parameters at runtime through Plankton's existing
`SetFloat` services. These services do not accept full 6x6 matrices. They expose
only scalar scaling factors and scalar identity-matrix offsets:

- `added_mass_scaling`
- `damping_scaling`
- `added_mass_offset`
- `linear_damping_offset`
- `linear_forward_speed_damping_offset`
- `nonlinear_damping_offset`
- `fluid_density`

The helper script `scripts/fit_hydro_scalar_profile.py` converts measured water
and glycerol matrices into the scalar profile format used by
`src/rt_bridge/config/hierarchical_ppo.yaml`.

## Input Format

Create a YAML or JSON file with `water` and `glycerol` sections. Matrix values can
be a 6-value diagonal vector, a flat 36-value row-major vector, or a 6x6 nested
list.

```yaml
water:
  fluid_density: 1028.0
  added_mass: [0.1, 1.0, 1.0, 0.001, 0.01, 0.01]
  linear_damping: [-1.6, -5.0, -5.0, -0.06, -0.30, -0.30]
  linear_forward_speed_damping: [-0.16, 0, 0, 0, 0, 0]
  quadratic_damping: [-3.0, -12.0, -12.0, -0.12, -0.50, -0.50]

glycerol:
  fluid_density: 1260.0
  added_mass: [0.12, 1.2, 1.2, 0.0012, 0.012, 0.012]
  linear_damping: [-3.2, -10.0, -10.0, -0.12, -0.60, -0.60]
  linear_forward_speed_damping: [-0.32, 0, 0, 0, 0, 0]
  quadratic_damping: [-6.0, -24.0, -24.0, -0.24, -1.00, -1.00]
```

Run:

```bash
python3 scripts/fit_hydro_scalar_profile.py hydro_fit_input.yaml
```

The output contains `hydro_env_water`, `hydro_env_glycerol`, and `fit_error_rmse`.
Copy the two profile blocks into `hierarchical_ppo.yaml`.

## Fitting Model

Added mass is fitted to the Plankton runtime form:

```text
target_added_mass ~= added_mass_scaling * (water_added_mass + added_mass_offset * I)
```

Damping uses one shared `damping_scaling` and separate identity offsets:

```text
target_linear_damping ~= damping_scaling * (water_linear_damping + linear_damping_offset * I)
target_forward_speed_damping ~= damping_scaling * (water_forward_speed_damping + linear_forward_speed_damping_offset * I)
target_quadratic_damping ~= damping_scaling * (water_quadratic_damping + nonlinear_damping_offset * I)
```

The script solves these equations by least squares and reports RMSE for each
fitted matrix group.

## Runtime Limitations

This first implementation intentionally does not modify Plankton. It can only
approximate full measured matrices with scalar scaling and identity offsets. If
the measured glycerol matrix changes axes very differently, or has important
off-diagonal terms, the RMSE will show that the scalar approximation is weak. In
that case the next step is to add new Plankton services that accept full matrix
values.
