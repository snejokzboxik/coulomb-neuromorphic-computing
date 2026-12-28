# V0.2 · Geometry and provenance

Rybin, Semynin, Rudyi, Ivanov and Shcherbinin, [Phys. Rev. A 112, 033501 (2025)](https://doi.org/10.1103/wh14-rd9k), Fig. 1, Fig. 2(a), section III, pp. 033501-4–5. The source PDF was inspected locally and is not redistributed. The paper addresses single-particle motion. All computing experiments here are independent simulations.

- Rod surface clearance 3.1 mm, rod diameter 0.7 mm, axes at radius 3.45 mm, end cap diameter 2.8 mm. Positive z upwards along the vertical axis. Four rods and one end cap in air. The grounded midpoint of the secondary and two equal antiphase channels support interpreting 500–4000 V as a **single rod peak** relative to ground, 40–150 Hz. Opposite rods share a channel. Adjacent rods have peak differential 2A and peak-to-peak differential 4A. This interpretation needs a calibrated voltage trace for absolute metrology. The sector model of v0.1 does not apply. End cap 100–300 V. Positive particles and a positive lower electrode are assumed.
- Reported order of magnitude for silica is 40 µm, 10–100 ng, 10⁴–10⁵ e, 10⁻⁷ C/g. Density 2200 kg/m³ and 80000 elementary charges are model choices. No individual particle was fitted to the reference experiment.
- Unspecified dimensions are hypotheses. Rods span −3 to +13 mm and the lower cylinder spans −3 to 0 mm. All five have flat closed faces. No conducting housing in the default exterior problem, potential vanishes at infinity. Compare short and shifted rods, grounded cylinders of radii 15 and 30 mm with height twice radius, and 30 µm shift of the +x rod. Grounded shells are coarse sensitivity tests. Window dielectric, lead geometry, surface contamination, charge images due to particles and space charge of gas are omitted.

## Field solver

Single-layer boundary integral with kernel 1/r, collocated at panel centres. Unknowns absorb the panel area and electrostatic constant. Off-diagonal midpoint quadrature and the area-normalized singular integral on a tangent rectangle approximate curved elements. Five right-hand sides set one conductor to 1 V and all others to 0. The summation is harmonic away from its sources. A cubic spline through potential samples need not exactly satisfy Laplace. Gradients are derivatives of the spline, checked against direct summation and centred potential differences. Atlas coordinates in mm, E in V/mm. Input order +x,+y,−x,−y,cap. The saved NPZ contains panel points p, five charge columns q, spline coefficients C, xy origin o and spacing h. z starts at 0.025 mm. Use only radius ≤2.5 mm and 0.4≤z≤6.1 mm. Never use spline values inside the metal.

The RF curvature column in bem.csv estimates −Ex/x at x=10 µm for unit peak. For the asymmetric shifted rod it includes a dipole divided by x and cannot be read as a Hessian. Fourier coefficients refer to azimuth on circles at fixed height. At 1.74 mm, r=0.25 mm the quadrupole amplitude is about 68.4% of the ideal hyperbolic value at equal electrode voltage. The sixth harmonic rises from 0.001% of the second at this radius to 6.31% at 2.25 mm. Neither the scale nor the outer potential is captured by an uncalibrated ideal quadrupole.


## Independent curved 3D FEM cross-check (NGSolve)

An independent finite-element solver (`experiments/v02/fem_validate.py`, optional dependency `requirements-fem.txt` pinning `ngsolve==6.2.2608`) models the exact five cylindrical conductors in OpenCASCADE with curved tetrahedral elements up to polynomial order `p = 4` (111,463 elements, 1,235,832 DOFs), static condensation, BDDC preconditioning and an asymptotic Robin outer boundary ($\partial_n \phi + \phi / R_{\text{out}} = 0$, $R_{\text{out}} = 40, 80, 120$ mm), plus grounded cylindrical housings (`box = 15, 30` mm).

- **100 interior test points** (`open_p4_h080_R120` vs `bem_fine`, 5864 panels): mean relative field differences are `0.25%` (`cap`, max `0.81%`), `0.59%` (`dipole`, max `1.10%`) and `0.74%` (`RF`, max `1.24%`).
- **Axial symmetric stencils** (`Ez_cap` via central potential difference, `RF` curvature via 4-point potential difference): mean relative differences vs `bem_fine` are `0.34%` (max `0.78%`) and `0.69%` (max `0.89%`).
- **Azimuthal harmonics** (`z = 1.74 mm`): `c2/c2_hyp` at `r = 0.25 mm` is `67.8%` (FEM) vs `68.4%` (BEM); `c6/c2` at `r = 2.25 mm` is `6.30%` (FEM) vs `6.31%` (BEM).
- **Downstream dynamics** on the `p = 4` FEM potential spline: equilibrium height `z0 = 1.7342 mm` (vs `1.7353 mm`, `0.062%`), `N = 8` 2T phase-slip switching at `2343.75 V` yields `proj_hold = +1.0000`, `proj_slip = -1.0000`, and `N = 8` causal reservoir (`5 seeds`) gives `MC₁₀ = 5.640` (vs `5.788`), `IPC₂ = 3.258` (vs `3.251`) and `NARMA10 = 0.472` (vs `0.459`).

Tables: `data/v02/fem_convergence.csv`, `fem_vs_bem.csv`, `fem_harmonics.csv`, `fem_dynamics.csv`. Figure: `figures/v02/14_fem_validation.{png,svg}`.

### Local sharp-edge refinement (`fem_edge_refine.py`)

Three additional curved meshes refine the sharp circular rims directly (cap top rim at `z = 0, r = 1.4 mm` down to `25 µm`, rod end rims down to `45 µm`, active interior cylinder `r = 2.0 mm, z ∈ [0.25, 4.25] mm` down to `300 µm`):

- `edge_p3_35um_inner035` (`p=3`, 648k DOFs): `Ez(0.4) = 0.46796`, `Ez(1.2) = 0.30885`, `K_RF(1.2) = 0.12867`.
- `edge_p3_25um_inner030` (`p=3`, 752k DOFs): `Ez(0.4) = 0.46798`, `Ez(1.2) = 0.30888`, `K_RF(1.2) = 0.12864`; 100-point max diff vs `bem_fine` is `0.55%` (`cap`), `0.76%` (`dipole`), `0.81%` (`RF`), mean `0.18% / 0.52% / 0.68%`.
- `edge_p4_60um_inner055` (`p=4`, 1.23M DOFs): `Ez(0.4) = 0.46800`, `Ez(1.2) = 0.30886`, `K_RF(1.2) = 0.12860`; 100-point max diff vs `bem_fine` is `0.61% / 0.80% / 0.80%`.

Refining the sharp cap rim to `25 µm` shifts `Ez(0.4 mm)` by only `0.19%` relative to `open_p4_h080_R120`, confirming full interior convergence (`data/v02/fem_edge_refined.csv`).
