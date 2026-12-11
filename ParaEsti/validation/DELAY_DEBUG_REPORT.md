# Schwarzschild delay validation report

This report is preserved from the source project. Code files were renamed in
the curated repository, and generated HDF5 maps, plots, and JSON outputs are
not included. The reproduction commands below use the current module names.

The source calculations were run in a scientific Python environment. Their
original maps and corrected outputs were kept in the source project and are
excluded here.

## Main finding

The poor apparent PN convergence was caused by a coordinate mutation combined
with a compensating correction, numerical travel-time error, and a mismatch
between finite-distance and infinite-distance observers. The 2PN coefficient
in the original distant-observer formula is consistent with harmonic
coordinates; it was not the main bug.

For the original orbital parameters and sampling, an independent exact
Schwarzschild null-geodesic quadrature gives these maximum absolute residuals.
Each residual has its first sample subtracted, exactly as in `compare_delays`.
Both PN and exact calculations use the same observer at 8 kpc.

| Orbital period | After 1PN | After 2PN | Reduction |
| --- | ---: | ---: | ---: |
| 0.1 yr | 0.190223 s | 0.00564553 s | 33.7 |
| 0.3 yr | 0.0890695 s | 0.00133853 s | 66.5 |
| 1.0 yr | 0.0393372 s | 0.000272481 s | 144.4 |

The original stored grids have maxima 0.410395882 s and 0.295512855 s.
The copied plotting code applied `gaussian_filter(abs(residual), sigma=2)`,
so the PDF peak was smaller than the actual stored maximum.

Both complete 100-by-100 grids were regenerated using the corrected shooting
pipeline. Their global maxima are 0.190222800 s and 0.00564552848 s. Both
unsmoothed PDFs were rendered and visually checked.

## 1. Coordinate mutation and double correction

`numerics/trans_3d.py` assigned `r = trajectory['r']`, then
executed `r -= 1`. NumPy therefore modified the original trajectory, replacing
the Schwarzschild areal radius with the harmonic radius. `numerics/trans.py`
had the same bug.

In units G=c=M=1, let the original areal radius be s and let h=s-1 be the
harmonic radius. The original comparison did this:

1. Evaluate the PN formula at harmonic radius h.
2. Accidentally shoot the exact photon from areal radius h, whose harmonic
   radius is actually h-1.
3. Add `harmonic_term = -tM*z/r` to the PN delay, even though the Cartesian
   position was already harmonic.

The extra term happens to compensate the leading Romer shift introduced by
the mutation. This hides what would otherwise be a tens-of-seconds error.
It does not compensate the Shapiro shift:

```text
delta_Shapiro = -2*tM*log((h-1)/h)
              = 2*tM/h + O(tM/h^2).
```

This is a spurious term of the same order as the 2PN propagation correction.
Adding the legitimate 2PN formula cannot remove it. At 0.1 yr, evaluating the
old, inconsistent formulas with the independent exact solver gives maxima
0.409377 s (1PN) and 0.235559 s (2PN), reproducing the main effect.

Fix: make the radius conversion non-mutating, and remove the redundant
`harmonic_term` in `validation/compare_light_delays.py` and the corresponding
compensation in `models/sph_timing_numerical.py`.

## 2. Numerical travel-time error

The previous integrator computed `t_end - t_start - D_nat`, with
`D_nat ~ 3.89e10 M`. At this mass, one double-precision spacing at that scale
is about 0.000162 s. Integration and shooting endpoint errors make the actual
error larger; tightening `rtol` alone does not make a subtraction at this
scale an accurate small delay.

The largest original 2PN pixel is at period 0.1097498765 yr, sampling label
0.45. Its stored residual is 0.295512855 s. The exact prediction using the
same erroneous coordinate conventions is 0.192696717 s, leaving a numerical
artifact of 0.102816138 s at that pixel, relative to the reference sample.

Fix: integrate the retarded quantity `t-r`. On the outgoing portion,
`dt/dlambda - dr/dlambda` is evaluated by rationalizing the difference, so
the integrator never subtracts two nearly equal velocities. Terminate on
the observer sphere `r=D_nat` and return the accumulated value minus the
source radius. The shooting direction is still determined by the full
geodesic integration.

The spherical shooting solve now scales the flight parameter and residuals,
uses the actual source-observer vector as its initial guess, and checks the
endpoint residual. A failed solve no longer silently returns an unbent ray.

## 3. Same observer in both calculations

The old analytic formula placed the observer at infinity; the numerical
observer was at 8 kpc. The leading finite-distance correction is geometric:

```text
delta_finite ~ (x^2+y^2)/(2*D*c).
```

After the same first-sample alignment, the exact finite-minus-infinite
differences reach 0.484 ms at 0.1 yr, 2.060 ms at 0.3 yr, and 10.171 ms at
1 yr. The last of these is much larger than the true 2PN residual.

`analytic_romer_shapiro_delay` now defaults to the same observer as the
shooting calculation, and accepts `observer_distance=np.inf` to evaluate
the distant-observer limit. `pn_order=1` or `2` is explicit.

For harmonic source radius r, harmonic observer radius d, mu=z/r, and
R=sqrt(d^2+r^2+2*d*r*mu), the finite-endpoint formula used is:

```text
T0 = (R-d)/c
T1 = 2*tM*log((r+d+R)^2 / (2*r*d*(1-mu)))
T2 = tM*m * {R/(r*d) * [15/4*acos(-mu)/sqrt(1-mu^2) - 4/(1-mu)]
             - [2+mu*(d/r+r/d)]/(4*R)}
```

Here m=GM/c^2 and tM=GM/c^3. This expression follows directly from the
harmonic-coordinate Eq. (69) of Klioner & Zschocke (2010), with all GR
parameters set to one. The final term is already part of that harmonic
formula. It can also be recovered by converting an isotropic 2PM transfer
formula to harmonic endpoints; that is an alternative derivation, not an
extra correction to apply to the paper's formula. In the limit d -> infinity
it gives the original `-mu/(4*r)` contribution.
The numerical baseline is an areal observer radius, so its constant offset
differs from the harmonic baseline; first-sample alignment removes it.

## Why a 0.19-second 1PN residual is plausible

For M=4.3e6 solar masses, tM=21.1796 s. The shortest-period orbit reaches
areal radius 164.016 M, giving m/r_harmonic about 0.00613. The omitted 2PN
propagation term scales as `tM*(m/r)` times a geometry-dependent coefficient,
which is already about 0.13 s before that coefficient and reference-sample
subtraction. Seconds alone are not a measure of PN validity.

At fixed geometry, the omitted term after 1PN scales as 1/r and the omitted
term after 2PN as 1/r^2. The diagnostic independently doubles r from 500 M
to 1000 M to 2000 M at mu=-0.5, 0.2, and 0.5. It obtains error ratios
2.0015-2.0129 after 1PN and 3.9928-4.0106 after 2PN. This is the expected
hierarchy. Angular coefficients mean the ratio between successive PN
orders at one orbit is not simply the local value of m/r.

## Independent reference and verification

`validation/reference_schwarzschild_delay.py` solves the Schwarzschild null-ray boundary condition
using radial quadratures, independently of the seven-state shooting ODE.
It determines the turning radius from the exact angular integral and
analytically removes the large distance and logarithm from the time integral.
It handles inward-then-outward and directly outward rays in the weak-field
geometry used here. It is a diagnostic for the primary ray, not a general
multiple-image solver.

Checks include:

- Repeated coordinate conversion must not change the source radius.
- Independent infinite- and finite-observer PN comparisons.
- PN order scaling at fixed source direction.
- Eighteen shooting/quadrature comparisons across 0.1, 0.3, and 1 yr. The
  largest absolute delay discrepancy in these checks was about 4.1 ns.
- The exact radial Schwarzschild travel time at observer radii 1e4 M and
  4e10 M.
- Every pixel of both corrected maps checked against quadrature: the maximum
  residual disagreement was 3.26e-7 s (0.326 microseconds). This is the measured
  full-grid accuracy; the smaller 18-point error above is not a global bound.

Reproduction commands from the `ParaEsti/` directory:

```bash
python -m validation.reference_schwarzschild_delay --shoot
python -m validation.compare_light_delays --pn-order 1
python -m validation.compare_light_delays --pn-order 2
python -m validation.reference_schwarzschild_delay --verify-maps
python -m validation.plot_delay_maps
```

## Interpretation and scope

Both methods evaluate light propagation from the same fully relativistic
emission trajectory. This tests truncation of the light-transfer formula;
it does not compare a fully PN orbital-and-timing model against a fully GR
model. Einstein-delay and PN orbital-evolution differences are outside this
comparison.

The original sampling is retained to allow comparison with the old data.
Its label is `(f_Kepler+pi)/(2*pi)`, with the derived Kepler coordinate times
fed to a proper-time orbit integrator. It is not uniform relativistic true
anomaly or argument of latitude, and does not start at the ascending node.
The corrected figures and HDF5 metadata make that distinction explicit.

The unused linear-detrending helper also multiplied the fitted trend by x
again; that typo is fixed but did not cause these heatmap discrepancies.

The scientific validation here is for Schwarzschild with the supplied
parameters. Kerr, nonzero RZ deformations, Fisher inference, and a revised
orbital phase-sampling prescription have not been validated by this study.

## Follow-up: finite PN expression and a strictly infinite observer

The finite-observer change is consistent through the stated 2PN order in
Schwarzschild. It follows directly from the harmonic-coordinate Eq. (69) of
Klioner & Zschocke (2010). The original paper already uses harmonic gauge,
as does the distant-observer formula used here. The
isotropic-to-harmonic calculation below is an equivalent alternative
derivation and does not introduce another correction to the paper's result.
When using that alternative derivation, both endpoints must be transformed.

Write the harmonic radii as r and d and the isotropic radii as rho_A and
rho_B. Through the required order,

```text
rho_A = r - m^2/(4*r) + O(m^4/r^3)
rho_B = d - m^2/(4*d) + O(m^4/d^3).
```

For R=sqrt(r^2+d^2+2*r*d*mu), changing the endpoint radii changes the flat
travel-time term by

```text
delta_R/c = -(m^2/(4*c*R)) * [2 + mu*(d/r + r/d)].
```

This is exactly the `gauge` term in `analytic_romer_shapiro_delay`. Changes
to the first-order Shapiro term from these O(m^2) radius shifts only enter
at O(m^3), beyond 2PN propagation accuracy.

An additional numerical check uses genuinely finite harmonic radii r=200 M,
d=500 M, then doubles and quadruples both. For mu=-1, -0.5, 0.2, and 0.5,
the error ratios are 2.0015-2.0376 after 1PN and 3.9466-4.0075 after 2PN.
The mu=-1 case is also checked against the elementary exact radial travel
time. This checks the finite-distance coefficients where endpoint effects
are large, rather than relying only on the almost-infinite 8 kpc geometry.
The angular expression now evaluates its removable theta=0 singularity with
`1/sinc(theta/pi)`, so an outward radial source is supported.

### First-integral reference

Yes: the independent reference uses conserved photon energy and angular
momentum. In the geodesic plane and G=c=M=1,

```text
A(r) = 1 - 2/r
dt/dlambda = E/A(r)
dphi/dlambda = L/r^2
(dr/dlambda)^2 = E^2 - A(r)*L^2/r^2.
```

With b=L/E and Q=1-b^2*A(r)/r^2, it integrates

```text
|dphi/dr| = b/(r^2*sqrt(Q))
|dt/dr|   = 1/(A(r)*sqrt(Q)).
```

The turning radius satisfies b^2=rp^2/A(rp). A scalar root solve determines
rp, and hence b, by matching the angular separation of the same emitter and
observer. The incoming and outgoing radial legs are combined according to
the ray branch. This is an exact Schwarzschild calculation, with no PN
expansion; the quadrature uses different equations and a different boundary
solver from the original second-order shooting implementation.

### Infinity limit

The total coordinate flight time diverges at infinity, and subtracting D
alone still leaves a logarithmic divergence. The finite quantity used is

```text
F_infinity = lim(D -> infinity) [T(D) - D - 2*log(2*D)]
```

in natural units. In physical units the subtractions are D/c and
2*(GM/c^3)*log(2*D/(GM/c^2)). Their emitter-independent normalization is
irrelevant after subtracting the residual at the reference orbital sample.

The first-integral quadrature evaluates this limit directly by analytically
subtracting the divergent radial terms and compactifying the remaining
integration interval. It does not approximate infinity with a very large
floating-point number.

Two complete 100-by-100 grids now use this exact infinite-observer reference
and the original distant-observer harmonic PN formula, with the coordinate
mutation and redundant harmonic correction removed:

| Grid | Maximum absolute residual |
| --- | ---: |
| `heatmap_1pn_infinity.h5` | 0.190222800756 s |
| `heatmap_2pn_infinity.h5` | 0.005645529030 s |

Thus the recovered PN hierarchy also holds without using the finite-observer
PN modification. These infinity grids use the first-integral reference;
they are not direct integrations of the shooting ODE out to infinity.

### Shooting verification and convergence to infinity

The shooting tests use the original second-order geodesic equations with
the corrected coordinate handling, shooting solve, and retarded-time delay
accumulation. They do not claim that the original unmodified subtraction
`t_end-D` achieved the following accuracy.

- Earlier full 8 kpc grid: all 10,000 emission points were compared against
  first-integral quadrature. The maximum aligned delay disagreement was
  0.326 microseconds.
- New distance test: 18 emission points across periods 0.1, 0.3, and 1 yr,
  at each of 8, 16, and 32 kpc. The largest absolute shooting-versus-quadrature
  disagreement at matching finite endpoints was 4.55 ns.
- Since F(D)=F_infinity+a/D+O(D^-2), form 2*F(2D)-F(D). Both the 8/16 kpc
  and 16/32 kpc extrapolations were checked at all 18 emission points.
  The largest absolute disagreement with the exact infinity reference was
  5.53 ns. This is a sampled convergence check, not a bound for the entire
  grid at infinity.

For the six tested emission phases at a 1 yr period, the maximum aligned
finite-minus-infinite delay is 10.1659 ms at 8 kpc, 5.08296 ms at 16 kpc,
and 2.54148 ms at 32 kpc. This confirms the leading 1/D dependence.

The report, equations, and numeric results distinguish solver agreement
(nanoseconds to sub-microseconds) from PN truncation residuals (milliseconds
to tenths of a second).

Reproduce the finite-PN checks, shooting extrapolation, and infinity grids:

```bash
python -m validation.compare_infinite_observer --maps
```

Results are also recorded in `debug_observer_infinity.json` in the source
project. The finite observer remains the default of
`validation/compare_light_delays.py`; the separate diagnostic above implements
and verifies the infinity comparison.

## Source check: Klioner & Zschocke (2010)

Source: [DOI 10.1088/0264-9381/27/7/075015](https://doi.org/10.1088/0264-9381/27/7/075015),
*Numerical versus analytical accuracy of the formulae for light propagation*.
The corresponding preprint is
[arXiv:1001.2133v2](https://arxiv.org/abs/1001.2133v2).

Section 2 is explicitly about Schwarzschild null geodesics in harmonic
coordinates. Equation (1) imposes the harmonic condition, and Eq. (2) gives
the exact harmonic metric. Its angular part has areal radius x+m, so the
paper's radial coordinate x is the harmonic radius h=s-m used in this code.

Section 2.3's phrase "isotropic condition" refers to the null condition
g_ab*k^a*k^b=0, Eq. (8). It does not indicate a change to isotropic spatial
coordinates. The distinction between isotropic and harmonic coordinate
systems remains as explained above.

The finite-endpoint time-transfer formula is Eq. (69), Section 6.2 (PDF
page 17 in the inspected version). Set alpha=beta=gamma=epsilon=1, let
x0=r be the source's harmonic radius, x1=d the observer's harmonic radius,
and set the observer vector to (0,0,-d). With mu=z/r,

```text
R^2 = r^2+d^2+2*r*d*mu
|x1 cross x0|^2 = r^2*d^2*(1-mu^2)
delta(x1,x0) = acos(-mu).
```

The three second-order length contributions in Eq. (69) reduce to

```text
enhanced term: -4*m^2*R/[r*d*(1-mu)]
endpoint term: -m^2/[4*R] * [2+mu*(d/r+r/d)]
angular term:  (15/4)*m^2*R/(r*d) * acos(-mu)/sqrt(1-mu^2).
```

Dividing by c reproduces the implemented finite-endpoint expression.
SymPy simplification of the paper's enhanced and endpoint terms minus
their implemented expressions returned exactly zero for each.

Taking d -> infinity gives the second-order time contribution

```text
T2 = tM*(m/r) * [-4/(1-mu) - mu/4
                  + (15/4)*acos(-mu)/sqrt(1-mu^2)].
```

This matches the 2PN `Delta_S_DPN + Delta_S_PPN` expression used here.
In particular, `-mu/4` is already in the paper's harmonic formula and must
not be added a second time. The removed `harmonic_term=-tM*mu` was a
different, lower-order redundant term caused by the coordinate-mutation
workaround; its removal remains valid.

The source check changes the explanation and attribution, not the numerical
formula or previously computed results.

## Why the corrected 1PN residual has two unequal peaks

The new diagnostic `validation/analyze_1pn_residual_shape.py` evaluates 1,200 points per orbit at
periods 0.1, 0.3, and 1 yr, using the exact infinity-observer quadrature.
It saves `debug_1pn_shape.png` and `debug_1pn_shape.json`. The signed residual
already has two peaks: taking its absolute value or smoothing is not their
origin. At every twelfth point of the 0.1 yr orbit, the diagnostic reproduces
the existing 100-point infinity grid within 2e-8 s.

The leading omitted contribution is the paper's 2PN term:

```text
Delta_1(f) = T2(f) - T2(reference) + higher orders
T2 = tM*(m/h)*B(mu), mu=z/h
B(mu) = -4/(1-mu) - mu/4 + (15/4)*acos(-mu)/sqrt(1-mu^2).
```

Here h is the harmonic radius. The exact numerical identity
`Delta_1 - Delta_2 = T2 - T2(reference)` is also checked. For 0.1 yr,
the maximum remainder after this leading shape prediction is 0.005646 s.

The factor 1/h grows near periastron, but B(mu) is strongly suppressed near
the maximum positive mu (the superior-conjunction direction, since the
observer is on negative z). At inclination 36 degrees, mu reaches
sin(36 degrees)=0.5878. B falls from 1.8905 at mu=0 to about 0.3428
there. The negative enhanced term and positive angular term nearly cancel.
The product B(mu)/h consequently has a dip and two flanking maxima for this
orbit. This is a property of the sum; the individual coordinate-dependent
terms are not separate observables.

For the 0.1 yr corrected orbit, the dense-grid extrema are:

| Feature | Nominal f_K (deg) | Angle from actual periastron (deg) | Aligned residual (s) |
| --- | ---: | ---: | ---: |
| First peak | -83.1 | -94.31 | 0.069538 |
| Intervening dip | -18.6 | -45.70 | 0.015926 |
| Second peak | 56.4 | 33.99 | 0.190340 |

The small change from the earlier 0.190223 s grid maximum is due to denser
phase sampling, not a change to the calculation.

The asymmetry has two sources. First, the fixed observer breaks reflection
symmetry about an arbitrarily oriented periastron. On a Kepler ellipse,

```text
h(f) = a*(1-e^2)/(1+e*cos(f))
mu(f) = sin(i)*sin(omega+f)
mu(f)-mu(-f) = 2*sin(i)*cos(omega)*sin(f).
```

Although h is even in f, mu is generally not. Here omega=128.571 degrees.
The two sides therefore have different angular coefficients. A control
using a Kepler ellipse retains unequal peaks at -90.36 and 37.08 degrees,
so relativistic orbital precession is not required for this effect.
Setting omega=90 degrees at the same inclination produces equal peaks
at +/-62.64 degrees, symmetric to roundoff. A face-on control has mu=0,
so B is constant and only one peak remains, at periastron.

Second, the current horizontal coordinate is a nominal Kepler anomaly,
whose Kepler-derived time is passed to the proper-time geodesic integrator.
It does not locate the exact relativistic periastron at f_K=0. Solving
dr/dtau=0 with an incoming-to-outgoing crossing gives:

| Period (yr) | Actual periastron's nominal f_K (deg) |
| --- | ---: |
| 0.1 | 29.4163 |
| 0.3 | 14.5296 |
| 1.0 | 6.5505 |

The initialization from Kepler elements, relativistic orbital evolution,
and the time-parameter mismatch all enter this label discrepancy. Measuring
angle from the actual periastron removes the zero-point ambiguity but does
not restore symmetry for the existing viewing orientation. The diagnostic
does not modify the production trajectory or original HDF5/PDF outputs.

Reproduce with:

```bash
python -m validation.analyze_1pn_residual_shape
```
