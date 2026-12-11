# Numerical light propagation

These tools compare timing delays from finite-distance null-geodesic
integration with post-Newtonian (PN) delay formulae. The numerical ray is
launched by a shooting solve so it reaches the observer. The spherical solver
integrates the retarded quantity to the observer radius, avoiding subtraction
of two large travel times.

## Delay comparison

Run commands from the `ParaEsti/` directory. The following creates a 100 by
100 period-phase grid for the 1PN and 2PN comparisons:

```bash
python -m validation.compare_light_delays --pn-order 1
python -m validation.compare_light_delays --pn-order 2
```

The generated HDF5 files are named `heatmap_1pn_corrected.h5` and
`heatmap_2pn_corrected.h5`. Reduce `--n-periods` and `--n-phase` for a smaller
grid. Plot a generated map with:

```bash
python -m validation.plot_delay_maps heatmap_1pn_corrected.h5
```

## Reference checks

The independent Schwarzschild quadrature provides a reference for the
spherical null-geodesic results. After generating both corrected HDF5 grids,
compare every grid point with:

```bash
python -m validation.reference_schwarzschild_delay --verify-maps
```

The Kerr comparison uses a separate geodesic calculation at infinity:

```bash
python -m validation.compare_kerr_delays --check
```

The following advanced diagnostics compare finite and infinite observer
limits and analyze the angular shape of the 1PN residual:

```bash
python -m validation.compare_infinite_observer --maps
python -m validation.analyze_1pn_residual_shape
```

## Timing-model wrappers

`models/sph_timing_numerical.py` and `models/axis_timing_numerical.py` connect
the numerical light integrators to the TOA spline interface. The spherical
wrapper is the path used by the delay validation tools. The shooting-based
timing path is computationally expensive and its finite-difference Fisher
derivatives can be noisy, so the standard parameter-estimation drivers
continue to use the analytic timing model.

The source `DELAY_DEBUG_REPORT.md` records the numerical checks and fixes from
the source project. Generated HDF5 maps, plots, and debug outputs are excluded
from this repository.
