# RZ Timing Model

This repository contains the code accompanying the paper's timing model in
the Rezzolla-Zhidenko (RZ) metric. It computes pulse time-of-arrival (TOA)
predictions for compact-object binaries and uses the resulting timing signals
for parameter estimation.

## Model

The timing pipeline combines relativistic orbital motion with propagation
delays. Depending on the selected model, the delay includes the Einstein,
Romer, RZ-parameterized Shapiro, and gauge terms. The implementation supports
both spherical and axisymmetric RZ cases, as well as the corresponding
fiducial Kerr/Schwarzschild limits.

The numerical routines use geometrized units with `G = c = M = 1`. The timing
model builds a coordinate-time to TOA spline and evaluates pulse numbers at
observed arrival times. Fisher-matrix scripts then estimate uncertainties for
orbital, timing, and RZ-metric parameters.

## Repository layout

- `ParaEsti/` contains the main parameter-estimation sweeps and timing
  validation scripts for the generic RZ model.
- `EMd/` contains the companion EMd model runs.
- `edgb/` contains the companion EDGB model runs, including light-propagation
  routines.
- Each project keeps its `analysis/`, `models/`, `numerics/`, and `utils/`
  modules together so it can be run independently.

In `ParaEsti/`, the main timing implementation is in
`models/axis_timing.py` and `models/sph_timing.py`. Their orbital and coordinate
transformations are in `numerics/`, and the RZ parameter containers are in
`utils/params.py`.

## Null-geodesic validation

Numerical null-geodesic light propagation and finite-observer delay checks are
included under `ParaEsti/numerics/` and `ParaEsti/validation/`. For the
Schwarzschild system with an observer at 8 kpc, the corrected 100 by 100 maps
have peak PN-truncation residuals of 0.1902 s at 1PN and 5.646 ms at 2PN.
Independent Schwarzschild quadrature agrees with the numerical shooting
calculation to within 0.326 microseconds across those maps. The Kerr
comparison at infinity has a peak residual of 4.002 ms. The peak residuals
measure PN truncation, while the quadrature comparison measures numerical
accuracy. The validation README documents the commands and reference checks.

## Setup

Install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

The source folders did not record exact dependency versions. Python 3.11
through 3.13 were used in the source environments.

## Running the code

Run scripts from the relevant project directory so the existing imports work.
For example, to run the primary ParaEsti sweep:

```bash
cd ParaEsti
python run.py
```

The other ParaEsti drivers explore specific spherical or axisymmetric RZ
parameters. The EMd and EDGB drivers follow the same pattern:

```bash
cd EMd
python emd_axis_line.py

cd ../edgb
python edgb_line.py
```

Model runners write HDF5 result files in the current working directory. The
ParaEsti validation checks write timestamped results under `ParaEsti/results/`:

```bash
cd ParaEsti
python check_invariant_drift.py
python check_timing_residuals.py
```

Numerical light-propagation validation commands are documented in
`ParaEsti/validation/README.md`.

Generated data, plots, interpreter caches, archived experiments, and
HPC-specific test scripts are excluded from the repository. The unreferenced
`spin06` text tables from the source folders are also omitted.

## Scope note

The source EDGB folder contained an unfinished shooting-method prototype with
invalid Python syntax and no callers. It is not included in this curated copy.
