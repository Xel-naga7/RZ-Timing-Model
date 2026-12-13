# A Numerical Pulsar Timing Model for Testing Supermassive Black Hole Metrics with the Rezzolla-Zhidenko Parametrization

This repository contains a numerical pulsar timing model for systems orbiting
supermassive black holes. The model uses the Rezzolla-Zhidenko (RZ)
parametrization to compute pulse time-of-arrival (TOA) predictions and perform
parameter estimation.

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

- `ParaEsti/` contains the generic RZ timing model, parameter-estimation
  sweeps, and numerical checks.
- `EMd/` contains the companion EMd model runs.
- `edgb/` contains the companion EDGB model runs, including light-propagation
  routines.
- Each project keeps its `analysis/`, `models/`, `numerics/`, and `utils/`
  modules together so it can be run independently.

In `ParaEsti/`, the main timing implementation is in
`models/axis_timing.py` and `models/sph_timing.py`. Their orbital and coordinate
transformations are in `numerics/`, and the RZ parameter containers are in
`utils/params.py`.

`ParaEsti/` also includes numerical photon propagation as an extension of the
analytic delay model. The null-geodesic integrators in `numerics/` handle
spherical and axisymmetric metrics, while `shooting.py` solves for a ray that
reaches the observer. Numerical timing wrappers in `models/` connect these
integrators to the TOA spline interface. The `validation/` modules compare
numerical delays with PN expressions and independent reference calculations.
The standard parameter-estimation drivers continue to use analytic delays.

Run a finite-observer delay comparison from `ParaEsti/` with:

```bash
python -m validation.compare_light_delays --pn-order 1
```

See `ParaEsti/validation/README.md` for plotting, reference checks, and
additional diagnostics. The `ParaEsti/numerics/README.md` documents the
integrator modules.

## Requirements

Python 3.12 or later is required. The package versions used for the calculations
are pinned in `requirements.txt`.

## Setup

Install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```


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

## Citation

Please cite the software release when using the code, and cite the associated
paper when referring to its scientific methods or results.

```bibtex
@misc{Code_Repo_2026,
  author       = {Zhang, Ze},
  title        = {A Numerical Pulsar Timing Model for Testing Supermassive Black Hole Metrics with the Rezzolla-Zhidenko Parametrization},
  year         = {2026},
  version      = {v1.0.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.XXXXXXX},
  url          = {https://github.com/Xel-naga7/RZ-Timing-Model}
}

@unpublished{Zhang2026RZTiming,
  author       = {Zhang, Ze and Shao, Lijing and Hu, Zexin and Yu, Jiang-Chuan},
  title        = {{Testing the black hole metric of Sgr A* with pulsar timing: a Rezzolla-Zhidenko timing model}},
  year         = {2026},
  note         = {Manuscript in preparation}
}
```
