# Paper Analysis Code

This repository contains the essential parameter-estimation and timing code
for the ParaEsti, EMd, and EDGB analyses.

## Projects

- `ParaEsti/` contains parameter-estimation sweeps and timing-accuracy checks.
- `EMd/` contains the EMd model estimation and scan scripts.
- `edgb/` contains the EDGB model estimation and scan scripts.

Each project retains its `analysis/`, `models/`, `numerics/`, and `utils/`
modules. The top-level Python scripts in each project are the analysis drivers.
Run them from the project directory so their existing imports work. For example:

```bash
cd ParaEsti
python run.py
```

The numerical routines use geometrized units with `G = c = M = 1`. Analysis
drivers create HDF5 result files in the current working directory. Result data,
plots, interpreter caches, archived experiments, and HPC-specific test scripts
are not included.

## Setup

Install the dependencies with:

```bash
python -m pip install -r requirements.txt
```

The source folders did not record exact dependency versions. Python 3.11
through 3.13 were used in the source environments.

## Timing validation

From the `ParaEsti/` directory, run the following scripts to reproduce the
orbit-invariant and timing-residual checks:

```bash
python check_invariant_drift.py
python check_timing_residuals.py
```

The EDGB folder contained an unfinished shooting-method prototype with invalid
Python syntax and no callers. That prototype is omitted.
