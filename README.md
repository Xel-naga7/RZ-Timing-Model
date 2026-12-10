# Paper Analysis Code

This repository contains the essential parameter-estimation and timing code
for the ParaEsti, EMd, and EDGB analyses.

## Projects

- `ParaEsti/` contains parameter-estimation sweeps and timing-accuracy checks.
- `EMd/` contains the EMd model estimation and scan scripts.
- `edgb/` contains the EDGB model estimation and scan scripts.

Each project retains its `analysis/`, `models/`, `numerics/`, and `utils/`
modules. The top-level Python scripts in each project are the analysis drivers.
Run each script from its project directory so its imports work. To start the
ParaEsti parameter sweep, run the following commands.

```bash
cd ParaEsti
python run.py
```

The numerical routines use geometrized units with `G = c = M = 1`. Model
runners generally create HDF5 result files in the current working directory.
The ParaEsti validation checks create timestamped results under
`ParaEsti/results/`. Result data, plots, interpreter caches, archived
experiments, and HPC-specific test scripts are not included. The unreferenced
`spin06` text tables from the source folders are also omitted.

## Setup

Install the dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

The source folders did not record exact dependency versions. Python 3.11
through 3.13 were used in the source environments.

## Timing validation

Run the orbit-invariant and timing-residual checks from `ParaEsti/`.

```bash
python check_invariant_drift.py
python check_timing_residuals.py
```

The EDGB folder contained an unfinished shooting-method prototype with invalid
Python syntax and no callers. That prototype is omitted.
