"""Plot model TOA minus reference TOA at identical integer pulse numbers.

Run in the project directory:
    conda run --no-capture-output -n pycode python check_timing_residuals.py

The four model runs use the actual timing pipeline, its original time
variable, 20,000 table samples/orbit, and DOP853 rtol=1e-14, atol=1e-17.
Only max_step changes: infinity, 80, 40, 20 (proper time in G=c=M=1).
No parameters are fitted, no trend is subtracted, and no noise is added.

Two mpmath Taylor integrations check reference convergence.
They evaluate the same existing geodesic RHS in arbitrary precision, starting
from exactly the same float64 initial state and fixed metric coefficients.
Reference TOAs are evaluated directly at the proper time of each pulse,
without an inverse timing spline. Agreement measures numerical convergence
for this fiducial case, not uncertainty in the physical timing prescription.
"""

import csv
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter
from types import FunctionType, SimpleNamespace
from unittest.mock import patch
import warnings

import h5py
import matplotlib
import mpmath as mp
import numpy as np
from scipy.optimize import brentq

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import check_invariant_drift as drift
from models import axis_timing as timing
from utils.constant import C_SPEED, DAY, SEC, WEEK
from utils.unitsTrans import natural_to_mpc, natural_to_yr

DURATION_YEARS = 5.0
POINTS_PER_ORBIT = 20000
MAX_STEPS = (np.inf, 80.0, 40.0, 20.0)
PARAMETER_ORDER = (
    "epsilon0",
    "A",
    "a20",
    "a00",
    "b00",
    "a01",
    "a21",
    "w01",
    "w21",
    "b01",
    "b21",
)
REFERENCE_SETTINGS = (
    {"digits": 30, "tolerance": "1e-22", "degree": 25},
    {"digits": 40, "tolerance": "1e-28", "degree": 35},
)


def model_table(p, max_step):
    original_integrate = timing.om.Geodesic.integrate
    calls = []

    def integrate(geodesic, t_span, **kwargs):
        solution = original_integrate(geodesic, t_span, max_step=max_step, **kwargs)
        if not solution.success:
            raise RuntimeError(solution.message)
        calls.append(solution.nfev)
        return solution

    started = perf_counter()
    with patch.object(timing.om.Geodesic, "integrate", integrate):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="At least one element of `rtol` is too small.*"
            )
            table = timing.table_T_toa(p, toa_max=DURATION_YEARS, ppo=POINTS_PER_ORBIT)
    return table, {
        "max_step_M": float(max_step),
        "nfev": sum(calls),
        "wall_seconds": perf_counter() - started,
    }


def proper_time_of_pulse(pulse, p):
    """Stable inverse of N(tau) = N0 + nu*tau + dnu*tau**2/2, in years."""
    phase = mp.mpf(int(pulse)) - mp.mpf(p.Timing.N0)
    frequency, derivative = mp.mpf(p.Timing.nu), mp.mpf(p.Timing.dnu)
    return 2 * phase / (frequency + mp.sqrt(frequency**2 + 2 * derivative * phase))


def reference_arrival_time(state, p):
    """The current model's t + Romer + 1PN Shapiro, in years."""
    radius, theta, phi = state[1:4]
    radius_mpc = (radius - 1) * mp.mpf(natural_to_mpc(1, p.BH.M))
    lam = mp.mpf(p.BH.lam)
    z = radius_mpc * (
        -mp.sin(lam) * mp.sin(theta) * mp.cos(phi) + mp.cos(lam) * mp.cos(theta)
    )
    mass_time = mp.mpf(natural_to_yr(1, p.BH.M))
    # b00 is zero at this fixed fiducial point, so its 1PN coefficient is 2.
    shapiro = -2 * mass_time * mp.log(radius_mpc - z)
    return state[0] * mass_time + z / mp.mpf(C_SPEED) + shapiro


def check_reference_rhs(y0, params, p):
    """Ensure the arbitrary-precision backend evaluates the existing RHS."""
    with mp.workdps(40):
        backend = SimpleNamespace(sin=mp.sin, cos=mp.cos, array=lambda values: values)
        rhs = FunctionType(drift.om.geodesic_rhs.py_func.__code__, {"np": backend})
        arguments = [mp.mpf(params[name]) for name in PARAMETER_ORDER]
        mp_state = [mp.mpf(float(value)) for value in y0]
        actual = np.array([float(v) for v in rhs(mp.mpf(0), mp_state, *arguments)])
        expected = drift.om.Geodesic(y0, params)._rhs(0.0, y0)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-20)
        # Check the direct reference TOA formula against the production pipeline.
        trajectory = dict(
            zip(
                (
                    "t",
                    "r",
                    "theta",
                    "phi",
                    "dt_dtau",
                    "dr_dtau",
                    "dtheta_dtau",
                    "dphi_dtau",
                ),
                y0[:, None].copy(),
            )
        )
        trajectory["tau"] = np.zeros(1)
        position, _, coordinate_time, _ = drift.trans.get_IJK_from_trajectory(
            trajectory, p
        )
        radius, z = np.linalg.norm(position, axis=0), position[2]
        expected_toa = (
            coordinate_time
            + z / C_SPEED
            - 2 * natural_to_yr(1, p.BH.M) * np.log(radius - z)
        )
        np.testing.assert_allclose(
            float(reference_arrival_time(mp_state, p)),
            expected_toa[0],
            rtol=1e-14,
            atol=1e-18,
        )


def reference_toas(pulses, p, y0, params, settings):
    """Integrate at high precision; return TOAs as decimal strings."""
    started = perf_counter()
    with mp.workdps(settings["digits"]):
        backend = SimpleNamespace(sin=mp.sin, cos=mp.cos, array=lambda values: values)
        original_rhs = FunctionType(
            drift.om.geodesic_rhs.py_func.__code__, {"np": backend}
        )
        arguments = [mp.mpf(params[name]) for name in PARAMETER_ORDER]
        state = [mp.mpf(float(value)) for value in y0]
        mass_time = mp.mpf(natural_to_yr(1, p.BH.M))
        # Scale the independent variable so the Taylor solver can use its
        # natural step range while integrating a span of millions of M.
        scale = mp.mpf(100000)
        calls = 0

        def rhs(scaled_tau, current_state):
            nonlocal calls
            calls += 1
            return [
                scale * value
                for value in original_rhs(
                    scaled_tau * scale,
                    current_state,
                    *arguments,
                )
            ]

        solution = mp.odefun(
            rhs,
            mp.mpf(0),
            state,
            tol=mp.mpf(settings["tolerance"]),
            degree=settings["degree"],
        )
        toas, proper_times = [], []
        for index, pulse in enumerate(pulses):
            tau_years = proper_time_of_pulse(pulse, p)
            current_state = solution(tau_years / mass_time / scale)
            toas.append(
                mp.nstr(reference_arrival_time(current_state, p), settings["digits"])
            )
            proper_times.append(mp.nstr(tau_years, settings["digits"]))
            if (index + 1) % 26 == 0 or index + 1 == len(pulses):
                print(
                    f"  reference {settings['digits']} digits: {index + 1}/{len(pulses)} "
                    f"epochs, {perf_counter() - started:.1f} s",
                    flush=True,
                )
    return (
        toas,
        proper_times,
        {**settings, "nfev": calls, "wall_seconds": perf_counter() - started},
    )


def model_toas(table, targets):
    """Invert the actual production tau(TOA) spline at each pulse time."""
    result = []
    values_at_knots = table(table.x)
    if not np.all(np.diff(values_at_knots) > 0):
        raise RuntimeError("The inverse timing table is not monotonic.")
    for target in targets:
        index = np.searchsorted(values_at_knots, target)
        if index == 0 or index == len(table.x):
            raise ValueError("A pulse lies outside the timing table.")
        result.append(
            brentq(
                lambda toa: table(toa) - target,
                table.x[index - 1],
                table.x[index],
                xtol=np.nextafter(0.0, 1.0),
                rtol=4 * np.finfo(float).eps,
            )
        )
    return np.array(result)


def plot_results(output_dir, reference_toa, residuals, summaries):
    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
    with plt.rc_context(
        {
            "text.usetex": False,
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "stix",
            "axes.labelsize": 25,
            "axes.labelweight": "bold",
            "axes.labelpad": 8,
            "xtick.labelsize": 25,
            "ytick.labelsize": 25,
        }
    ):
        fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
        for cap, residual, color, summary in zip(
            MAX_STEPS, residuals, colors, summaries
        ):
            label = (
                r"Default: $\mathrm{max\_step}=\infty$"
                if np.isinf(cap)
                else rf"$\mathrm{{max\_step}}={cap:g}\,M$"
            )
            ax.plot(
                reference_toa,
                residual * 1e6,
                ".-",
                color=color,
                markersize=2.5,
                linewidth=0.8,
                label=f"{label}; max = {summary['max_abs_seconds'] * 1e6:.3g} µs",
            )
        ax.axhline(0, color="0.5", linewidth=0.7)
        ax.set_ylabel(r"Residual [$\mu s$]")
        ax.set_xlabel(r"Reference arrival time [yr]")
        ax.set_xlim(0, DURATION_YEARS)
        ax.minorticks_on()
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.tick_params(which="major", length=8)
        ax.tick_params(which="minor", length=4)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=18, loc="best")
        fig.savefig(output_dir / "timing_residuals.png", dpi=200)
        fig.savefig(output_dir / "timing_residuals.pdf")
        plt.close(fig)


def main():
    output_dir = (
        Path(__file__).resolve().parent
        / "results"
        / f"timing_residuals_{datetime.now():%Y%m%d_%H%M%S_%f}"
    )
    output_dir.mkdir(parents=True)
    p = drift.fiducial_parameters()
    y0, params = drift.trans.get_y0_params_from_parameters(p)
    check_reference_rhs(y0, params, p)
    tables, run_settings = [], []
    for cap in MAX_STEPS:
        print(f"Building model table: max_step={cap:g} M...", flush=True)
        table, stats = model_table(p, cap)
        tables.append(table)
        run_settings.append(stats)
        print(
            f"  completed in {stats['wall_seconds']:.2f} s; nfev={stats['nfev']:,}",
            flush=True,
        )

    weekly = np.arange(0, DURATION_YEARS, WEEK)[:260] + DAY
    clock = tables[0](weekly)
    pulses = np.rint(
        p.Timing.N0 + p.Timing.nu * clock + 0.5 * p.Timing.dnu * clock**2
    ).astype(np.int64)
    if not np.all(np.diff(pulses) > 0):
        raise RuntimeError("Pulse numbers must increase strictly.")
    reference_runs, reference_stats = [], []
    for settings in REFERENCE_SETTINGS:
        print(f"Integrating reference at {settings['digits']} digits...", flush=True)
        toas, proper_times, stats = reference_toas(pulses, p, y0, params, settings)
        reference_runs.append(toas)
        reference_stats.append(stats)
        # Preserve each expensive reference calculation as soon as it finishes.
        (output_dir / f"reference_{settings['digits']}digits.json").write_text(
            json.dumps(
                {
                    "pulse_numbers": pulses.tolist(),
                    "proper_time_years": proper_times,
                    "toa_years": toas,
                    "settings": stats,
                },
                indent=2,
            )
            + "\n",
        )

    reference_toa = np.array([float(value) for value in reference_runs[-1]])
    targets = np.array([float(value) for value in proper_times])
    predictions = np.array([model_toas(table, targets) for table in tables])
    with mp.workdps(45):
        reference_difference = np.array(
            [
                float((mp.mpf(a) - mp.mpf(b)) / mp.mpf(SEC))
                for a, b in zip(*reference_runs)
            ]
        )
        residuals = np.array(
            [
                [
                    float((mp.mpf(float(model)) - mp.mpf(reference)) / mp.mpf(SEC))
                    for model, reference in zip(row, reference_runs[-1])
                ]
                for row in predictions
            ]
        )
        # Test the zero-residual identity and sign convention without cancellation.
        anchor = mp.mpf(reference_runs[-1][0])
        np.testing.assert_allclose(
            float(((anchor + mp.mpf(SEC)) - anchor) / mp.mpf(SEC)),
            1.0,
            rtol=0,
            atol=1e-30,
        )
    reference_max = float(np.max(np.abs(reference_difference)))
    if reference_max > 1e-8:
        raise RuntimeError(
            f"The reference has not converged below 10 ns: {reference_max:.3e} s."
        )
    print(f"Reference convergence: max difference = {reference_max:.6e} s", flush=True)

    summaries = []
    for cap, row, stats in zip(MAX_STEPS, residuals, run_settings):
        summary = {
            **stats,
            "rtol_requested": 1e-14,
            "rtol_effective": 100 * np.finfo(float).eps,
            "atol": 1e-17,
            "points_per_orbit": POINTS_PER_ORBIT,
            "max_abs_seconds": float(np.max(np.abs(row))),
            "rms_seconds": float(np.sqrt(np.mean(row**2))),
            "max_fraction_of_1ms": float(np.max(np.abs(row)) / 1e-3),
        }
        summaries.append(summary)
        print(
            f"max_step={cap:g} M: max |residual|={summary['max_abs_seconds']:.6e} s; "
            f"RMS={summary['rms_seconds']:.6e} s",
            flush=True,
        )
    with (output_dir / "summary.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    with h5py.File(output_dir / "timing_residuals.h5", "x") as h5:
        for name, array in (
            ("pulse_numbers", pulses),
            ("nominal_weekly_toa_years", weekly),
            ("reference_toa_years", reference_toa),
            ("proper_time_years", targets),
            ("model_toa_years", predictions),
            ("residual_seconds", residuals),
            ("reference_difference_seconds", reference_difference),
        ):
            h5.create_dataset(name, data=array)
        for name, table in zip(("infinity", "80M", "40M", "20M"), tables):
            group = h5.create_group(f"model_inverse_tables/{name}")
            group.create_dataset("toa_years", data=table.x, compression="gzip")
            group.create_dataset("coefficients", data=table.c, compression="gzip")
        h5.attrs["residual_definition"] = (
            "model TOA(N) minus reference TOA(N); no fitting, detrending, or noise"
        )
        h5.attrs["reference_max_difference_seconds"] = reference_max
        h5.attrs["reference_settings"] = json.dumps(reference_stats)
        h5.attrs["model_settings"] = json.dumps(summaries)
        h5.attrs["time_unit_seconds"] = natural_to_yr(1, p.BH.M) / SEC
        h5.attrs["observation_precision_seconds"] = 1e-3
        h5.attrs["reference_scope"] = (
            "same implemented RHS and initial state; direct t+Romer+1PN Shapiro"
        )
        h5.attrs["float64_toa_resolution_seconds_at_5yr"] = (
            np.spacing(DURATION_YEARS) / SEC
        )
        h5.create_dataset("initial_state", data=y0)
        for section in ("BH", "Orbit", "Timing", "Option", "axis_rz_metric"):
            h5.create_group(f"parameters/{section}").attrs.update(
                vars(getattr(p, section))
            )
    plot_results(output_dir, reference_toa, residuals, summaries)
    print(
        f"Saved data, summaries, reference checks, and figures to {output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
