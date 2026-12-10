"""Check the actual run_axis.py fiducial orbit for five coordinate years.

Run with:
    conda run --no-capture-output -n pycode python check_invariant_drift.py

Uses the same geodesic module as models/axis_timing.py and its current
DOP853 default. All metric coefficients stay at the run_axis.py values;
there is no parameter sweep. Each run creates a new directory under results/.

The HDF5 file stores the trajectory, invariants, signed relative E/Lz drifts,
normalization residual (u.u + 1), and normalization drift (u.u - u0.u0).
The figure plots magnitudes; exact zeros are omitted on the logarithmic axes.
Diagnostics use accepted solver steps, plus the interpolated terminal event,
without t_eval resampling or renormalizing the evolved four-velocity.
"""

import csv
from datetime import datetime
from pathlib import Path
from time import perf_counter

import h5py
import matplotlib
import numpy as np
import scipy

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from numerics import axis_orbit_motion_jit_full_para as om
from numerics import trans
from utils.constant import C_SPEED, G_NEWTON, SEC, yr
from utils.params import Parameters

DURATION_YEARS = 5.0
SOLVER = {"method": "DOP853", "rtol": 1e-14, "atol": 1e-17}


def fiducial_parameters():
    """Copy run_axis.py's fiducial point, including its fixed metric."""
    return Parameters.from_values(
        case="axis_rz-lp",
        M=4.3e6,
        A=0.6,
        lam=np.pi / 3,
        eta=5 * np.pi / 9,
        Pb=0.5,
        e=0.8,
        i=np.pi / 5,
        omega=5 * np.pi / 7,
        Omega=0.0,
        sigma=-np.pi / 3,
        N0=0.0,
        nu=2.0 / SEC,
        dnu=1e-15 / SEC**2,
        ddnu=0.0,
        epsilon=0.0,
        a0=0.0,
        a1=0.0,
        a2=0.0,
        b0=0.0,
        b1=0.0,
        b2=0.0,
        epsilon0=0.1111111111111111,
        a20=0.12345679012345677,
        a00=0.0,
        b00=0.0,
        a01=0.0,
        a21=0.0,
        w01=0.0,
        w21=0.0,
        b01=0.0,
        b21=0.0,
    )


def metric_components(r, theta, params):
    """Return g_tt, g_tphi, g_rr, g_theta_theta, g_phi_phi in G=c=M=1.

    This is the metric in axis_orbit_motion_jit_full_para.get_dt_particle,
    simplified only by fixing the fiducial zero coefficients. It is not the
    dedicated exact-Kerr metric. Scalars and arrays are both supported.
    """
    a = params["A"]
    epsilon = params["epsilon0"]
    r_horizon = 2 / (1 + epsilon)
    x = r_horizon / r
    sin2, cos2 = np.sin(theta) ** 2, np.cos(theta) ** 2
    sigma = 1 + a**2 * cos2 / r**2
    w = 2 * a / r**2
    n2 = (1 - x) * (1 - epsilon * x + (-epsilon + a**2 / r_horizon**2) * x**2)
    k2 = 1 + (a**2 / r**2 - params["a20"] * x**3 * cos2) / sigma + a * w / (r * sigma)
    return (
        (-n2 + w**2 * sin2 / sigma**2) / k2,
        -r * w * sin2 / sigma,
        sigma / n2,
        r**2 * sigma,
        r**2 * k2 * sin2,
    )


def invariants(state, params):
    """Evaluate all three invariants with one metric evaluation per state."""
    gtt, gtp, grr, gth, gpp = metric_components(state[1], state[2], params)
    ut, ur, uth, uph = state[4:8]
    energy = -(gtt * ut + gtp * uph)
    angular_momentum = gtp * ut + gpp * uph
    norm = gtt * ut**2 + 2 * gtp * ut * uph + grr * ur**2 + gth * uth**2 + gpp * uph**2
    return np.array([energy, angular_momentum, norm])


def check_invariant_evaluation(geodesic, params):
    """Check metric/RHS consistency away from the weak-field fiducial orbit."""
    zero_names = ("a00", "b00", "a01", "a21", "w01", "w21", "b01", "b21")
    if any(params[name] != 0 for name in zero_names):
        raise ValueError(
            "The simplified diagnostic metric requires fiducial zero coefficients."
        )
    probe = np.array([0.0, 20.0, 0.9, 0.3, 1.1, -0.01, 0.001, 0.002])
    rhs = geodesic._rhs(0.0, probe)
    # Complex-step directional derivatives of exact invariants must vanish.
    rates = invariants(probe.astype(complex) + 1e-20j * rhs, params).imag / 1e-20
    np.testing.assert_allclose(rates, 0.0, rtol=0.0, atol=1e-13)


def save_results(output_dir, p, params, solution, elapsed_seconds, t_mass_years):
    values = invariants(solution.y, params)
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(solution.y)):
        raise RuntimeError("The integration produced non-finite states or invariants.")
    energy, lz, norm = values
    if energy[0] == 0.0 or lz[0] == 0.0:
        raise ValueError("Relative drift requires nonzero initial E and Lz.")
    arrays = {
        "tau_M": solution.t,
        "t_years": (solution.y[0] - solution.y[0, 0]) * t_mass_years / yr,
        "state": solution.y,
        "E": energy,
        "L_z": lz,
        "norm": norm,
        "relative_E_drift": (energy - energy[0]) / abs(energy[0]),
        "relative_L_z_drift": (lz - lz[0]) / abs(lz[0]),
        "norm_residual": norm + 1.0,
        "norm_drift": norm - norm[0],
    }
    np.testing.assert_allclose(
        arrays["t_years"][-1], DURATION_YEARS, rtol=0, atol=1e-12
    )
    summary = {
        "method": SOLVER["method"],
        "rtol_requested": SOLVER["rtol"],
        "rtol_effective": max(SOLVER["rtol"], 100 * np.finfo(float).eps),
        "atol": SOLVER["atol"],
        "duration_years": float(arrays["t_years"][-1]),
        "accepted_steps": len(solution.t) - 1,
        "nfev": solution.nfev,
        "integration_seconds": elapsed_seconds,
        "E_initial": energy[0],
        "L_z_initial": lz[0],
        "norm_initial": norm[0],
        "norm_initial_residual": norm[0] + 1.0,
    }
    for name in (
        "relative_E_drift",
        "relative_L_z_drift",
        "norm_residual",
        "norm_drift",
    ):
        summary[f"max_abs_{name}"] = np.max(np.abs(arrays[name]))
        summary[f"final_{name}"] = arrays[name][-1]

    with h5py.File(output_dir / "invariant_drift.h5", "x") as h5:
        h5.attrs.update(summary)
        h5.attrs["metric"] = "run_axis.py fiducial metric; all coefficients fixed"
        h5.attrs["integrator"] = om.__name__
        h5.attrs["numpy_version"] = np.__version__
        h5.attrs["scipy_version"] = scipy.__version__
        h5.attrs["t_mass_years"] = t_mass_years
        h5.attrs["state_order"] = "t,r,theta,phi,u^t,u^r,u^theta,u^phi"
        h5.attrs["state_units"] = "G=c=M=1; angles in radians; L_z in M"
        h5.attrs["sampling"] = (
            "accepted steps plus interpolated terminal event; no t_eval"
        )
        h5.attrs["solver_message"] = solution.message
        for name, array in arrays.items():
            h5.create_dataset(name, data=array, compression="gzip", shuffle=True)
        for section in ("BH", "Orbit", "Timing", "Option", "axis_rz_metric"):
            h5.create_group(f"parameters/{section}").attrs.update(
                vars(getattr(p, section))
            )
    with (output_dir / "summary.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    return arrays, summary


def plot_drift(output_dir, arrays, summary):
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, layout="constrained")
    panels = (
        ("relative_E_drift", r"$|[E(t)-E(0)]/E(0)|$", "#0072B2"),
        ("relative_L_z_drift", r"$|[L_z(t)-L_z(0)]/L_z(0)|$", "#D55E00"),
        ("norm_residual", r"$|g_{\mu\nu}u^\mu u^\nu+1|$", "#009E73"),
    )
    for ax, (name, label, color) in zip(axes, panels):
        magnitude = np.abs(arrays[name])
        ax.semilogy(
            arrays["t_years"],
            np.where(magnitude > 0, magnitude, np.nan),
            color=color,
            linewidth=0.9,
        )
        ax.axhline(np.finfo(float).eps, color="0.5", linestyle=":", linewidth=0.8)
        ax.set_ylabel(label, fontsize=12)
        ax.grid(True, which="both", alpha=0.2)
        ax.text(
            0.98,
            0.94,
            f"max = {magnitude.max():.3e}   final = {magnitude[-1]:.3e}",
            ha="right",
            va="top",
            transform=ax.transAxes,
            fontsize=10,
            bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"},
        )
    axes[0].set_title(
        "Fiducial invariant drift: DOP853, rtol=1e-14, atol=1e-17\n"
        r"$M=4.3\times10^6\,M_\odot$, $A=0.6$, $P_b=0.5$ yr, $e=0.8$",
        fontsize=13,
    )
    axes[-1].set_xlim(0, DURATION_YEARS)
    axes[-1].set_xlabel("Coordinate time [yr]", fontsize=12)
    fig.suptitle(
        f"Effective rtol = {summary['rtol_effective']:.3e}; "
        f"{summary['accepted_steps']:,} steps; dotted line: float64 epsilon\n"
        f"Initial norm + 1 = {summary['norm_initial_residual']:+.3e}; "
        f"max |norm - initial norm| = {summary['max_abs_norm_drift']:.3e}",
        fontsize=10,
    )
    fig.savefig(output_dir / "invariant_drift.png", dpi=200)
    fig.savefig(output_dir / "invariant_drift.pdf")
    plt.close(fig)


def main():
    p = fiducial_parameters()
    y0, params = trans.get_y0_params_from_parameters(p)
    geodesic = om.Geodesic(y0, params)
    check_invariant_evaluation(geodesic, params)
    t_mass_years = G_NEWTON * p.BH.M / C_SPEED**3
    target_time = y0[0] + DURATION_YEARS * yr / t_mass_years

    def end_of_observation(tau, state):
        return state[0] - target_time

    end_of_observation.terminal = True
    end_of_observation.direction = 1
    print(
        "Integrating the run_axis.py fiducial model for 5 coordinate years...",
        flush=True,
    )
    started = perf_counter()
    solution = geodesic.integrate(
        (0.0, 1.01 * (target_time - y0[0])),
        events=end_of_observation,
        **SOLVER,
    )
    elapsed = perf_counter() - started
    if not solution.success or solution.status != 1 or len(solution.t_events[0]) != 1:
        raise RuntimeError(
            f"Integration did not reach five coordinate years: {solution.message}"
        )
    output_dir = (
        Path(__file__).resolve().parent
        / "results"
        / f"invariant_drift_{datetime.now():%Y%m%d_%H%M%S_%f}"
    )
    output_dir.mkdir(parents=True)
    arrays, summary = save_results(
        output_dir, p, params, solution, elapsed, t_mass_years
    )
    plot_drift(output_dir, arrays, summary)
    print(
        f"Steps: {summary['accepted_steps']:,}; RHS evaluations: {solution.nfev:,}; "
        f"integration: {elapsed:.3f} s"
    )
    for name in (
        "relative_E_drift",
        "relative_L_z_drift",
        "norm_residual",
        "norm_drift",
    ):
        print(
            f"{name:22s} max |.| = {summary[f'max_abs_{name}']:.6e}, "
            f"final = {summary[f'final_{name}']:+.6e}"
        )
    print(f"Saved results and figures to {output_dir}")


if __name__ == "__main__":
    main()
