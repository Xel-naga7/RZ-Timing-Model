"""
Compare analytic and numerical light-propagation delays for one trajectory.
"""

import os
import numpy as np
import h5py
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from tqdm import tqdm

from numerics import sph_light_jit_full_para_finite_observer as sph_light
from numerics import axis_light_jit_full_para as axis_light
from numerics import sph_orbit_motion_3d_jit_full_para as om
from numerics import axis_orbit_motion_jit_full_para as om_axis
from numerics import trans_3d as tr
from numerics import shooting
from utils.constant import *
from utils.params import Parameters


def build_default_parameters() -> Parameters:
    """Return a spherical-light timing setup that is stable for quick testing."""
    return Parameters.from_values(
        case="sph_rz-lp",
        M=4.3e6,
        A=0.6,
        eta=np.pi / 3,
        lam=5 * np.pi / 9,
        Pb=0.5 * yr,
        e=0.8,
        i=np.pi / 5,
        omega=5 * np.pi / 7,
        Omega=0.0,
        sigma=-np.pi / 3,
        N0=0.0,
        nu=2.0 / SEC,
        dnu=1e-15 / SEC / SEC,
        ddnu=0.0,
        epsilon=0.0,
        a0=0.0,
        a1=0.0,
        a2=0.0,
        b0=0.0,
        b1=0.0,
        b2=0.0,
        epsilon0=0.0,
        a20=0.0,
        a00=0.0,
        b00=0.0,
        a01=0.0,
        a21=0.0,
        w01=0.0,
        w21=0.0,
        b01=0.0,
        b21=0.0,
    )


def _trajectory_from_parameters(p: Parameters, num_points: int):
    y0, params = tr.get_y0_params_from_parameters(p)
    if p.Option.case in ("schw-lp", "sph_rz-lp"):
        geo = om.Geodesic(y0, params)
    elif p.Option.case in ("kerr-lp", "axis_rz-lp"):
        geo = om_axis.Geodesic(y0, params)
    else:
        raise ValueError(f"Unsupported case: {p.Option.case}")
    coeff = G_NEWTON * p.BH.M / C_SPEED**3
    # equal time sampling
    # t_eval = np.linspace(0, p.Orbit.Pb, num_points, endpoint=False)

    # Legacy sampling label: (f_Kepler + pi)/(2*pi), not relativistic longitude.
    # These Kepler times are used as proper-time samples of the exact orbit.
    phase_eval = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    f_eval = phase_eval - np.pi
    E_eval = 2 * np.arctan2(
        np.sqrt(1 - p.Orbit.e) * np.sin(f_eval / 2),
        np.sqrt(1 + p.Orbit.e) * np.cos(f_eval / 2),
    )
    M_eval = E_eval - p.Orbit.e * np.sin(E_eval)
    t_eval = (M_eval - p.Orbit.sigma) * p.Orbit.Pb / (2 * np.pi)
    t_eval -= np.floor(t_eval[0] / p.Orbit.Pb) * p.Orbit.Pb

    trajectory = geo.get_trajectory(
        t_span=(0, 2 * p.Orbit.Pb / coeff), t_eval=t_eval / coeff
    )
    if trajectory is None:
        raise RuntimeError(
            "Orbit integration failed while building the comparison trajectory."
        )
    return trajectory, params


def _plot_trajectory(trajectory: list, p: Parameters):
    """Plot the trajectory in 3D space."""
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    for _ in trajectory:
        pos, _, _, _ = tr.get_IJK_from_trajectory(_, p)
        ax.plot(pos[0], pos[1], pos[2], color="blue")
    ax.set_xlabel("X [mpc]")
    ax.set_ylabel("Y [mpc]")
    ax.set_zlabel("Z [mpc]")
    ax.set_title("Trajectory in 3D Space")
    ax.legend()
    plt.show()


def _remove_linear_trend(x, y):
    """Remove linear trend from y with respect to x."""
    coeffs = np.polyfit(x, y, 1)
    linear_trend = np.polyval(coeffs, x)
    return y - linear_trend


def _figure_init():
    """Initialize matplotlib figure with consistent style."""
    plt.rcParams["xtick.labelsize"] = 25
    plt.rcParams["ytick.labelsize"] = 25
    plt.rcParams["xtick.direction"] = "in"
    plt.rcParams["ytick.direction"] = "in"
    plt.rcParams["xtick.major.size"] = 8
    plt.rcParams["ytick.major.size"] = 8
    plt.rcParams["xtick.minor.size"] = 4
    plt.rcParams["ytick.minor.size"] = 4
    plt.rcParams["xtick.top"] = True
    plt.rcParams["ytick.right"] = True
    plt.rcParams["axes.labelpad"] = 8.0
    plt.rcParams["axes.labelsize"] = 20
    plt.rcParams["figure.constrained_layout.h_pad"] = 0
    plt.rcParams["text.usetex"] = True
    # plt.rc('text', usetex=True)
    plt.rcParams["font.sans-serif"] = ["Times New Roman"]
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.tick_params(axis="both", which="minor", labelsize=18)


def analytic_romer_shapiro_delay(
    trajectory: dict,
    p: Parameters,
    pn_order: int = 2,
    observer_distance: float | None = None,
) -> np.ndarray:
    """
    GR Romer + Shapiro delay in harmonic coordinates, through 1PN or 2PN.

    observer_distance is the observer's areal radius in mpc; None matches the
    shooting target (8 kpc for spherical cases). np.inf gives the usual distant
    observer expression, with its arbitrary additive constant omitted.
    """
    if pn_order not in (1, 2):
        raise ValueError("pn_order must be 1 or 2")
    pos, _, _, _ = tr.get_IJK_from_trajectory(trajectory, p)
    x = pos[0, :]
    y = pos[1, :]
    z = pos[2, :]
    r = np.linalg.norm(pos, axis=0)

    M = p.BH.M
    tM = G_NEWTON * M / C_SPEED**3
    m = G_NEWTON * M / C_SPEED**2
    C = G_NEWTON * M / (C_SPEED**2 * r)
    skn = (
        np.sin(p.BH.lam) * np.sin(p.BH.eta) * x / r
        - np.sin(p.BH.lam) * np.cos(p.BH.eta) * y / r
    )
    mu = np.clip(z / r, -1.0, 1.0)
    # theta/sin(theta) has the regular value 1 for an outward radial ray.
    angle_factor = 1 / np.sinc(np.arccos(-mu) / np.pi)
    if observer_distance is None:
        observer_distance = (
            8e6 * mpc if p.Option.case in ("schw-lp", "sph_rz-lp") else 4e10 * m
        )
    if np.isinf(observer_distance):
        romer_delay = z / C_SPEED
        Delta_S_N = -2 * tM * np.log((r - z) / m)
        second_order = tM * C * (-4 / (1 - mu) - mu / 4 + 15 / 4 * angle_factor)
    else:
        if observer_distance <= m:
            raise ValueError("Observer must be outside the harmonic origin")
        distance = observer_distance - m
        separation = np.sqrt(distance**2 + r * r + 2 * distance * z)
        # Rationalized R-D and Shapiro logarithm avoid large-distance cancellation.
        romer_delay = (r * r + 2 * distance * z) / (separation + distance) / C_SPEED
        Delta_S_N = (
            2
            * tM
            * np.log((r + distance + separation) ** 2 / (2 * r * distance * (1 - mu)))
        )
        # Klioner & Zschocke (2010), Eq. (69), with GR parameters.
        # The endpoint term below is already expressed in harmonic coordinates.
        gauge = -(2 + mu * (distance / r + r / distance)) / (4 * separation)
        second_order = (
            tM
            * m
            * (
                separation / (r * distance) * (-4 / (1 - mu) + 15 / 4 * angle_factor)
                + gauge
            )
        )
    Delta_FD = -p.BH.A * 2.0 * tM * C / (1.0 - z / r) * skn
    shapiro_delay = Delta_S_N + (second_order if pn_order == 2 else 0)

    if p.Option.case in ("schw-lp", "sph_rz-lp"):
        return romer_delay + shapiro_delay
    elif p.Option.case in ("kerr-lp", "axis_rz-lp"):
        return romer_delay + shapiro_delay + (Delta_FD if pn_order == 2 else 0)
    raise ValueError(f"Unsupported case: {p.Option.case}")


def numerical_shooting_delay(
    trajectory: dict, p: Parameters, plot_rays: bool = False
) -> np.ndarray:
    """Compute the numerical delay by shooting a light ray from each trajectory point."""
    _, params = tr.get_y0_params_from_parameters(p)
    num = len(trajectory["t"])
    tM = G_NEWTON * p.BH.M / C_SPEED**3

    y0_list = []
    for _ in range(num):
        y0_list.append(
            [
                0.0,
                trajectory["r"][_],
                trajectory["theta"][_],
                trajectory["phi"][_],
                0.0,
                0.0,
                0.0,
            ]
        )

    delay = []
    traj = []
    for _ in range(num):
        y0_guess = y0_list[_]
        if p.Option.case in ("schw-lp", "sph_rz-lp"):
            shooter = shooting.Shooting_sph(y0_guess, p)
            y0_lp, Tau = shooter.find_IC()
            lp = sph_light.Geodesic(y0=y0_lp, params=params)
        elif p.Option.case in ("kerr-lp", "axis_rz-lp"):
            shooter = shooting.Shooting_axis(y0_guess, p)
            y0_lp, Tau = shooter.find_IC()
            lp = axis_light.Geodesic(y0=y0_lp, params=params)
        else:
            raise ValueError(f"Unsupported case: {p.Option.case}")

        if p.Option.case in ("schw-lp", "sph_rz-lp"):
            delay_value = lp.get_delay(t_span=(0, Tau), D_nat=shooter.D_nat)
        else:
            delay_value = lp.get_delay(t_span=(0, Tau))
        delay.append(delay_value * tM)
        if plot_rays:
            traj.append(lp.get_trajectory(t_span=(0, Tau)))

    if plot_rays:
        _plot_trajectory(traj, p)

    return np.asarray(delay)


def compare_delays(
    p: Parameters | None = None, num_points: int = 10, pn_order: int = 2
):
    """Return a pointwise comparison table for one sampled trajectory."""
    if p is None:
        p = build_default_parameters()

    trajectory, _ = _trajectory_from_parameters(p, num_points=num_points)
    analytic_delay = analytic_romer_shapiro_delay(trajectory, p, pn_order=pn_order)
    raw_numerical_delay = numerical_shooting_delay(trajectory, p)
    numerical_offset = raw_numerical_delay[0] - analytic_delay[0]
    numerical_delay = raw_numerical_delay - numerical_offset
    delta = numerical_delay - analytic_delay

    result = {
        "t": np.asarray(trajectory["t"]),
        "r": np.asarray(trajectory["r"]),
        "theta": np.asarray(trajectory["theta"]),
        "phi": np.asarray(trajectory["phi"]),
        "analytic_delay": analytic_delay
        / SEC,  # Convert to seconds for better readability
        "raw_numerical_delay": raw_numerical_delay / SEC,
        "numerical_delay": numerical_delay / SEC,
        "numerical_offset": numerical_offset / SEC,
        "difference": delta / SEC,
        "pn_order": pn_order,
    }
    return result


def _print_comparison_table(result: dict):
    print(f"numerical alignment offset: {result['numerical_offset']: .16e}")
    header = (
        "idx  t                r                theta            phi              "
        "analytic_delay    numerical_delay   diff"
    )
    print(header)
    for idx, (t0, r0, theta0, phi0, a_delay, n_delay, diff) in enumerate(
        zip(
            result["t"],
            result["r"],
            result["theta"],
            result["phi"],
            result["analytic_delay"],
            result["numerical_delay"],
            result["difference"],
        )
    ):
        print(
            f"{idx:>3d}  {t0: .6e}  {r0: .6e}  {theta0: .6e}  {phi0: .6e}  "
            f"{a_delay: .6e}  {n_delay: .6e}  {diff: .6e}"
        )


def plot_comparison(result: dict, save_path: str | None = None):
    """Plot analytic vs numerical delays and their residual for the sampled points."""
    x = np.arange(result["analytic_delay"].size)
    fig, axes = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"height_ratios": [1, 3]}
    )

    axes[0].plot(
        x,
        result["analytic_delay"],
        marker="o",
        linewidth=2,
        label="Analytic Romer + Shapiro",
    )
    axes[0].plot(
        x,
        result["numerical_delay"],
        marker="s",
        linewidth=2,
        label="Numerical shooting",
    )
    axes[0].set_ylabel("Delay [s]")
    axes[0].set_title(
        f"Delay comparison for {result['analytic_delay'].size} trajectory points"
    )
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].axhline(0.0, color="0.3", linewidth=1)
    axes[1].plot(x, result["difference"], marker="o", color="tab:red", linewidth=2)
    axes[1].set_xlabel("Sample index")
    axes[1].set_ylabel("Residual [s]")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Phase × Period heatmap
# ---------------------------------------------------------------------------


def _compute_for_period(args):
    """Worker: (Pb, base_p, num_points, pn_order) -> (Pb, difference_array)."""
    Pb, base_p, num_points, pn_order = args
    import os

    os.environ["MPLBACKEND"] = "Agg"  # suppress plt.show() in workers
    p = Parameters.from_values(
        case=base_p.Option.case,
        M=base_p.BH.M,
        A=base_p.BH.A,
        eta=base_p.BH.eta,
        lam=base_p.BH.lam,
        Pb=Pb,
        e=base_p.Orbit.e,
        i=base_p.Orbit.i,
        omega=base_p.Orbit.omega,
        Omega=base_p.Orbit.Omega,
        sigma=base_p.Orbit.sigma,
        N0=base_p.Timing.N0,
        nu=base_p.Timing.nu,
        dnu=base_p.Timing.dnu,
        ddnu=base_p.Timing.ddnu,
        epsilon=base_p.sph_rz_metric.epsilon,
        a0=base_p.sph_rz_metric.a0,
        a1=base_p.sph_rz_metric.a1,
        a2=base_p.sph_rz_metric.a2,
        b0=base_p.sph_rz_metric.b0,
        b1=base_p.sph_rz_metric.b1,
        b2=base_p.sph_rz_metric.b2,
        epsilon0=base_p.axis_rz_metric.epsilon0,
        a20=base_p.axis_rz_metric.a20,
        a00=base_p.axis_rz_metric.a00,
        b00=base_p.axis_rz_metric.b00,
        a01=base_p.axis_rz_metric.a01,
        a21=base_p.axis_rz_metric.a21,
        w01=base_p.axis_rz_metric.w01,
        w21=base_p.axis_rz_metric.w21,
        b01=base_p.axis_rz_metric.b01,
        b21=base_p.axis_rz_metric.b21,
    )
    result = compare_delays(p, num_points=num_points, pn_order=pn_order)
    return Pb, result["difference"]


def compare_phase_period(
    p=None,
    n_periods=100,
    n_phase=100,
    Pb_range=(0.1 * yr, 1 * yr),
    scale="log",
    pn_order=2,
):
    """Sweep orbital period x phase and return the delay-difference matrix.

    Returns
    -------
    dict with keys ``pbs`` (ndarray, years), ``phase`` (nominal Kepler label, 0..1),
    and ``diff_matrix`` (n_phase x n_periods).
    """
    import multiprocessing

    if p is None:
        p = build_default_parameters()

    Pb_min, Pb_max = Pb_range
    if scale == "log":
        pbs = np.logspace(np.log10(Pb_min), np.log10(Pb_max), n_periods)
    elif scale == "linear":
        pbs = np.linspace(Pb_min, Pb_max, n_periods)
    else:
        raise ValueError(f"Unsupported scale: {scale}")

    args = [(Pb, p, n_phase, pn_order) for Pb in pbs]

    # The backend is inherited by spawned workers, preventing interactive plots.
    old_backend = os.environ.get("MPLBACKEND", "")
    os.environ["MPLBACKEND"] = "Agg"
    try:
        with multiprocessing.Pool() as pool:
            raw = list(
                tqdm(
                    pool.imap(_compute_for_period, args),
                    total=len(pbs),
                    desc="Sweeping periods",
                )
            )
    finally:
        if old_backend:
            os.environ["MPLBACKEND"] = old_backend
        else:
            os.environ.pop("MPLBACKEND", None)

    raw.sort(key=lambda x: x[0])
    pbs_sorted = np.array([r[0] for r in raw])
    diff_matrix = np.array([r[1] for r in raw])  # (n_periods, n_phase)

    return {
        "pbs": pbs_sorted,
        "phase": np.linspace(0, 1, n_phase, endpoint=False),
        "diff_matrix": diff_matrix.T,
        "pn_order": pn_order,
    }


def plot_phase_period_heatmap(result, save_path=None, scale="log"):
    """Heatmap: x = orbital period [yr], y = phase, color = Δ delay [s]."""
    fig, ax = plt.subplots(figsize=(10, 6))
    mesh = ax.pcolormesh(
        result["pbs"] / yr,
        result["phase"],
        result["diff_matrix"],
        shading="nearest",
        cmap="RdBu_r",
    )
    ax.set_xscale(scale)
    ax.set_xlabel("Orbital Period [yr]", fontsize=20)
    ax.set_ylabel(r"$(f_{\rm K}+\pi)/(2\pi)$", fontsize=20)
    ax.set_title("Delay Difference: Numerical - Analytic", fontsize=20)
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.ax.set_title(r"$\Delta t$ [s]", fontsize=20, pad=10)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pn-order", type=int, choices=(1, 2), default=2)
    parser.add_argument("--n-periods", type=int, default=100)
    parser.add_argument("--n-phase", type=int, default=100)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = compare_phase_period(
        n_periods=args.n_periods,
        n_phase=args.n_phase,
        scale="log",
        pn_order=args.pn_order,
    )
    output = args.output or f"heatmap_{args.pn_order}pn_corrected.h5"
    with h5py.File(output, "w") as h5f:
        h5f.create_dataset("pbs", data=result["pbs"])
        h5f.create_dataset("phase", data=result["phase"])
        h5f.create_dataset("diff_matrix", data=result["diff_matrix"])
        h5f.attrs["pn_order"] = args.pn_order
        h5f.attrs["delay_unit"] = "s"
        h5f.attrs["period_unit"] = "yr"
        h5f.attrs["observer_distance_kpc"] = 8.0
        h5f.attrs["phase_definition"] = (
            "(f_Kepler+pi)/(2*pi); Kepler times sampled as proper time"
        )
        h5f.attrs["alignment"] = "subtract residual at first phase in each period"
        h5f.attrs["numerical_method"] = (
            "spherical shooting with retarded-time integration"
        )

    # plot_phase_period_heatmap(result, save_path="test_delay_phase_period_heatmap.png", scale="log")
    # if plt.get_backend().lower() != "agg":
    #     plt.show()


if __name__ == "__main__":
    _figure_init()
    main()
