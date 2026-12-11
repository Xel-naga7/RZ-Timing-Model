"""Kerr: exact arrival time at infinity versus Roemer + 2PN Shapiro + FD.

Run from the ``ParaEsti/`` directory:
    python -m validation.compare_kerr_delays --check
    python -m validation.compare_kerr_delays --period 0.1 --n-phase 100
    python -m validation.compare_kerr_delays --n-periods 100 --n-phase 100

Both methods use the same emission events from the existing Kerr orbit.
The exact primary ray is shot to a direction at infinity: integrate the
existing Kerr geodesic equations to an outgoing matching radius, then use
the conserved E, Lz, Q equations with x=R_match/r all the way to x=0.
Accumulate lim[T-r-2*log(2*r)] in G=c=M=1, avoiding divergent flight times.
Each period's residual has its first sample subtracted.

The PN expression retains exactly the requested monopole terms and leading
frame dragging. Higher mass-spin and spin-quadrupole propagation terms are
absent from PN but present in the exact result. Kerr harmonic positions,
including the spin-dependent BL-to-harmonic transformation, are essential
to compare the same physical endpoints. BL time itself is harmonic.

Scope: escaping primary rays in the weak-field orbital geometry used here;
this is not a multiple-image or near-horizon ray finder. The nominal Kepler
phase label is inherited from compare_light_delays.py, not exact periastron
phase.
"""

import argparse
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

from validation import compare_light_delays as d
from numerics import kerr_orbit_motion as kerr
from numerics.shooting import _spherical_basis
from utils.constant import C_SPEED, G_NEWTON, SEC


def build_parameters(spin=0.6, eta=np.pi / 3, lam=5 * np.pi / 9):
    if not np.isfinite(spin) or abs(spin) > 1:
        raise ValueError("Kerr spin must satisfy |a/M| <= 1")
    p = d.build_default_parameters()
    p.Option.case = "kerr-lp"
    p.set_value("A", spin)
    p.set_value("eta", eta)
    p.set_value("lam", lam)
    p.axis_rz_metric.a01 = 0.0
    return p


def harmonic_position(source, spin):
    """Exact stationary harmonic coordinates, spin aligned, in units of M.

    X+iY=(h+i*a)*exp(i*(phi+chi))*sin(theta), Z=h*cos(theta), h=r_BL-1.
    chi'=a/Delta and chi(infinity)=0. The radial complex function obeys
    (Delta*F')' + (a^2/Delta-2)*F=0, the stationary l=1 harmonic equation.
    The full expression tends to (r_BL-1)*r_hat when a=0.
    """
    r, theta, phi = np.asarray(source).T
    h = r - 1
    k = np.sqrt(1 - spin**2)
    if np.any(h <= k):
        raise ValueError("Source must be outside the Kerr horizon")
    chi = -spin * np.arctanh(k / h) / k if k > 1e-8 else -spin / h
    xy = (h + 1j * spin) * np.exp(1j * (phi + chi)) * np.sin(theta)
    return np.stack((xy.real, xy.imag, h * np.cos(theta)), axis=-1)


def observer_direction(p):
    # R_spin_to_observer.T @ (0,0,-1); azimuth is absorbed in source coordinates.
    return np.array([np.sin(p.BH.lam), 0.0, -np.cos(p.BH.lam)])


def orbit_trajectory(p, n_phase):
    """Same initial conditions and nominal sampling as test_delay, with exact Kerr RHS."""
    initial, params = d.tr.get_y0_params_from_parameters(p)
    tm = G_NEWTON * p.BH.M / C_SPEED**3
    f = np.linspace(-np.pi, np.pi, n_phase, endpoint=False)
    eccentric = 2 * np.arctan2(
        np.sqrt(1 - p.Orbit.e) * np.sin(f / 2), np.sqrt(1 + p.Orbit.e) * np.cos(f / 2)
    )
    mean = eccentric - p.Orbit.e * np.sin(eccentric)
    samples = (mean - p.Orbit.sigma) * p.Orbit.Pb / (2 * np.pi)
    samples -= np.floor(samples[0] / p.Orbit.Pb) * p.Orbit.Pb
    trajectory = kerr.Geodesic(initial, params).get_trajectory(
        (0, 2 * p.Orbit.Pb / tm), t_eval=samples / tm, rtol=3e-13, atol=3e-15
    )
    if trajectory is None or not np.all(np.isfinite(trajectory["r"])):
        raise RuntimeError("Kerr orbit integration failed")
    return trajectory


def pn_terms(source, spin, observer):
    """Requested PN terms in M; FD is the same cross-product term as test_delay."""
    xyz = harmonic_position(source, spin)
    h = np.linalg.norm(xyz, axis=-1)
    mu = np.clip(-(xyz @ observer) / h, -1, 1)
    if np.any(1 - mu < 1e-10):
        raise ValueError("Aligned superior conjunction is outside this PN comparison")
    romer = -(xyz @ observer)
    shapiro_1 = -2 * np.log(h * (1 - mu))
    shapiro_2 = (-4 / (1 - mu) - mu / 4 + 15 / 4 / np.sinc(np.arccos(-mu) / np.pi)) / h
    fd = -2 * spin * np.cross(xyz, observer)[..., 2] / (h**2 * (1 - mu))
    return np.stack((romer, shapiro_1, shapiro_2, fd), axis=-1)


def metric(r, theta, spin):
    sigma = r * r + spin * spin * np.cos(theta) ** 2
    delta = r * r - 2 * r + spin * spin
    st2 = np.sin(theta) ** 2
    return (
        -(1 - 2 * r / sigma),
        -2 * spin * r * st2 / sigma,
        sigma / delta,
        sigma,
        st2 * ((r * r + spin * spin) ** 2 - spin * spin * delta * st2) / sigma,
    )


def constants(state, spin):
    _, r, theta, _, dt, dr, dtheta, dphi = np.asarray(state)
    gtt, gtp, grr, gth, gpp = metric(r, theta, spin)
    energy = -gtt * dt - gtp * dphi
    angular = gtp * dt + gpp * dphi
    polar = gth * dtheta
    carter = polar**2 + np.cos(theta) ** 2 * (
        angular**2 / np.sin(theta) ** 2 - spin**2 * energy**2
    )
    null = (
        gtt * dt**2
        + 2 * gtp * dt * dphi
        + grr * dr**2
        + gth * dtheta**2
        + gpp * dphi**2
    )
    return energy, angular, carter, null


def trace_to_infinity(source, spin, direction, rtol=3e-13, match_factor=2.0):
    """Return reduced time, asymptotic direction, and conserved-quantity error."""
    if match_factor <= 1 or rtol <= 0:
        raise ValueError("Use match_factor>1 and rtol>0")
    r0, theta0, phi0 = source
    if r0 <= 4 or abs(np.sin(theta0)) < 1e-8:
        raise ValueError(
            "This primary-ray solver requires r_BL>4 and a source off the spin axis"
        )
    er, et, ep = _spherical_basis(theta0, phi0)
    dr = direction @ er
    dtheta = (direction @ et) / r0
    dphi = (direction @ ep) / (r0 * np.sin(theta0))
    gtt, gtp, grr, gth, gpp = metric(r0, theta0, spin)
    spatial = grr * dr**2 + gth * dtheta**2 + gpp * dphi**2
    dt = (-gtp * dphi - np.sqrt((gtp * dphi) ** 2 - gtt * spatial)) / gtt
    state = np.array([-r0, r0, theta0, phi0, dt, dr, dtheta, dphi])
    state[4:] /= constants(state, spin)[0]
    _, ell, carter, _ = constants(state, spin)
    match = match_factor * r0

    def rhs(affine, value):
        deriv = kerr.geodesic_rhs(affine, value, spin)
        deriv[0] = value[4] - value[5]  # This slot holds t-r; Kerr is stationary.
        return deriv

    def reached_match(affine, value):
        return value[1] - match

    def captured(affine, value):
        return value[1] - (1 + np.sqrt(1 - spin**2) + 1e-3)

    reached_match.terminal, reached_match.direction = True, 1
    captured.terminal, captured.direction = True, -1
    solution = solve_ivp(
        rhs,
        (0, 8 * match),
        state,
        method="DOP853",
        rtol=rtol,
        atol=rtol * 0.01,
        events=(reached_match, captured),
    )
    if not solution.success or not len(solution.t_events[0]):
        raise RuntimeError("Kerr ray failed to reach its outgoing matching radius")
    end = solution.y[:, -1]
    energy, angular, q, null = constants(solution.y, spin)
    invariant_error = float(
        np.max(
            np.abs(
                np.array(
                    [
                        energy - 1,
                        (angular - ell) / (1 + abs(ell)),
                        (q - carter) / (1 + abs(carter)),
                        null,
                    ]
                )
            )
        )
    )
    if invariant_error > 1e-8:
        raise RuntimeError(f"Kerr geodesic conservation failed: {invariant_error:g}")
    sigma = match * match + spin * spin * np.cos(end[2]) ** 2
    er, et, ep = _spherical_basis(end[2], end[3])
    angular_vector = sigma * end[6] * ep - ell / np.sin(end[2]) * et
    outer0 = np.r_[er, angular_vector, end[0] - 2 * np.log(2 * match)]
    a2 = spin * spin
    radial2 = a2 - ell * ell - carter
    radial3 = 2 * ((ell - spin) ** 2 + carter)

    def outer_rhs(x, value):
        position, angular_vector = value[:3], value[3:6]
        u = x / match
        ct = position[2]
        delta = 1 - 2 * u + a2 * u * u
        rad_poly = radial2 + radial3 * u - a2 * carter * u * u
        radial = np.sqrt(1 + u * u * rad_poly)
        # Rationalize (dt/dr - 1 - 2/r)/u^2 to remain finite at u=0.
        tail = (
            4
            + a2 * ct * ct
            - 2 * spin * (ell + spin * ct * ct) * u
            + a2 * a2 * ct * ct * u * u
        ) / (delta * radial) - (1 + 2 * u) * rad_poly / (radial * (1 + radial))
        # Vector form of the separated angular equations stays regular at the poles.
        dragging = spin * (2 * u - spin * ell * u * u) / delta
        z_cross_n = np.array([-position[1], position[0], 0.0])
        z_cross_j = np.array([-angular_vector[1], angular_vector[0], 0.0])
        dn = np.cross(angular_vector, position) + dragging * z_cross_n
        dj = -a2 * ct * z_cross_n + dragging * z_cross_j
        return np.r_[-dn / radial, -dj / radial, -tail] / match

    outer = solve_ivp(
        outer_rhs, (1, 0), outer0, method="DOP853", rtol=rtol, atol=rtol * 0.01
    )
    if not outer.success or not np.all(np.isfinite(outer.y[:, -1])):
        raise RuntimeError("Kerr continuation to infinity failed")
    q_path = np.sum(outer.y[3:6] ** 2, axis=0) - ell**2 - a2 * outer.y[2] ** 2
    invariant_error = max(
        invariant_error, float(np.max(np.abs(q_path - carter)) / (1 + abs(carter)))
    )
    if invariant_error > 1e-8:
        raise RuntimeError(
            f"Kerr outer Carter conservation failed: {invariant_error:g}"
        )
    outgoing, reduced = outer.y[:3, -1], outer.y[6, -1]
    if abs(np.linalg.norm(outgoing) - 1) > 1e-10:
        raise RuntimeError("Kerr asymptotic direction normalization failed")
    outgoing = outgoing / np.linalg.norm(outgoing)
    return reduced, outgoing, invariant_error


def exact_delay(source, spin, observer, rtol=3e-13, match_factor=2.0):
    """Shoot the escaping weak-field primary ray to the specified infinity direction."""
    observer = np.asarray(observer, dtype=float)
    if (
        observer.shape != (3,)
        or not np.all(np.isfinite(observer))
        or np.linalg.norm(observer) == 0
    ):
        raise ValueError("Observer direction must be a finite nonzero three-vector")
    observer = observer / np.linalg.norm(observer)
    tangent = np.cross(observer, [0, 0, 1.0])
    if np.linalg.norm(tangent) < 0.1:
        tangent = np.cross(observer, [0, 1.0, 0])
    tangent /= np.linalg.norm(tangent)
    other = np.cross(observer, tangent)

    def shoot(angles):
        direction = observer + angles[0] * tangent + angles[1] * other
        return trace_to_infinity(source, spin, direction, rtol, match_factor)

    def residual(angles):
        outgoing = shoot(angles)[1]
        return np.array([outgoing @ tangent, outgoing @ other])

    result = root(residual, np.zeros(2), tol=1e-9)
    delay, outgoing, invariant_error = shoot(result.x)
    miss = np.linalg.norm(outgoing - observer)
    if not np.isfinite(miss) or miss > 2e-11:
        raise RuntimeError(
            f"Kerr infinity shooting failed: {result.message}; miss={miss:g}"
        )
    return delay, miss, invariant_error


def run_checks():
    from validation.reference_schwarzschild_delay import (
        exact_delay as schwarzschild_delay,
    )

    p = build_parameters()
    observer = observer_direction(p)
    sources = np.array([[180, 1.0, -0.4], [500, 2.0, 1.2], [1500, 1.4, 2.6]])
    tm_s = G_NEWTON * p.BH.M / C_SPEED**3 / SEC
    fd_samples = pn_terms(sources, p.BH.A, observer)[:, 3]
    if not np.any(np.abs(fd_samples) > 0):
        raise AssertionError(
            "Configured Kerr orientation must produce a nonzero FD component"
        )
    schwarz_errors, convergence = [], []
    for source in sources:
        mu = -(_spherical_basis(source[1], source[2])[0] @ observer)
        reference = schwarzschild_delay(source[0], mu)
        schwarz_errors.append((exact_delay(source, 0, observer)[0] - reference) * tm_s)
        normal = exact_delay(source, 0.6, observer)[0]
        refined = exact_delay(source, 0.6, observer, rtol=6e-14, match_factor=4)[0]
        convergence.append((normal - refined) * tm_s)
    np.testing.assert_allclose(schwarz_errors, 0, atol=2e-6, rtol=0)
    np.testing.assert_allclose(convergence, 0, atol=2e-6, rtol=0)

    # Feed the identical harmonic positions to the existing PN routine.
    xyz = harmonic_position(sources, p.BH.A)
    h = np.linalg.norm(xyz, axis=1)
    proxy = {
        key: np.zeros(len(sources))
        for key in (
            "t",
            "tau",
            "r",
            "theta",
            "phi",
            "dt_dtau",
            "dr_dtau",
            "dtheta_dtau",
            "dphi_dtau",
        )
    }
    proxy.update(
        r=h + 1, theta=np.arccos(xyz[:, 2] / h), phi=np.arctan2(xyz[:, 1], xyz[:, 0])
    )
    proxy["dt_dtau"][:] = 1
    previous = d.analytic_romer_shapiro_delay(
        proxy, p, pn_order=2, observer_distance=np.inf
    )
    ours = pn_terms(sources, p.BH.A, observer_direction(p)).sum(axis=1)
    np.testing.assert_allclose(previous / (tm_s * SEC), ours, atol=1e-10, rtol=0)

    # Reverse spin at fixed physical harmonic endpoints to isolate leading FD.
    fd_errors = []
    for scale in (1, 2, 4):
        source = np.array([500.0 * scale, 1.1, 0.7])
        h = source[0] - 1
        k = np.sqrt(1 - 0.6**2)
        twist = np.arctan2(0.6, h) - 0.6 * np.arctanh(k / h) / k
        opposite = source.copy()
        opposite[2] += 2 * twist
        np.testing.assert_allclose(
            harmonic_position(source, 0.6),
            harmonic_position(opposite, -0.6),
            atol=1e-10,
            rtol=0,
        )
        odd = (
            exact_delay(source, 0.6, observer)[0]
            - exact_delay(opposite, -0.6, observer)[0]
        ) / 2
        fd = pn_terms(source, 0.6, observer)[3]
        fd_errors.append(float((odd - fd) * tm_s))
        if odd * fd <= 0:
            raise AssertionError(
                "Frame-dragging sign does not match the exact Kerr result"
            )
    np.testing.assert_allclose(np.array(fd_errors[:-1]) / fd_errors[1:], 4, rtol=0.08)
    pn_errors = []
    for scale in (1, 2, 4):
        source = np.array([500.0 * scale, 1.1, 0.7])
        pn_errors.append(
            exact_delay(source, 0.6, observer)[0]
            + 1
            - pn_terms(source, 0.6, observer).sum()
        )
    np.testing.assert_allclose(np.array(pn_errors[:-1]) / pn_errors[1:], 4, rtol=0.08)
    p.set_value("Pb", 0.1)
    trajectory = orbit_trajectory(p, 100)
    orbit_errors = []
    for index in (0, 20, 40, 50, 70, 90):
        source = np.array([trajectory[key][index] for key in ("r", "theta", "phi")])
        normal = exact_delay(source, p.BH.A, observer_direction(p))[0]
        refined = exact_delay(
            source, p.BH.A, observer_direction(p), rtol=6e-14, match_factor=4
        )[0]
        orbit_errors.append((normal - refined) * tm_s)
    np.testing.assert_allclose(orbit_errors, 0, atol=2e-6, rtol=0)
    result = {
        "schwarzschild_error_s": schwarz_errors,
        "tolerance_and_matching_radius_change_s": convergence,
        "spin_odd_minus_leading_fd_s": fd_errors,
        "full_pn_residual_radius_doubling_ratios": (
            np.array(pn_errors[:-1]) / pn_errors[1:]
        ).tolist(),
        "actual_orbit_refinement_error_s": orbit_errors,
    }
    print(json.dumps(result, indent=2))
    print("All Kerr checks passed.")
    return result


def compare(periods, n_phase, spin):
    p = build_parameters(spin)
    observer = observer_direction(p)
    tm_s = G_NEWTON * p.BH.M / C_SPEED**3 / SEC
    shape = (n_phase, len(periods))
    result = {
        name: np.empty(shape)
        for name in (
            "diff_matrix",
            "exact_delay_s",
            "pn_delay_s",
            "romer_s",
            "shapiro_1pn_s",
            "shapiro_2pn_s",
            "fd_s",
            "angular_miss_rad",
            "invariant_error",
            "r_BL_M",
            "theta_BL",
            "phi_BL",
            "tau_M",
        )
    }
    for j, period in enumerate(periods):
        p.set_value("Pb", float(period))
        trajectory = orbit_trajectory(p, n_phase)
        sources = np.column_stack([trajectory[key] for key in ("r", "theta", "phi")])
        terms = pn_terms(sources, spin, observer) * tm_s
        shots = np.array([exact_delay(source, spin, observer) for source in sources])
        numeric, analytic = shots[:, 0] * tm_s, terms.sum(axis=1)
        result["exact_delay_s"][:, j] = numeric - numeric[0]
        result["pn_delay_s"][:, j] = analytic - analytic[0]
        residual = numeric - analytic
        result["diff_matrix"][:, j] = residual - residual[0]
        for index, name in enumerate(
            ("romer_s", "shapiro_1pn_s", "shapiro_2pn_s", "fd_s")
        ):
            result[name][:, j] = terms[:, index]
        result["angular_miss_rad"][:, j] = shots[:, 1]
        result["invariant_error"][:, j] = shots[:, 2]
        for name, key in (
            ("r_BL_M", "r"),
            ("theta_BL", "theta"),
            ("phi_BL", "phi"),
            ("tau_M", "tau"),
        ):
            result[name][:, j] = trajectory[key]
        print(
            f"{j+1}/{len(periods)}: P={period:.6g} yr, "
            f"max |GR-PN|={np.max(np.abs(result['diff_matrix'][:, j])):.9g} s",
            flush=True,
        )
    result["pbs"] = np.asarray(periods)
    result["phase"] = np.arange(n_phase) / n_phase
    return result, p


def save(result, p, path):
    with h5py.File(path, "w") as handle:
        for name, values in result.items():
            handle.create_dataset(name, data=values)
        handle.attrs.update(
            {
                "case": "kerr-lp",
                "spin_a_over_M": p.BH.A,
                "mass_solar": p.BH.M,
                "eccentricity": p.Orbit.e,
                "inclination_rad": p.Orbit.i,
                "omega_rad": p.Orbit.omega,
                "Omega_rad": p.Orbit.Omega,
                "spin_eta_rad": p.BH.eta,
                "spin_lambda_rad": p.BH.lam,
                "initial_mean_anomaly_rad": p.Orbit.sigma,
                "pn_model": "Roemer + 1PN and 2PN monopole Shapiro + leading frame dragging",
                "observer_distance_M": np.inf,
                "delay_unit": "s",
                "period_unit": "yr",
                "phase_definition": "(f_Kepler+pi)/(2*pi); Kepler times sampled as proper time",
                "alignment": "subtract first sample separately for each orbital period",
                "numerical_method": "exact Kerr ODE + compactified conserved-quantity continuation to 1/r=0",
                "time_normalization": "lim[T(r)-r-2*log(2*r)] in G=c=M=1",
                "source_coordinates": "same BL events; exact stationary harmonic transform for PN",
                "component_delays": "unshifted seconds; shapiro_2pn_s is the second-order term alone",
                "ray_branch": "weak-field primary",
                "rtol": 3e-13,
            }
        )
    with plt.rc_context({"font.size": 13, "mathtext.fontset": "stix"}):
        fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
        values = result["diff_matrix"]
        if len(result["pbs"]) == 1:
            ax.plot(result["phase"], values, color="#28668c", lw=2)
            ax.axhline(0, color="0.5", lw=0.7)
            ax.set_xlabel(r"Nominal phase $(f_K+\pi)/(2\pi)$")
            ax.set_ylabel("Exact minus PN [s]")
            ax.set_title(
                f"Kerr, observer at infinity: a/M={p.BH.A:g}, P={result['pbs'][0]:g} yr"
            )
            ax.grid(alpha=0.2)
        else:
            mesh = ax.pcolormesh(
                result["pbs"],
                result["phase"],
                np.abs(values),
                shading="nearest",
                cmap="magma",
                rasterized=True,
            )
            ax.set_xscale("log")
            ax.set_xlabel("Orbital period [yr]")
            ax.set_ylabel(r"Nominal phase $(f_K+\pi)/(2\pi)$")
            ax.set_title(f"Kerr, observer at infinity: a/M={p.BH.A:g}")
            fig.colorbar(mesh, ax=ax, label="|Exact minus PN| [s]")
        fig.savefig(path.with_suffix(".pdf"))
        plt.close(fig)
    print(f"Saved {path} and {path.with_suffix('.pdf')}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run numerical and physical checks, then exit",
    )
    parser.add_argument(
        "--period", type=float, default=0.5, help="Period in years for a single orbit"
    )
    parser.add_argument(
        "--n-periods",
        type=int,
        default=100,
        help="Use a log-spaced period grid when >1",
    )
    parser.add_argument(
        "--period-range",
        type=float,
        nargs=2,
        default=(0.1, 1.0),
        metavar=("MIN", "MAX"),
    )
    parser.add_argument("--n-phase", type=int, default=100)
    parser.add_argument(
        "--spin", type=float, default=0.6, help="Dimensionless Kerr spin a/M"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("heatmap_kerr_2pn_fd_infinity.h5")
    )
    args = parser.parse_args()
    if args.check:
        run_checks()
        return
    if (
        args.n_periods < 1
        or args.n_phase < 4
        or not np.isfinite(args.period)
        or args.period <= 0
        or not np.all(np.isfinite(args.period_range))
        or not 0 < args.period_range[0] < args.period_range[1]
    ):
        parser.error(
            "Use positive periods, an increasing period range, n-periods>=1 and n-phase>=4"
        )
    periods = (
        np.geomspace(*args.period_range, args.n_periods)
        if args.n_periods > 1
        else np.array([args.period])
    )
    result, p = compare(periods, args.n_phase, args.spin)
    save(result, p, args.output)


if __name__ == "__main__":
    main()
