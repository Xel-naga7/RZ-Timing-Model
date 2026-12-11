"""Independent Schwarzschild delay quadrature and checks."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from validation import compare_light_delays as d
from utils.constant import C_SPEED, G_NEWTON, SEC


def exact_delay(radius, mu, distance=np.inf):
    """Primary null ray, areal radii in M; return T-D-2*log(2D).

    mu is the source's z/r in the observer frame (observer on negative z).
    Subtract the divergent terms analytically before numerical integration.
    """
    theta = np.arccos(-mu)

    def angle(rp, r):
        a = 2 / rp
        end = np.sqrt(1 - rp / r)

        def integrand(x):
            u = 1 - x * x
            return 2 / np.sqrt(1 + u - a * (1 + u + u * u))

        return quad(integrand, 0, end, epsabs=2e-12, epsrel=2e-12)[0]

    sign = 1 if theta > angle(radius, distance) else -1
    rp = brentq(
        lambda rp: angle(rp, distance) + sign * angle(rp, radius) - theta,
        max(3.001, 0.1 * radius),
        radius,
        xtol=1e-11,
        rtol=1e-14,
    )

    def remainder(r):
        a = 2 / rp

        def integrand(x):
            u = 1 - x * x
            s = np.sqrt(1 - a * u * u / ((1 - a) * (1 + u)))
            return (
                2
                * rp
                / np.sqrt(1 + u)
                * (a / ((1 - a) * (1 + u) * s * (1 + s)) + a * a)
                / (1 - a * u)
            )

        return quad(integrand, 0, np.sqrt(1 - rp / r), epsabs=2e-12, epsrel=2e-12)[0]

    source = (
        np.sqrt((radius - rp) * (radius + rp))
        + 2 * np.arccosh(radius / rp)
        + remainder(radius)
    )
    result = sign * source - 2 * np.log(rp) + remainder(distance)
    if np.isfinite(distance):
        q = np.sqrt(1 - (rp / distance) ** 2)
        result += -rp * rp / (distance * (1 + q)) + 2 * np.log1p((q - 1) / 2)
    return result


def pn_delay(radius, mu, order):
    rh = radius - 1
    result = rh * mu - 2 * np.log(rh * (1 - mu))
    if order == 2:
        result += (
            -4 / (1 - mu) - mu / 4 + 15 / 4 * np.arccos(-mu) / np.sqrt(1 - mu * mu)
        ) / rh
    return result


def aligned(values):
    return values - values[0]


def verify_maps():
    maps = {}
    for order in (1, 2):
        with h5py.File(f"heatmap_{order}pn_corrected.h5", "r") as handle:
            maps[order] = handle["diff_matrix"][:]
            periods = handle["pbs"][:]
    p = d.build_default_parameters()
    tm = G_NEWTON * p.BH.M / C_SPEED**3
    distance = 8e6 / (tm * C_SPEED)
    maximum_error = {1: 0.0, 2: 0.0}
    for column, period in enumerate(periods):
        p.set_value("Pb", period)
        trajectory, _ = d._trajectory_from_parameters(p, maps[1].shape[0])
        pos, *_ = d.tr.get_IJK_from_trajectory(trajectory, p)
        mu = pos[2] / np.linalg.norm(pos, axis=0)
        exact = (
            np.array([exact_delay(r, m, distance) for r, m in zip(trajectory["r"], mu)])
            * tm
        )
        for order in (1, 2):
            pn = d.analytic_romer_shapiro_delay(trajectory, p, pn_order=order)
            reference = aligned(exact - pn) / SEC
            error = np.max(np.abs(maps[order][:, column] - reference))
            maximum_error[order] = max(maximum_error[order], float(error))
            np.testing.assert_allclose(
                maps[order][:, column], reference, rtol=0, atol=1e-6
            )
        if (column + 1) % 10 == 0:
            print(f"Verified {column+1}/{len(periods)} columns", flush=True)
    print("Maximum shooting/quadrature disagreement [s]:", maximum_error, flush=True)
    Path("debug_delay_map_validation.json").write_text(
        json.dumps(maximum_error, indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shoot", action="store_true")
    parser.add_argument("--verify-maps", action="store_true")
    args = parser.parse_args()
    p = d.build_default_parameters()
    tm = G_NEWTON * p.BH.M / C_SPEED**3 / SEC
    summary = []
    for period in (0.1, 0.3, 1.0):
        p.set_value("Pb", period)
        trajectory, params = d._trajectory_from_parameters(p, 100)
        radius = trajectory["r"].copy()
        pos, *_ = d.tr.get_IJK_from_trajectory(trajectory, p)
        repeated, *_ = d.tr.get_IJK_from_trajectory(trajectory, p)
        np.testing.assert_array_equal(trajectory["r"], radius)
        np.testing.assert_array_equal(pos, repeated)
        mu = pos[2] / np.linalg.norm(pos, axis=0)
        shooter = d.shooting.Shooting_sph(
            [0, radius[0], trajectory["theta"][0], trajectory["phi"][0], 0, 0, 0], p
        )
        distance = shooter.D_nat
        exact = np.array([exact_delay(r, m) for r, m in zip(radius, mu)])
        finite = np.array([exact_delay(r, m, distance) for r, m in zip(radius, mu)])
        mutated = np.array(
            [exact_delay(r - 1, m, distance) for r, m in zip(radius, mu)]
        )
        row = {
            "period_yr": period,
            "radius_min_M": float(radius.min()),
            "radius_max_M": float(radius.max()),
            "finite_distance_max_s": float(
                np.max(np.abs(aligned(finite - exact))) * tm
            ),
        }
        for order in (1, 2):
            pn = pn_delay(radius, mu, order)
            row[f"correct_{order}pn_max_s"] = float(
                np.max(np.abs(aligned(exact - pn))) * tm
            )
            actual_pn = d.analytic_romer_shapiro_delay(trajectory, p, pn_order=order)
            finite_error = aligned(finite - actual_pn / (tm * SEC)) * tm
            row[f"matched_finite_{order}pn_max_s"] = float(np.max(np.abs(finite_error)))
            infinite_pn = d.analytic_romer_shapiro_delay(
                trajectory, p, pn_order=order, observer_distance=np.inf
            )
            np.testing.assert_allclose(infinite_pn / (tm * SEC), pn, rtol=0, atol=1e-10)
            np.testing.assert_allclose(
                finite_error, aligned(exact - pn) * tm, rtol=0, atol=2e-7
            )
            old = aligned(mutated - (pn - mu)) * tm
            row[f"legacy_formula_{order}pn_max_s"] = float(np.max(np.abs(old)))
            if period in (0.1, 1.0):
                with h5py.File(f"heatmap_{order}pn.h5", "r") as handle:
                    saved = handle["diff_matrix"][:, 0 if period == 0.1 else -1]
                row[f"saved_{order}pn_max_s"] = float(np.max(np.abs(saved)))
                row[f"saved_minus_exact_legacy_{order}pn_max_s"] = float(
                    np.max(np.abs(saved - old))
                )
        print(json.dumps(row), flush=True)
        summary.append(row)
        if args.shoot:
            for idx in (0, 20, 40, 50, 70, 90):
                sh = d.shooting.Shooting_sph(
                    [
                        0,
                        radius[idx],
                        trajectory["theta"][idx],
                        trajectory["phi"][idx],
                        0,
                        0,
                        0,
                    ],
                    p,
                )
                ic, tau = sh.find_IC()
                geo = d.sph_light.Geodesic(ic, params)
                numeric = geo.get_delay((0, tau), D_nat=sh.D_nat)
                end = geo.get_trajectory((0, tau))
                n = -1
                endpoint = d.shooting._spherical_to_cartesian(
                    end["r"][n], end["theta"][n], end["phi"][n]
                )
                target = np.array([sh.target_x, sh.target_y, sh.target_z])
                print(
                    "shoot",
                    idx,
                    "error_s",
                    (numeric - 2 * np.log(2 * distance) - finite[idx]) * tm,
                    "endpoint_error_M",
                    np.linalg.norm(endpoint - target),
                    flush=True,
                )
                assert (
                    abs((numeric - 2 * np.log(2 * distance) - finite[idx]) * tm) < 1e-6
                )
    Path("debug_delay_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # The next omitted delay term scales as 1/r after 1PN, and as 1/r^2 after 2PN.
    for mu in (-0.5, 0.2, 0.5):
        errors = []
        for r in (500.0, 1000.0, 2000.0):
            exact = exact_delay(r, mu) + 1
            errors.append([exact - pn_delay(r, mu, order) for order in (1, 2)])
        errors = np.asarray(errors)
        ratios = errors[:-1] / errors[1:]
        print("scaling", mu, ratios.tolist(), flush=True)
        np.testing.assert_allclose(ratios, [[2, 4], [2, 4]], rtol=0.05)

    # Radial light has an elementary exact Schwarzschild travel time.
    for distance in (1e4, 4e10):
        r0 = 1000.0
        geo = d.sph_light.Geodesic([0, r0, np.pi / 2, 0, 1, 0, 0], params)
        numeric = geo.get_delay((0, distance - r0), D_nat=distance)
        expected = -r0 + 2 * np.log((distance - 2) / (r0 - 2))
        np.testing.assert_allclose(numeric, expected, rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        d._remove_linear_trend(np.arange(10), 3 * np.arange(10) + 7), 0, atol=1e-12
    )
    print("All regression checks passed.", flush=True)
    if args.verify_maps:
        verify_maps()


if __name__ == "__main__":
    main()
