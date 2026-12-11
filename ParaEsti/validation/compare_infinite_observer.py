"""Check finite PN endpoints, extrapolate shooting, and compare at infinity.

Run with ``python -m validation.compare_infinite_observer`` from ``ParaEsti/``.
Add ``--maps`` to write both 100x100 infinity-observer HDF5 grids.
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from validation import compare_light_delays as d
from validation.reference_schwarzschild_delay import aligned, exact_delay
from utils.constant import C_SPEED, G_NEWTON, SEC


def check_finite_pn():
    p = d.build_default_parameters()
    p.set_value("i", 0.0)
    p.set_value("omega", 0.0)
    m = G_NEWTON * p.BH.M / C_SPEED**2
    tm = m / C_SPEED
    checks = []
    for mu in (-1.0, -0.5, 0.2, 0.5):
        errors = []
        for scale in (1.0, 2.0, 4.0):
            rh, dh = 200 * scale, 500 * scale
            source, observer = rh + 1, dh + 1
            trajectory = {
                k: np.zeros(1)
                for k in ("t", "r", "theta", "phi", "tau", "dt", "dr", "dtheta", "dphi")
            }
            trajectory["r"][:] = source
            trajectory["theta"][:] = np.arccos(mu)
            trajectory["dt"][:] = 1
            if mu == -1:
                exact = -rh + 2 * np.log((observer - 2) / (source - 2))
            else:
                # Restore the harmonic baseline from the reference's areal one.
                exact = exact_delay(source, mu, observer) + 2 * np.log(2 * observer) + 1
            errors.append(
                [
                    exact
                    - d.analytic_romer_shapiro_delay(
                        trajectory, p, pn_order=order, observer_distance=observer * m
                    )[0]
                    / tm
                    for order in (1, 2)
                ]
            )
        errors = np.asarray(errors)
        ratios = errors[:-1] / errors[1:]
        np.testing.assert_allclose(ratios, [[2, 4], [2, 4]], rtol=0.03)
        row = {"mu": mu, "errors_in_M": errors.tolist(), "ratios": ratios.tolist()}
        checks.append(row)
        print("finite PN", json.dumps(row), flush=True)
    return checks


def shoot_at_distance(trajectory, idx, p, params, multiple):
    source = [
        0,
        trajectory["r"][idx],
        trajectory["theta"][idx],
        trajectory["phi"][idx],
        0,
        0,
        0,
    ]
    shooter = d.shooting.Shooting_sph(source, p)
    # Change the observer radius while preserving its direction and the emitter.
    shooter.target_x *= multiple
    shooter.target_y *= multiple
    shooter.target_z *= multiple
    shooter.D_nat *= multiple
    initial, tau = shooter.find_IC()
    ray = d.sph_light.Geodesic(initial, params)
    reduced = ray.get_delay((0, tau), D_nat=shooter.D_nat) - 2 * np.log(
        2 * shooter.D_nat
    )
    return reduced, shooter.D_nat


def check_shooting_limit():
    p = d.build_default_parameters()
    tm = G_NEWTON * p.BH.M / C_SPEED**3
    summary = []
    for period in (0.1, 0.3, 1.0):
        p.set_value("Pb", period)
        trajectory, params = d._trajectory_from_parameters(p, 100)
        pos, *_ = d.tr.get_IJK_from_trajectory(trajectory, p)
        mu = pos[2] / np.linalg.norm(pos, axis=0)
        selected = (0, 20, 40, 50, 70, 90)
        infinity = np.array(
            [exact_delay(trajectory["r"][idx], mu[idx]) for idx in selected]
        )
        shots, references = [], []
        for multiple in (1, 2, 4):
            numeric, finite = [], []
            for idx in selected:
                value, distance = shoot_at_distance(
                    trajectory, idx, p, params, multiple
                )
                numeric.append(value)
                finite.append(exact_delay(trajectory["r"][idx], mu[idx], distance))
            shots.append(numeric)
            references.append(finite)
        shots, references = np.asarray(shots), np.asarray(references)
        error_s = (shots - references) * tm / SEC
        np.testing.assert_allclose(error_s, 0, atol=1e-6)
        finite_to_infinity_s = (
            np.array([aligned(row - infinity) for row in shots]) * tm / SEC
        )
        extrapolated = 2 * shots[1:] - shots[:-1]
        extrapolation_error_s = (extrapolated - infinity) * tm / SEC
        np.testing.assert_allclose(extrapolation_error_s, 0, atol=1e-6)
        row = {
            "period_yr": period,
            "sample_indices": list(selected),
            "observer_distances_kpc": [8, 16, 32],
            "max_absolute_shooting_quadrature_error_s": np.max(
                np.abs(error_s), axis=1
            ).tolist(),
            "max_aligned_finite_minus_infinity_s": np.max(
                np.abs(finite_to_infinity_s), axis=1
            ).tolist(),
            "extrapolated_max_absolute_error_s": np.max(
                np.abs(extrapolation_error_s), axis=1
            ).tolist(),
        }
        summary.append(row)
        print("shooting limit", json.dumps(row), flush=True)
    return summary


def infinity_maps():
    with h5py.File("heatmap_2pn_corrected.h5", "r") as handle:
        periods = handle["pbs"][:]
        phase = handle["phase"][:]
    p = d.build_default_parameters()
    tm = G_NEWTON * p.BH.M / C_SPEED**3
    maps = {order: np.empty((len(phase), len(periods))) for order in (1, 2)}
    for column, period in enumerate(periods):
        p.set_value("Pb", period)
        trajectory, _ = d._trajectory_from_parameters(p, len(phase))
        pos, *_ = d.tr.get_IJK_from_trajectory(trajectory, p)
        mu = pos[2] / np.linalg.norm(pos, axis=0)
        numerical = (
            np.array([exact_delay(r, z) for r, z in zip(trajectory["r"], mu)]) * tm
        )
        for order in (1, 2):
            analytic = d.analytic_romer_shapiro_delay(
                trajectory, p, pn_order=order, observer_distance=np.inf
            )
            maps[order][:, column] = aligned(numerical - analytic) / SEC
        if (column + 1) % 20 == 0:
            print(f"Infinity maps: {column+1}/{len(periods)} periods", flush=True)

    summary = []
    for order, values in maps.items():
        with h5py.File(f"heatmap_{order}pn_infinity.h5", "w") as handle:
            handle.create_dataset("pbs", data=periods)
            handle.create_dataset("phase", data=phase)
            handle.create_dataset("diff_matrix", data=values)
            handle.attrs["pn_order"] = order
            handle.attrs["delay_unit"] = "s"
            handle.attrs["period_unit"] = "yr"
            handle.attrs["observer_distance_kpc"] = np.inf
            handle.attrs["phase_definition"] = (
                "(f_Kepler+pi)/(2*pi); Kepler times sampled as proper time"
            )
            handle.attrs["alignment"] = (
                "subtract residual at first phase in each period"
            )
            handle.attrs["numerical_method"] = (
                "exact Schwarzschild conserved-quantity quadrature"
            )
            handle.attrs["time_normalization"] = "lim[T(D)-D-2*log(2*D)] in G=c=M=1"
        with h5py.File(f"heatmap_{order}pn_corrected.h5", "r") as handle:
            finite = handle["diff_matrix"][:]
        row = {
            "pn_order": order,
            "maximum_residual_s": float(np.max(np.abs(values))),
            "max_difference_from_finite_shooting_map_s": float(
                np.max(np.abs(values - finite))
            ),
        }
        summary.append(row)
        print("infinity map", json.dumps(row), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", action="store_true")
    args = parser.parse_args()
    results = {"finite_pn": check_finite_pn(), "shooting_limit": check_shooting_limit()}
    if args.maps:
        results["infinity_maps"] = infinity_maps()
    Path("debug_observer_infinity.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    print("All observer-limit checks passed.", flush=True)
