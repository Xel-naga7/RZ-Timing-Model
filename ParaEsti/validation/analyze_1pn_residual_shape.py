"""Explain the corrected 1PN residual shape from the numerical delay grid."""

import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.signal import find_peaks

from validation import compare_light_delays as d
from validation.reference_schwarzschild_delay import aligned, exact_delay
from utils.constant import C_SPEED, G_NEWTON, SEC


def second_order_terms(h, mu, tm):
    """Seconds, for harmonic radius h in units of M and observer at infinity."""
    return (
        tm
        / h
        * np.array(
            [
                -4 / (1 - mu),
                -mu / 4,
                15 / 4 / np.sinc(np.arccos(-mu) / np.pi),
            ]
        )
    )


def periastron(p, trajectory):
    initial, params = d.tr.get_y0_params_from_parameters(p)
    tm = G_NEWTON * p.BH.M / C_SPEED**3

    def turning_point(tau, state):
        return state[4]

    turning_point.direction = 1
    orbit = d.om.Geodesic(initial, params)
    solution = orbit.integrate((0, 2 * p.Orbit.Pb / tm), events=turning_point)
    assert solution.success
    inside = (solution.t_events[0] >= trajectory["tau"][0]) & (
        solution.t_events[0] <= trajectory["tau"][-1]
    )
    assert inside.sum() == 1
    tau = solution.t_events[0][inside][0]
    state = solution.y_events[0][inside][0]
    mean = (2 * np.pi * tau * tm / p.Orbit.Pb + p.Orbit.sigma + np.pi) % (
        2 * np.pi
    ) - np.pi
    ecc = brentq(lambda e: e - p.Orbit.e * np.sin(e) - mean, -np.pi, np.pi)
    label = 2 * np.arctan2(
        np.sqrt(1 + p.Orbit.e) * np.sin(ecc / 2),
        np.sqrt(1 - p.Orbit.e) * np.cos(ecc / 2),
    )
    return float(np.rad2deg(label)), float(state[3])


def main():
    p = d.build_default_parameters()
    tm = G_NEWTON * p.BH.M / C_SPEED**3
    m = tm * C_SPEED
    f = np.linspace(-180, 180, 1200, endpoint=False)
    summaries = []
    for period in (0.1, 0.3, 1.0):
        p.set_value("Pb", period)
        trajectory, _ = d._trajectory_from_parameters(p, len(f))
        pos, *_ = d.tr.get_IJK_from_trajectory(trajectory, p)
        mu = pos[2] / np.linalg.norm(pos, axis=0)
        np.testing.assert_allclose(
            mu,
            np.sin(p.Orbit.i) * np.sin(p.Orbit.omega + trajectory["phi"]),
            atol=1e-12,
        )
        h = trajectory["r"] - 1
        terms = second_order_terms(h, mu, tm / SEC)
        lead = aligned(terms.sum(axis=0))
        numeric = (
            np.array(
                [
                    exact_delay(radius, cosine)
                    for radius, cosine in zip(trajectory["r"], mu)
                ]
            )
            * tm
        )
        residuals = [
            aligned(
                numeric
                - d.analytic_romer_shapiro_delay(
                    trajectory, p, pn_order=order, observer_distance=np.inf
                )
            )
            / SEC
            for order in (1, 2)
        ]
        np.testing.assert_allclose(
            residuals[0] - residuals[1], lead, atol=2e-10, rtol=0
        )
        peri_label, peri_phi = periastron(p, trajectory)
        peaks = find_peaks(residuals[0], prominence=0.001)[0]
        assert len(peaks) == 2
        dip = int(peaks[0] + np.argmin(residuals[0][peaks[0] : peaks[1]]))

        def point(k):
            return {
                "f_K_deg": float(f[k]),
                "angle_from_actual_periastron_deg": float(
                    np.rad2deg(trajectory["phi"][k] - peri_phi)
                ),
                "residual_s": float(residuals[0][k]),
                "harmonic_radius_M": float(h[k]),
                "mu": float(mu[k]),
                "T2_terms_s": terms[:, k].tolist(),
            }

        row = {
            "period_yr": period,
            "actual_periastron_f_K_deg": peri_label,
            "omega_at_actual_periastron_deg": float(
                np.rad2deg(p.Orbit.omega + peri_phi) % 360
            ),
            "peaks": [point(k) for k in peaks],
            "dip": point(dip),
            "max_remainder_after_T2_s": float(np.max(np.abs(residuals[1]))),
        }
        summaries.append(row)
        print(json.dumps(row), flush=True)
        if period == 0.1:
            with h5py.File("heatmap_1pn_infinity.h5", "r") as handle:
                np.testing.assert_allclose(
                    residuals[0][::12], handle["diff_matrix"][:, 0], atol=2e-8, rtol=0
                )
            primary = (residuals[0], lead, terms, peri_label, peaks, dip)
            with h5py.File("debug_1pn_shape.h5", "w") as handle:
                handle.create_dataset("f_K_deg", data=f)
                handle.create_dataset("exact_minus_1PN_s", data=residuals[0])
                handle.create_dataset("omitted_2PN_s", data=lead)
                handle.attrs["period_yr"] = period
                handle.attrs["eccentricity"] = p.Orbit.e
                handle.attrs["inclination_deg"] = float(np.rad2deg(p.Orbit.i))
                handle.attrs["phase_definition"] = "Nominal Kepler label f_K in degrees"

    # A Kepler ellipse isolates the viewing geometry from relativistic phase drift.
    p.set_value("Pb", 0.1)
    control_f = np.linspace(-np.pi, np.pi, 2001)
    a = (G_NEWTON * p.BH.M * (p.Orbit.Pb / (2 * np.pi)) ** 2) ** (1 / 3)
    h = a / m * (1 - p.Orbit.e**2) / (1 + p.Orbit.e * np.cos(control_f))
    controls = []
    for inc, omega in (
        (p.Orbit.i, p.Orbit.omega),
        (p.Orbit.i, np.pi / 2),
        (0.0, p.Orbit.omega),
    ):
        mu = np.sin(inc) * np.sin(omega + control_f)
        curve = aligned(second_order_terms(h, mu, tm / SEC).sum(axis=0))
        symmetry_error = float(np.max(np.abs(curve - curve[::-1])))
        peaks = find_peaks(curve, prominence=0.001)[0]
        if omega == np.pi / 2 or inc == 0:
            np.testing.assert_allclose(curve, curve[::-1], atol=2e-14, rtol=0)
        controls.append(
            (
                curve,
                {
                    "inclination_deg": float(np.rad2deg(inc)),
                    "omega_deg": float(np.rad2deg(omega)),
                    "symmetry_error_s": symmetry_error,
                    "peaks_f_deg": np.rad2deg(control_f[peaks]).tolist(),
                },
            )
        )

    with plt.rc_context(
        {
            "font.size": 11,
            "mathtext.fontset": "stix",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig, axes = plt.subplots(3, 1, figsize=(10, 10.5), layout="constrained")
        residual, lead, terms, peri_label, peaks, dip = primary
        ax = axes[0]
        ax.plot(f, residual, color="#171717", lw=2.5, label="Exact minus 1PN")
        ax.plot(f, lead, color="#dc7c18", ls="--", lw=2, label="Omitted 2PN term")
        ax.axvline(0, color="#969696", ls=":", lw=1.5, label="Nominal zero")
        ax.axvline(
            peri_label, color="#bb3658", ls=":", lw=1.8, label="Actual periastron"
        )
        for k in [*peaks, dip]:
            ax.plot(f[k], residual[k], "o", color="#171717", ms=4)
            ax.annotate(
                f"{f[k]:.1f} deg",
                (f[k], residual[k]),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=10,
            )
        ax.set(
            title="A. Corrected exact orbit: P = 0.1 yr, e = 0.8, i = 36 deg",
            ylabel="Aligned residual [s]",
            xlabel=r"Nominal Kepler label $f_K$ [deg]",
            ylim=(-0.012, 0.225),
        )
        ax.legend(loc="upper left", fontsize=9)

        ax = axes[1]
        for term, color, label in zip(
            terms,
            ("#306aab", "#898989", "#298267"),
            ("Enhanced term", "Endpoint term", "Angular term"),
        ):
            ax.plot(f, term, color=color, lw=1.8, label=label)
        ax.plot(f, terms.sum(axis=0), color="#171717", lw=2, label="Sum")
        ax.axhline(0, color="#aaaaaa", lw=0.7)
        ax.set(
            title="B. The two large 2PN terms nearly cancel around the dip",
            ylabel="2PN contribution [s]",
            xlabel=r"Nominal Kepler label $f_K$ [deg]",
        )
        ax.legend(loc="lower left", ncol=2, fontsize=9)

        ax = axes[2]
        labels = (
            r"$i=36^\circ,\ \omega=128.6^\circ$ (your orientation)",
            r"$i=36^\circ,\ \omega=90^\circ$",
            r"$i=0^\circ$ (face-on)",
        )
        for (curve, _), color, style, label in zip(
            controls, ("#171717", "#298267", "#306aab"), ("-", "--", ":"), labels
        ):
            ax.plot(
                np.rad2deg(control_f), curve, color=color, ls=style, lw=2, label=label
            )
        ax.axvline(0, color="#969696", ls=":", lw=1)
        ax.set(
            title="C. Kepler controls: orientation alone changes peak symmetry",
            ylabel="Aligned 2PN correction [s]",
            xlabel="True anomaly from periastron [deg]",
            ylim=(-0.012, 0.24),
        )
        ax.legend(loc="upper left", fontsize=9)
        for ax in axes:
            ax.set_xlim(-180, 180)
            ax.set_xticks(np.arange(-180, 181, 45))
            ax.grid(alpha=0.15)
        fig.savefig("debug_1pn_shape.png", dpi=180)
        plt.close(fig)

    Path("debug_1pn_shape.json").write_text(
        json.dumps(
            {
                "exact_orbits": summaries,
                "kepler_controls": [row for _, row in controls],
            },
            indent=2,
        )
        + "\n"
    )
    print(
        "Saved debug_1pn_shape.png, debug_1pn_shape.json, and debug_1pn_shape.h5; diagnostic checks passed."
    )


if __name__ == "__main__":
    main()
