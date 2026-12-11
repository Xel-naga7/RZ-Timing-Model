"""
JIT-optimized spherical light integrator.
For sph case light, we also want to change the theta, which is for the purpose of calculating the Shapiro delay(related to the Earth's fixed position)
"""

import numpy as np
import numba as nb
from scipy.integrate import solve_ivp

#  y0 = np.array([t0, r0, theta0, phi0,  dr0, dtheta0, dphi0])
# params = ['epsilon','a0','b0']


@nb.njit(cache=True)
def _get_dt_light(epsilon, a0, b0, a1, b1, a2, b2, r, theta, dr, dtheta, dphi):
    """Compute dt/dtau from the normalization condition (pure function, JIT-compiled)."""
    g_tt = -(
        (1 - 2 / ((1 + epsilon) * r))
        * (
            1
            + (4 * (a0 - epsilon)) / ((1 + epsilon) ** 2 * r**2)
            - (2 * epsilon) / ((1 + epsilon) * r)
            + (8 * a1)
            / ((1 + epsilon) ** 3 * (1 + a2 * (1 - 2 / ((1 + epsilon) * r))) * r**3)
        )
    )
    g_rr = (
        1
        + (4 * b1)
        / ((1 + epsilon) ** 2 * (1 + b2 * (1 - 2 / ((1 + epsilon) * r))) * r**2)
        + (2 * b0) / ((1 + epsilon) * r)
    ) ** 2 / (
        (1 - 2 / ((1 + epsilon) * r))
        * (
            1
            + (8 * a1)
            / ((1 + epsilon) ** 3 * (1 + a2 * (1 - 2 / ((1 + epsilon) * r))) * r**3)
            + (4 * (a0 - epsilon)) / ((1 + epsilon) ** 2 * r**2)
            - (2 * epsilon) / ((1 + epsilon) * r)
        )
    )
    g_thetatheta = r**2
    g_phiphi = r**2 * np.sin(theta) ** 2
    dt0 = np.sqrt(
        np.abs(
            (0 + g_rr * dr**2 + g_thetatheta * dtheta**2 + g_phiphi * dphi**2) / g_tt
        )
    )  # 这里和axis不同，不需要fsolve由于没有交叉项
    return dt0


@nb.njit(cache=True)
def _geodesic_rhs(tau, y, epsilon, a0, b0, a1, b1, a2, b2):
    """
    RHS of the geodesic equation in spherically symmetric RZ spacetime.
    y = [t, r, theta, phi, dr_dtau, dtheta_dtau, dphi_dtau]
    Returns dy/dtau (7-vector).
    """
    t = y[0]
    r = y[1]
    theta = y[2]
    phi = y[3]
    dr_dtau = y[4]
    dtheta_dtau = y[5]
    dphi_dtau = y[6]

    # Christoffel symbols
    Gamma100 = (
        (-2 + r + epsilon * r)
        * ((1 + epsilon) * r + b2 * (-2 + r + epsilon * r)) ** 2
        * (
            8 * a1
            + ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r))
            * (
                4 * a0
                + epsilon**2 * (-2 + r) * r
                + r**2
                + 2 * epsilon * (-2 - r + r**2)
            )
        )
        * (
            (1 + epsilon)
            * r
            * (
                1
                + (4 * (a0 - epsilon)) / ((1 + epsilon) ** 2 * r**2)
                - (2 * epsilon) / (r + epsilon * r)
                + (8 * a1)
                / (
                    (1 + epsilon) ** 2
                    * r**2
                    * ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r))
                )
            )
            + (1 - 2 / (r + epsilon * r))
            * (
                -4 * a0
                + 4 * epsilon
                + epsilon * (1 + epsilon) * r
                - (4 * a1 * (3 * (1 + epsilon) * r + a2 * (-4 + 3 * (1 + epsilon) * r)))
                / ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r)) ** 2
            )
        )
    ) / (
        (1 + epsilon) ** 3
        * r**4
        * ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r))
        * (
            4 * b1
            + (2 * b0 + r + epsilon * r)
            * ((1 + epsilon) * r + b2 * (-2 + r + epsilon * r))
        )
        ** 2
    )
    Gamma111 = (
        (-2 + r + epsilon * r)
        * ((1 + epsilon) * r + b2 * (-2 + r + epsilon * r)) ** 2
        * (
            1
            + (2 * b0) / (r + epsilon * r)
            + (4 * b1)
            / ((1 + epsilon) * r * ((1 + epsilon) * r + b2 * (-2 + r + epsilon * r)))
        )
        * (
            8 * a1
            + ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r))
            * (
                4 * a0
                + epsilon**2 * (-2 + r) * r
                + r**2
                + 2 * epsilon * (-2 - r + r**2)
            )
        )
        * (
            -(
                (1 + epsilon)
                * r
                * (
                    1
                    + (4 * (a0 - epsilon)) / ((1 + epsilon) ** 2 * r**2)
                    - (2 * epsilon) / (r + epsilon * r)
                    + (8 * a1)
                    / (
                        (1 + epsilon) ** 2
                        * r**2
                        * ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r))
                    )
                )
                * (
                    1
                    + (2 * b0) / (r + epsilon * r)
                    + (4 * b1)
                    / (
                        (1 + epsilon)
                        * r
                        * ((1 + epsilon) * r + b2 * (-2 + r + epsilon * r))
                    )
                )
            )
            + (1 - 2 / (r + epsilon * r))
            * (
                2
                * (1 + epsilon)
                * r
                * (
                    1
                    + (4 * (a0 - epsilon)) / ((1 + epsilon) ** 2 * r**2)
                    - (2 * epsilon) / (r + epsilon * r)
                    + (8 * a1)
                    / (
                        (1 + epsilon) ** 2
                        * r**2
                        * ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r))
                    )
                )
                * (
                    -b0
                    - (4 * b1 * ((1 + epsilon) * r + b2 * (-1 + r + epsilon * r)))
                    / ((1 + epsilon) * r + b2 * (-2 + r + epsilon * r)) ** 2
                )
                - (
                    1
                    + (2 * b0) / (r + epsilon * r)
                    + (4 * b1)
                    / (
                        (1 + epsilon)
                        * r
                        * ((1 + epsilon) * r + b2 * (-2 + r + epsilon * r))
                    )
                )
                * (
                    -4 * a0
                    + 4 * epsilon
                    + epsilon * (1 + epsilon) * r
                    - (
                        4
                        * a1
                        * (3 * (1 + epsilon) * r + a2 * (-4 + 3 * (1 + epsilon) * r))
                    )
                    / ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r)) ** 2
                )
            )
        )
    ) / (
        (1 + epsilon) ** 3
        * r**4
        * ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r))
        * (1 - 2 / (r + epsilon * r)) ** 2
        * (
            1
            + (4 * (a0 - epsilon)) / ((1 + epsilon) ** 2 * r**2)
            - (2 * epsilon) / (r + epsilon * r)
            + (8 * a1)
            / (
                (1 + epsilon) ** 2
                * r**2
                * ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r))
            )
        )
        ** 2
        * (
            4 * b1
            + (2 * b0 + r + epsilon * r)
            * ((1 + epsilon) * r + b2 * (-2 + r + epsilon * r))
        )
        ** 2
    )
    Gamma122 = -(
        (
            (-2 + r + epsilon * r)
            * ((1 + epsilon) * r + b2 * (-2 + r + epsilon * r)) ** 2
            * (
                8 * a1
                + ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r))
                * (
                    4 * a0
                    + epsilon**2 * (-2 + r) * r
                    + r**2
                    + 2 * epsilon * (-2 - r + r**2)
                )
            )
        )
        / (
            (1 + epsilon)
            * ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r))
            * (
                4 * b1
                + (2 * b0 + r + epsilon * r)
                * ((1 + epsilon) * r + b2 * (-2 + r + epsilon * r))
            )
            ** 2
        )
    )
    Gamma133 = -(
        (
            (-2 + r + epsilon * r)
            * ((1 + epsilon) * r + b2 * (-2 + r + epsilon * r)) ** 2
            * (
                8 * a1
                + ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r))
                * (
                    4 * a0
                    + epsilon**2 * (-2 + r) * r
                    + r**2
                    + 2 * epsilon * (-2 - r + r**2)
                )
            )
            * np.sin(theta) ** 2
        )
        / (
            (1 + epsilon)
            * ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r))
            * (
                4 * b1
                + (2 * b0 + r + epsilon * r)
                * ((1 + epsilon) * r + b2 * (-2 + r + epsilon * r))
            )
            ** 2
        )
    )
    Gamma212 = 1 / r
    Gamma233 = -(np.cos(theta) * np.sin(theta))
    Gamma313 = 1 / r
    Gamma323 = 1 / np.tan(theta)

    # differential equations
    dt_dtau = _get_dt_light(
        epsilon, a0, b0, a1, b1, a2, b2, r, theta, dr_dtau, dtheta_dtau, dphi_dtau
    )
    ddr_dtau = (
        -Gamma100 * dt_dtau * dt_dtau
        - Gamma111 * dr_dtau * dr_dtau
        - Gamma122 * dtheta_dtau * dtheta_dtau
        - Gamma133 * dphi_dtau * dphi_dtau
    )
    ddtheta_dtau = (
        -2 * Gamma212 * dr_dtau * dtheta_dtau - Gamma233 * dphi_dtau * dphi_dtau
    )
    ddphi_dtau = (
        -2 * Gamma313 * dr_dtau * dphi_dtau - 2 * Gamma323 * dtheta_dtau * dphi_dtau
    )

    return np.array(
        [dt_dtau, dr_dtau, dtheta_dtau, dphi_dtau, ddr_dtau, ddtheta_dtau, ddphi_dtau]
    )


def get_dt_light(params, t, r, theta, phi, dr, dtheta, dphi):
    """Wrapper to maintain backward-compatible interface."""
    return _get_dt_light(
        params["epsilon"],
        params["a0"],
        params["b0"],
        params["a1"],
        params["b1"],
        params["a2"],
        params["b2"],
        r,
        theta,
        dr,
        dtheta,
        dphi,
    )


def _make_rhs_wrapper(params):
    """Create a solve_ivp-compatible wrapper that captures params."""
    epsilon = params["epsilon"]
    a0 = params["a0"]
    b0 = params["b0"]
    a1 = params["a1"]
    b1 = params["b1"]
    a2 = params["a2"]
    b2 = params["b2"]

    def rhs(tau, y):
        return _geodesic_rhs(tau, y, epsilon, a0, b0, a1, b1, a2, b2)

    return rhs


class Geodesic:
    """Drop-in replacement for sph_orbit_motion.Geodesic with JIT-compiled RHS."""

    def __init__(self, y0, params):
        self.y0 = np.array(y0, dtype=np.float64)
        self.params = params
        self._rhs = _make_rhs_wrapper(params)
        # Warm up JIT on first call (compile once, cached thereafter)
        _ = _geodesic_rhs(
            0.0,
            self.y0,
            params["epsilon"],
            params["a0"],
            params["b0"],
            params["a1"],
            params["b1"],
            params["a2"],
            params["b2"],
        )

    def integrate(self, t_span, **kwargs):
        default_kwargs = {
            "rtol": 1e-13,
            "atol": 1e-13,
            "method": "DOP853",
            "events": None,
        }
        default_kwargs.update(kwargs)
        sol = solve_ivp(self._rhs, t_span, self.y0, **default_kwargs)
        return sol

    def get_trajectory(self, t_span, **kwargs):
        sol = self.integrate(t_span, **kwargs)
        if sol.success:
            return {
                "t": sol.y[0],
                "r": sol.y[1],
                "theta": sol.y[2],
                "phi": sol.y[3],
                "dt": get_dt_light(
                    self.params,
                    sol.y[0],
                    sol.y[1],
                    sol.y[2],
                    sol.y[3],
                    sol.y[4],
                    sol.y[5],
                    sol.y[6],
                ),
                "dr": sol.y[4],
                "dtheta": sol.y[5],
                "dphi": sol.y[6],
                "tau": sol.t,
            }
        else:
            print(f"Integration failed: {sol.message}")
            return None

    def get_delay(self, t_span, D_nat=4e10, **kwargs):
        """Integrate t-r to the observer sphere, avoiding subtraction of T ~ D.

        D_nat must match the shooting target. The initial photon direction still
        comes from shooting; the radius event removes the residual radial miss.
        """
        p = self.params

        def rhs(tau, y):
            dy = self._rhs(tau, y)
            dt, dr = dy[0], y[4]
            if dr > 0:
                r, theta = y[1], y[2]
                h = 2 / ((1 + p["epsilon"]) * r)
                correction = (
                    (p["a0"] - p["epsilon"]) * h * h
                    - p["epsilon"] * h
                    + p["a1"] * h**3 / (1 + p["a2"] * (1 - h))
                )
                am1 = correction - h * (1 + correction)
                bm1 = p["b0"] * h + p["b1"] * h * h / (1 + p["b2"] * (1 - h))
                a = 1 + am1
                # Rationalize dt-dr where both approach the same value.
                radial = (bm1 - am1) * (2 + bm1 + am1) * dr * dr / (a * a)
                angular = r * r * (y[5] ** 2 + np.sin(theta) ** 2 * y[6] ** 2) / a
                dy[0] = (radial + angular) / (dt + dr)
            else:
                dy[0] = dt - dr
            return dy

        def observer(tau, y):
            return y[1] - D_nat

        observer.terminal = True
        observer.direction = 1
        y0 = self.y0.copy()
        y0[0] = 0.0
        options = {"rtol": 1e-13, "atol": 1e-13, "method": "DOP853"}
        options.update(kwargs)
        options["events"] = observer
        start, stop = t_span
        sol = solve_ivp(rhs, (start, stop + 0.01 * (stop - start)), y0, **options)
        if not sol.success or not len(sol.t_events[0]):
            raise RuntimeError(f"Light ray did not reach observer: {sol.message}")
        return sol.y_events[0][0, 0] - y0[1]
