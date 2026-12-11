"""
TMP file for testing join the theta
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
            (1 + g_rr * dr**2 + g_thetatheta * dtheta**2 + g_phiphi * dphi**2) / g_tt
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
    delta = y[
        7
    ]  # delta is the difference of coordinate time between curved and flat, delta = t - t_flat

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
    # 设定Earth位置
    ddelta_dtau = dt_dtau  # - (dr_dtau * np.cos(theta) - r * np.sin(theta) * dtheta_dtau) # 在sph比较简单，地球设定在z轴负无穷远，角度和坐标系变换不影响这里的计算

    return np.array(
        [
            dt_dtau,
            dr_dtau,
            dtheta_dtau,
            dphi_dtau,
            ddr_dtau,
            ddtheta_dtau,
            ddphi_dtau,
            ddelta_dtau,
        ]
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
        if self.y0.size == 7:
            self.y0 = np.concatenate(
                (self.y0, np.array([0.0], dtype=np.float64))
            )  # delta initial value is set to 0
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
            "rtol": 1e-15,
            "atol": 1e-20,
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
                "delta": sol.y[7],
                "tau": sol.t,
            }
        else:
            print(f"Integration failed: {sol.message}")
            return None

    def get_delay(self, t_span, **kwargs):
        sol = self.integrate(t_span, **kwargs)
        if sol.success:
            return sol.y[7][-1]  # Return the delay (delta) component
        else:
            print(f"Integration failed: {sol.message}")
            return None
