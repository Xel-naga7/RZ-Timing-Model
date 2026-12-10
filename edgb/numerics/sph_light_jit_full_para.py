"""
JIT-optimized spherical light integrator.
"""

import numpy as np
import numba as nb
from scipy.integrate import solve_ivp

#  y0 = np.array([t0, r0, phi0,  dr0, dphi0]) 都是定义在orbit plane上, 速度都是四速度
# params = ['epsilon','a0','b0']


@nb.njit(cache=True)
def _get_dt_light(epsilon, a0, b0, a1, b1, a2, b2, r, dr, dphi):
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
    g_phiphi = r**2
    dt0 = np.sqrt(np.abs((0 + g_rr * dr**2 + g_phiphi * dphi**2) / g_tt))
    return dt0


@nb.njit(cache=True)
def _geodesic_rhs(tau, y, epsilon, a0, b0, a1, b1, a2, b2):
    """
    RHS of the geodesic equation in spherically symmetric RZ spacetime.
    y = [t, r, phi, dr_dtau, dphi_dtau]
    Returns dy/dtau (5-vector).
    """
    t = y[0]
    r = y[1]
    phi = y[2]
    dr_dtau = y[3]
    dphi_dtau = y[4]
    delta = y[
        5
    ]  # delta is the difference of coordinate time between curved and flat, delta = t - t_flat

    # Christoffel symbols
    Gamma100 = -(
        (
            (
                (2 * r**2) / (1 + epsilon)
                - r**3
                - (4 * a0 * (-2 + r + epsilon * r)) / (1 + epsilon) ** 3
                + (2 * epsilon * (-4 + (1 + epsilon) ** 2 * r**2)) / (1 + epsilon) ** 3
                + (16 * a1)
                / (
                    (1 + epsilon) ** 3
                    * ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r))
                )
                - (8 * a1 * r)
                / (
                    (1 + epsilon) ** 2
                    * ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r))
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
                    - (
                        4
                        * a1
                        * (3 * (1 + epsilon) * r + a2 * (-4 + 3 * (1 + epsilon) * r))
                    )
                    / ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r)) ** 2
                )
            )
        )
        / (
            (1 + epsilon) ** 2
            * r**6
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
            ** 2
        )
    )
    Gamma111 = -(
        (
            (
                (2 * r**2) / (1 + epsilon)
                - r**3
                - (4 * a0 * (-2 + r + epsilon * r)) / (1 + epsilon) ** 3
                + (2 * epsilon * (-4 + (1 + epsilon) ** 2 * r**2)) / (1 + epsilon) ** 3
                + (16 * a1)
                / (
                    (1 + epsilon) ** 3
                    * ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r))
                )
                - (8 * a1 * r)
                / (
                    (1 + epsilon) ** 2
                    * ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r))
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
                            * (
                                3 * (1 + epsilon) * r
                                + a2 * (-4 + 3 * (1 + epsilon) * r)
                            )
                        )
                        / ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r)) ** 2
                    )
                )
            )
        )
        / (
            (1 + epsilon) ** 2
            * r**6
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
    )
    Gamma133 = (
        (2 * r**2) / (1 + epsilon)
        - r**3
        - (4 * a0 * (-2 + r + epsilon * r)) / (1 + epsilon) ** 3
        + (2 * epsilon * (-4 + (1 + epsilon) ** 2 * r**2)) / (1 + epsilon) ** 3
        + (16 * a1)
        / ((1 + epsilon) ** 3 * ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r)))
        - (8 * a1 * r)
        / ((1 + epsilon) ** 2 * ((1 + epsilon) * r + a2 * (-2 + r + epsilon * r)))
    ) / (
        (2 * b0) / (1 + epsilon)
        + r
        + (4 * b1) / ((1 + epsilon) * ((1 + epsilon) * r + b2 * (-2 + r + epsilon * r)))
    ) ** 2
    Gamma313 = 1 / r

    dt_dtau = _get_dt_light(epsilon, a0, b0, a1, b1, a2, b2, r, dr_dtau, dphi_dtau)
    ddr_dtau = (
        -Gamma100 * dt_dtau * dt_dtau
        - Gamma111 * dr_dtau * dr_dtau
        - Gamma133 * dphi_dtau * dphi_dtau
    )
    ddphi_dtau = -2 * Gamma313 * dr_dtau * dphi_dtau
    ddelta_dtau = dt_dtau - (dr_dtau * np.cos(phi) - r * np.sin(phi) * dphi_dtau)

    return np.array([dt_dtau, dr_dtau, dphi_dtau, ddr_dtau, ddphi_dtau, ddelta_dtau])


def get_dt_light(params, t, r, phi, dr, dphi):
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
        dr,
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
        if self.y0.size == 5:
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
                "phi": sol.y[2],
                "dt": get_dt_light(
                    self.params, sol.y[0], sol.y[1], sol.y[2], sol.y[3], sol.y[4]
                ),
                "dr": sol.y[3],
                "dphi": sol.y[4],
                "delta": sol.y[5],
                "tau": sol.t,
            }
        else:
            print(f"Integration failed: {sol.message}")
            return None

    def get_delay(self, t_span, **kwargs):
        sol = self.integrate(t_span, **kwargs)
        if sol.success:
            return sol.y[5][-1]  # Return the delay (delta) component
        else:
            print(f"Integration failed: {sol.message}")
            return None
