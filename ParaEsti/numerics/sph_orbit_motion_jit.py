"""
JIT-optimized spherical orbit motion integrator.
Drop-in replacement for sph_orbit_motion with numba-accelerated RHS.
"""

import numpy as np
import numba as nb
from scipy.integrate import solve_ivp

#  y0 = np.array([t0, r0, phi0,  dr0, dphi0]) 都是定义在orbit plane上, 速度都是四速度
# params = ['epsilon','a0','b0']


@nb.njit(cache=True)
def _get_dt_particle(epsilon, a0, b0, r, dr, dphi):
    """Compute dt/dtau from the normalization condition (pure function, JIT-compiled)."""
    eps1 = 1 + epsilon
    g_tt = -(
        (1 - 2 / (eps1 * r))
        * (1 + (4 * (a0 - epsilon)) / (eps1**2 * r**2) - (2 * epsilon) / (eps1 * r))
    )
    g_rr = (1 + (2 * b0) / (eps1 * r)) ** 2 / (
        (1 - 2 / (eps1 * r))
        * (1 + (4 * (a0 - epsilon)) / (eps1**2 * r**2) - (2 * epsilon) / (eps1 * r))
    )
    g_phiphi = r**2
    dt0 = np.sqrt(np.abs((1 + g_rr * dr**2 + g_phiphi * dphi**2) / g_tt))
    return dt0


@nb.njit(cache=True)
def _geodesic_rhs(tau, y, epsilon, a0, b0):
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

    eps1 = 1 + epsilon

    # Christoffel symbols
    Gamma100 = (
        (-2 + r + epsilon * r)
        * (4 * a0 - 4 * epsilon - 2 * epsilon * eps1 * r + eps1**2 * r**2)
        * (-12 * epsilon + eps1**3 * r**2 - 4 * a0 * (-3 + r + epsilon * r))
    ) / (eps1**4 * r**5 * (2 * b0 + r + epsilon * r) ** 2)
    Gamma111 = (
        1 / r
        - eps1 / (-2 + r + epsilon * r)
        + (2 * eps1) / (2 * b0 + r + epsilon * r)
        - (2 * eps1 * (epsilon * (-1 + r) + r))
        / (4 * a0 - 4 * epsilon - 2 * epsilon * eps1 * r + eps1**2 * r**2)
    ) / 2
    Gamma133 = -(
        (8 * epsilon + eps1**3 * (-2 + r) * r**2 + 4 * a0 * (-2 + r + epsilon * r))
        / (eps1 * (2 * b0 + r + epsilon * r) ** 2)
    )
    Gamma313 = 1 / r

    dt_dtau = _get_dt_particle(epsilon, a0, b0, r, dr_dtau, dphi_dtau)
    ddr_dtau = (
        -Gamma100 * dt_dtau * dt_dtau
        - Gamma111 * dr_dtau * dr_dtau
        - Gamma133 * dphi_dtau * dphi_dtau
    )
    ddphi_dtau = -2 * Gamma313 * dr_dtau * dphi_dtau

    return np.array([dt_dtau, dr_dtau, dphi_dtau, ddr_dtau, ddphi_dtau])


def get_dt_particle(params, t, r, phi, dr, dphi):
    """Wrapper to maintain backward-compatible interface."""
    return _get_dt_particle(params["epsilon"], params["a0"], params["b0"], r, dr, dphi)


def _make_rhs_wrapper(params):
    """Create a solve_ivp-compatible wrapper that captures params."""
    epsilon = params["epsilon"]
    a0 = params["a0"]
    b0 = params["b0"]

    def rhs(tau, y):
        return _geodesic_rhs(tau, y, epsilon, a0, b0)

    return rhs


class Geodesic:
    """Drop-in replacement for sph_orbit_motion.Geodesic with JIT-compiled RHS."""

    def __init__(self, y0, params):
        self.y0 = np.array(y0, dtype=np.float64)
        self.params = params
        self._rhs = _make_rhs_wrapper(params)
        # Warm up JIT on first call (compile once, cached thereafter)
        _ = _geodesic_rhs(0.0, self.y0, params["epsilon"], params["a0"], params["b0"])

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
                "dt": get_dt_particle(
                    self.params, sol.y[0], sol.y[1], sol.y[2], sol.y[3], sol.y[4]
                ),
                "dr": sol.y[3],
                "dphi": sol.y[4],
                "tau": sol.t,
            }
        else:
            print(f"Integration failed: {sol.message}")
            return None
