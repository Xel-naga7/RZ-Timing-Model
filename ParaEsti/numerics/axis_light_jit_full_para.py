"""
JIT-optimized axisymmetric light integrator.
"""

import numpy as np
import numba as nb
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve


@nb.njit(cache=True, fastmath=True)
def geodesic_rhs(tau, y, epsilon0, A, a20, a00, b00, a01, a21, w01, w21, b01, b21):
    """
    RHS of the geodesic equation in axisymmetric RZ spacetime (full parameters).
    y = [t, r, theta, phi, dt_dtau, dr_dtau, dtheta_dtau, dphi_dtau, delta]
    Returns dy/dtau (9-vector).
    """
    t, r, theta, phi, dt_dtau, dr_dtau, dtheta_dtau, dphi_dtau, delta = (
        y[0],
        y[1],
        y[2],
        y[3],
        y[4],
        y[5],
        y[6],
        y[7],
        y[8],
    )

    # === CSE intermediate variables ===
    x0 = r**3
    x1 = 2 * x0
    x2 = 8 * w01
    x3 = epsilon0 + 1
    x4 = x3**3
    x5 = r * x4
    x6 = A * x5
    x7 = np.cos(theta)
    x8 = x7**2
    x9 = 8 * w21
    x10 = A**3
    x11 = x10 * x4
    x12 = r * (x2 + x6) - x8 * (-r * x9 + x11)
    x13 = w21 * x8
    x14 = 4 * w01 + x6
    x15 = 4 * x13 + x14
    x16 = np.sin(theta)
    x17 = x16**2
    x18 = x15 * x17
    x19 = x12 * x18
    x20 = 16 * w01
    x21 = r**2
    x22 = A * x21
    x23 = x7**4
    x24 = 2 * A
    x25 = a20 + a21
    x26 = r * x25
    x27 = A**2
    x28 = 4 * x27
    x29 = x10 * x2
    x30 = x0 * x25
    x31 = A**4
    x32 = x31 * x5
    x33 = x15**2
    x34 = x21 * x33
    x35 = 4 * x17
    x36 = x34 * x35
    x37 = x27 * x8
    x38 = x21 + x37
    x39 = x38**2
    x40 = x3**2
    x41 = epsilon0 * r
    x42 = r + x41
    x43 = x42 - 2
    x44 = 8 * a21
    x45 = x44 * x8
    x46 = x40 * x43 * x45
    x47 = r * x3
    x48 = x47 - 2
    x49 = -x48
    x50 = 8 * a01
    x51 = x27 * x40
    x52 = 4 * x47 * (a00 - epsilon0 + 0.25 * x51)
    x53 = x0 * x4
    x54 = 2 * x21
    x55 = epsilon0 * x54
    x56 = -x40 * x55 + x52 + x53
    x57 = x50 + x56
    x58 = x40 * x57
    x59 = x36 + x39 * x46 + x39 * x49 * x58
    x60 = 8 * x26
    x61 = x21 * x4
    x62 = x27 * x61
    x63 = x15 * x24 + x38 * x61 - x60 * x8 + x62
    x64 = 3 * x47 - 8
    x65 = x38**3
    x66 = x40 * x65
    x67 = 4 * a21
    x68 = x67 * x8
    x69 = 8 * x38
    x70 = x18 * x21
    x71 = epsilon0 * x21
    x72 = 12 * a01 - x40 * x71 + x52
    x73 = x59 * (
        x22 * (x20 + x6 * (r + 3))
        + x23 * x28 * (w21 * x24 - x26)
        + x8 * (16 * w21 * x22 + x29 - 12 * x30 + x32)
    ) - x63 * (
        -8 * x17 * x34 * x37
        + x49 * x66 * x72
        + x58 * x65
        + x64 * x66 * x68
        + x69 * x70 * (6 * w01 + 6 * x13 + x6)
    )
    x74 = -x73
    x75 = A * x2
    x76 = r**4
    x77 = x4 * x76
    x78 = r + 2
    x79 = r * x27
    x80 = x4 * x79
    x81 = A * x9
    x82 = -x60 + x62 + x81
    x83 = x75 + x77 + x78 * x80 + x8 * x82
    x84 = x83 / x63**2
    x85 = 1 / x65
    x86 = 1 / x43
    x87 = x86 / x40
    x88 = x85 * x87
    x89 = 4 * a00
    x90 = epsilon0**2
    x91 = 2 * r
    x92 = x21 * x90
    x93 = -x45 + x50
    x94 = (
        x47 * (-4 * epsilon0 + x21 - 2 * x41 + x51 + x55 + x89 - x90 * x91 + x92) + x93
    )
    x95 = 1 / x94
    x96 = 1 / r
    x97 = x95 * x96
    x98 = 1 / x21
    x99 = -8 * A * w21 * x21 + x29 + 8 * x30 + x32 * x78
    x100 = 2 * x27
    x101 = 2 * a21 * x43 * x66 - x21 * x33 * (x100 * x17 + x38) + x38 * x70 * x9
    x102 = 4 * x63
    x103 = x16 * x7
    x104 = x21 * x95
    x105 = 4 * a20 + x67
    x106 = x105 - x80
    x107 = x2 * x27
    x108 = r * x11
    x109 = 32 * w01
    x110 = w21 * x21
    x111 = 1 / x39
    x112 = x111 * x87
    x113 = x16**3 * x7 * x95
    x114 = x83 ** (-2)
    x115 = 4 * b01 + 4 * b21 * x8
    x116 = x115 + x47 * (2 * b00 + x42)
    x117 = x43 * x94 / x116**2
    x118 = x85 / x4
    x119 = x117 * x118
    x120 = x119 * x17 * x21
    x121 = 1 / x38
    x122 = x56 + x93
    x123 = x116 * x38
    x124 = x86 / x116
    x125 = x103 * x121
    x126 = x125 * x48 * (x122 * (b21 * x69 + x116 * x27) + x123 * x44)
    x127 = x23 * x27
    x128 = r * (x75 - x77 + x80)
    x129 = x8 * (-r * x81 + x100 * x53 + 4 * x21 * x25 + x31 * x4 * (r + 1))
    x130 = x101 * x102 + x59 * x99
    x131 = x103 * x118
    x132 = w21 * x27
    x133 = x10 * x91
    x134 = epsilon0 * x0
    x135 = 6 * A
    x136 = 6 * x10
    x137 = x0 * x90
    x138 = epsilon0**3
    x139 = x0 * x138
    x140 = np.cos(4 * theta)
    x141 = r * x90
    x142 = 2 * theta
    x143 = np.cos(x142)
    x144 = 4 * x27 + 4 * x54
    x145 = (
        w21 * x143 * x144
        + x0 * x24
        + x107
        + x132 * x140
        + 3 * x132
        + x133 * x138
        + x133
        + x134 * x135
        + x135 * x137
        + x136 * x141
        + x136 * x41
        + x139 * x24
        + x2 * x21
    )
    x146 = r**6
    x147 = 8 * x146
    x148 = 64 * w01
    x149 = r * x31
    x150 = 16 * x149
    x151 = 24 * x146
    x152 = 24 * x79
    x153 = 16 * x27
    x154 = x153 * x76
    x155 = 11 * x21 * x31
    x156 = 48 * x27
    x157 = x156 * x76
    x158 = 33 * x31
    x159 = x143 * x82
    x160 = (
        -a20 * x152
        - a21 * x152
        + epsilon0 * x151
        + epsilon0 * x157
        + 24 * w21 * x10
        + x0 * x153
        + x10 * x148
        + x134 * x156
        + x137 * x156
        + x138 * x147
        + x138 * x150
        + x138 * x154
        + x138 * x155
        + x139 * x153
        + x140 * x27 * x82
        + x144 * x159
        + x147
        + x148 * x22
        + 48 * x149 * x90
        + x150
        + x151 * x90
        + x154
        + x155
        + x157 * x90
        + x158 * x71
        + x158 * x92
        + 48 * x31 * x41
    )
    x161 = np.sin(x142)
    x162 = 3 * r
    x163 = 3 * x0
    x164 = 1 / (
        (8 * A * (2 * w01 + w21) + x159 + x80 * (x162 + 4) - x91 * (x105 - x53))
        * (
            epsilon0 * x163
            + r * x89
            + x0
            - x138 * x54
            + x138 * x79
            + x139
            - 4 * x141
            - x143 * x67
            + x162 * x27 * x90
            + x163 * x90
            + 3 * x27 * x41
            + x41 * x89
            - 4 * x41
            + x50
            - x55
            - x67
            + x79
            - 4 * x92
        )
    )
    x165 = x164 * (x111 * x36 + x46 - x48 * x58)
    x166 = x111 * x15
    x167 = x114 * x166
    x168 = x121 * x87
    x169 = 1 / x17

    # === Christoffel symbols ===
    Gamma001 = -x88 * x97 * (x1 * x19 - x74 * x84)
    Gamma002 = (
        -x103
        * x104
        * x88
        * (
            4 * x15 * (w21 * x35 * x38 - x15 * (x21 + x27))
            + x84 * x98 * (-x101 * x102 - x59 * x99)
        )
    )
    Gamma013 = (
        x104
        * x112
        * x17
        * (
            x106 * x23 * x9
            - x5 * (3 * A * x53 + x107 + x108 + x20 * x21)
            + x8
            * (
                a20 * x109
                + a21 * x109
                - x5 * (x108 + 16 * x110 + 8 * x27 * (w01 + w21))
            )
        )
    )
    Gamma023 = (
        -x1
        * x112
        * x113
        * (8 * a20 * x14 + x14 * x44 - x5 * (x108 - 4 * x110 + x28 * (w01 - w21)))
    )
    Gamma100 = -x114 * x119 * x73 * x96
    Gamma103 = -x12 * x120
    Gamma111 = (
        -x121
        * x124
        * x97
        * (
            x122 * x48 * (x116 * x37 + 2 * x38 * (b00 * x47 + x115))
            + x123 * (-x48 * x72 + x57 + x64 * x68)
        )
    )
    Gamma112 = -x124 * x126 * x95
    Gamma122 = -x0 * x117 * x121
    Gamma133 = x120 * (x106 * x127 + x128 - x129)
    Gamma200 = x114 * x130 * x131 * x98
    Gamma203 = x131 * x145
    Gamma211 = x116 * x126 * x98 / (x43**2 * x94**2)
    Gamma212 = r * x121
    Gamma222 = -x125 * x27
    Gamma233 = -0.0625 * x118 * x160 * x161
    Gamma301 = -2 * x168 * (x12 * x165 - x167 * x74 * x97)
    Gamma302 = x168 * x169 * (2 * x113 * x130 * x167 + x145 * x161 * x165)
    Gamma313 = -2 * x88 * (x104 * x19 + x164 * x59 * (-x106 * x127 - x128 + x129))
    Gamma323 = 0.125 * x161 * x168 * (8 * x104 * x145 * x166 - x160 * x165 * x169)

    # === Geodesic equations ===
    ddt_dtau = (
        -2 * Gamma001 * dt_dtau * dr_dtau
        - 2 * Gamma002 * dt_dtau * dtheta_dtau
        - 2 * Gamma013 * dr_dtau * dphi_dtau
        - 2 * Gamma023 * dtheta_dtau * dphi_dtau
    )
    ddr_dtau = (
        -Gamma100 * dt_dtau**2
        - 2 * Gamma103 * dt_dtau * dphi_dtau
        - Gamma111 * dr_dtau**2
        - 2 * Gamma112 * dr_dtau * dtheta_dtau
        - Gamma122 * dtheta_dtau**2
        - Gamma133 * dphi_dtau**2
    )
    ddtheta_dtau = (
        -Gamma200 * dt_dtau**2
        - 2 * Gamma203 * dt_dtau * dphi_dtau
        - Gamma211 * dr_dtau**2
        - 2 * Gamma212 * dr_dtau * dtheta_dtau
        - Gamma222 * dtheta_dtau**2
        - Gamma233 * dphi_dtau**2
    )
    ddphi_dtau = (
        -2 * Gamma301 * dt_dtau * dr_dtau
        - 2 * Gamma302 * dt_dtau * dtheta_dtau
        - 2 * Gamma313 * dr_dtau * dphi_dtau
        - 2 * Gamma323 * dtheta_dtau * dphi_dtau
    )
    ddelta_dtau = dt_dtau - np.sqrt(
        dr_dtau**2 + (r * dtheta_dtau) ** 2 + (r * np.sin(theta) * dphi_dtau) ** 2
    )

    return np.array(
        [
            dt_dtau,
            dr_dtau,
            dtheta_dtau,
            dphi_dtau,
            ddt_dtau,
            ddr_dtau,
            ddtheta_dtau,
            ddphi_dtau,
            ddelta_dtau,
        ]
    )


def _make_rhs_wrapper(params):
    """Create a solve_ivp-compatible wrapper that captures params."""
    epsilon0 = params["epsilon0"]
    A = params["A"]
    a20 = params["a20"]
    a00 = params["a00"]
    b00 = params["b00"]
    a01 = params["a01"]
    a21 = params["a21"]
    w01 = params["w01"]
    w21 = params["w21"]
    b01 = params["b01"]
    b21 = params["b21"]

    def rhs(tau, y):
        return geodesic_rhs(
            tau, y, epsilon0, A, a20, a00, b00, a01, a21, w01, w21, b01, b21
        )

    return rhs


class Geodesic:
    """Drop-in replacement for axis_orbit_motion.Geodesic with JIT-compiled RHS."""

    def __init__(self, y0, params):
        self.y0 = np.array(y0, dtype=np.float64)
        if self.y0.size == 8:
            self.y0 = np.concatenate((self.y0, np.array([0.0], dtype=np.float64)))
        self.params = params
        self._rhs = _make_rhs_wrapper(params)
        _ = geodesic_rhs(
            0.0,
            self.y0,
            params["epsilon0"],
            params["A"],
            params["a20"],
            params["a00"],
            params["b00"],
            params["a01"],
            params["a21"],
            params["w01"],
            params["w21"],
            params["b01"],
            params["b21"],
        )

    def integrate(self, t_span, **kwargs):
        default_kwargs = {
            "rtol": 1e-14,
            "atol": 1e-17,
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
                "dt_dtau": sol.y[4],
                "dr_dtau": sol.y[5],
                "dtheta_dtau": sol.y[6],
                "dphi_dtau": sol.y[7],
                "delta": sol.y[8],
                "tau": sol.t,
            }
        else:
            print(f"Integration failed: {sol.message}")
            return None

    def get_delay(self, t_span, **kwargs):
        sol = self.integrate(t_span, **kwargs)
        if sol.success:
            return sol.y[8][-1]
        else:
            print(f"Integration failed: {sol.message}")
            return None


def get_dt_light(params, t, r, theta, phi, dr, dtheta, dphi):
    epsilon0 = params["epsilon0"]
    A = params["A"]
    a20 = params["a20"]
    a00 = params["a00"]
    b00 = params["b00"]
    a01 = params["a01"]
    a21 = params["a21"]
    w01 = params["w01"]
    w21 = params["w21"]
    b01 = params["b01"]
    b21 = params["b21"]

    g_tt = (
        -(
            (1 - 2 / ((1 + epsilon0) * r))
            * (
                1
                + (8 * a01) / ((1 + epsilon0) ** 3 * r**3)
                + (4 * (a00 - epsilon0 + (A**2 * (1 + epsilon0) ** 2) / 4.0))
                / ((1 + epsilon0) ** 2 * r**2)
                - (2 * epsilon0) / ((1 + epsilon0) * r)
            )
        )
        - (
            (16 * a21) / ((1 + epsilon0) ** 4 * r**4)
            - (8 * a21) / ((1 + epsilon0) ** 3 * r**3)
        )
        * np.cos(theta) ** 2
        + (
            (
                (2 * A) / r**2
                + (8 * w01) / ((1 + epsilon0) ** 3 * r**3)
                + (8 * w21 * np.cos(theta) ** 2) / ((1 + epsilon0) ** 3 * r**3)
            )
            ** 2
            * np.sin(theta) ** 2
        )
        / (1 + (A**2 * np.cos(theta) ** 2) / r**2) ** 2
    ) / (
        1
        + (
            A**2 / r**2
            + (8 * (-a20 - a21) * np.cos(theta) ** 2) / ((1 + epsilon0) ** 3 * r**3)
        )
        / (1 + (A**2 * np.cos(theta) ** 2) / r**2)
        + (
            A
            * (
                (2 * A) / r**2
                + (8 * w01) / ((1 + epsilon0) ** 3 * r**3)
                + (8 * w21 * np.cos(theta) ** 2) / ((1 + epsilon0) ** 3 * r**3)
            )
        )
        / (r * (1 + (A**2 * np.cos(theta) ** 2) / r**2))
    )
    g_tphi = -(
        (
            r
            * (
                (2 * A) / r**2
                + (8 * w01) / ((1 + epsilon0) ** 3 * r**3)
                + (8 * w21 * np.cos(theta) ** 2) / ((1 + epsilon0) ** 3 * r**3)
            )
            * np.sin(theta) ** 2
        )
        / (1 + (A**2 * np.cos(theta) ** 2) / r**2)
    )
    g_rr = (
        (1 + (A**2 * np.cos(theta) ** 2) / r**2)
        * (
            1
            + (4 * b01) / ((1 + epsilon0) ** 2 * r**2)
            + (2 * b00) / ((1 + epsilon0) * r)
            + (4 * b21 * np.cos(theta) ** 2) / ((1 + epsilon0) ** 2 * r**2)
        )
        ** 2
    ) / (
        (1 - 2 / ((1 + epsilon0) * r))
        * (
            1
            + (8 * a01) / ((1 + epsilon0) ** 3 * r**3)
            + (4 * (a00 - epsilon0 + (A**2 * (1 + epsilon0) ** 2) / 4.0))
            / ((1 + epsilon0) ** 2 * r**2)
            - (2 * epsilon0) / ((1 + epsilon0) * r)
        )
        + (
            (16 * a21) / ((1 + epsilon0) ** 4 * r**4)
            - (8 * a21) / ((1 + epsilon0) ** 3 * r**3)
        )
        * np.cos(theta) ** 2
    )
    g_thetatheta = r**2 + A**2 * np.cos(theta) ** 2
    g_phiphi = (
        r**2
        * (
            1
            + (
                A**2 / r**2
                + (8 * (-a20 - a21) * np.cos(theta) ** 2) / ((1 + epsilon0) ** 3 * r**3)
            )
            / (1 + (A**2 * np.cos(theta) ** 2) / r**2)
            + (
                A
                * (
                    (2 * A) / r**2
                    + (8 * w01) / ((1 + epsilon0) ** 3 * r**3)
                    + (8 * w21 * np.cos(theta) ** 2) / ((1 + epsilon0) ** 3 * r**3)
                )
            )
            / (r * (1 + (A**2 * np.cos(theta) ** 2) / r**2))
        )
        * np.sin(theta) ** 2
    )
    dt = fsolve(
        lambda dt: g_tt * dt**2
        + 2 * g_tphi * dt * dphi
        + g_rr * dr**2
        + g_thetatheta * dtheta**2
        + g_phiphi * dphi**2,
        1.0,
        xtol=1e-10,
    )
    return float(dt[0])
