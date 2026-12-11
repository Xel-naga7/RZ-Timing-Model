"""
shooting.py: Implements the shooting method for solving initial value in light propagation
used in sph_light_jit_full_para.py and axis_light_jit_full_para.py.

basic idea:
1. use the orbit results(r, theta, phi) to generate the initial guess for the shooting method.
2. use the shooting method to solve the initial value for photon (r, theta, phi)

Note:
1. For sph case, it is more easy, but there is still a problem when use first order equation to integrate, one need to change the sign when the photon pass through the nearest point
For axis case, it is even more complicated, one even need to consider the photon's direction and the spin towards of central BH, there will be two traj, named as direct and retrograde,
But here we use 2nd order equation to integrate, so it will be more convenient
"""

from . import sph_light_jit_full_para_finite_observer as sph_light
from . import axis_light_jit_full_para as axis_light
from utils.constant import *
import numpy as np
from scipy.optimize import root

"""
orbital restults format:
trajectory = geo.get_trajectory((y0[0],T_list[-1]),t_eval=T_list)

sph case:
{
    't': sol.y[0],
    'r': sol.y[1],
    'phi': sol.y[2],
    'dt': get_dt_particle(self.params, sol.y[0], sol.y[1], sol.y[2], sol.y[3], sol.y[4]),
    'dr': sol.y[3],
    'dphi': sol.y[4],
    'tau': sol.t
}
axis case:
{
    "t": sol.y[0],
    "r": sol.y[1],
    "theta": sol.y[2],
    "phi": sol.y[3],
    "dt_dtau": sol.y[4],
    "dr_dtau": sol.y[5],
    "dtheta_dtau": sol.y[6],
    "dphi_dtau": sol.y[7],
    "tau": sol.t,
}
"""


def normalize_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def _spherical_basis(theta, phi):
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    sin_phi = np.sin(phi)
    cos_phi = np.cos(phi)

    e_r = np.array([sin_theta * cos_phi, sin_theta * sin_phi, cos_theta])
    e_theta = np.array([cos_theta * cos_phi, cos_theta * sin_phi, -sin_theta])
    e_phi = np.array([-sin_phi, cos_phi, 0.0])
    return e_r, e_theta, e_phi


def _unit(vec):
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


def _spherical_to_cartesian(r, theta, phi):
    return np.array(
        [
            r * np.sin(theta) * np.cos(phi),
            r * np.sin(theta) * np.sin(phi),
            r * np.cos(theta),
        ]
    )


def _line_of_sight_guess(theta0, phi0, observer_dir, distance=4e10):
    source_vec = np.array(
        [
            np.sin(theta0) * np.cos(phi0),
            np.sin(theta0) * np.sin(phi0),
            np.cos(theta0),
        ]
    )
    # 两个选择都可以
    line_of_sight = _unit(distance * observer_dir - source_vec)
    # line_of_sight = _unit(observer_dir) # directly use the observer direction as the line of sight

    e_r, e_theta, e_phi = _spherical_basis(theta0, phi0)
    u_r = np.dot(line_of_sight, e_r)
    u_theta = np.dot(line_of_sight, e_theta)
    u_phi = np.dot(line_of_sight, e_phi)
    alpha = np.arctan2(np.sqrt(u_theta**2 + u_phi**2), u_r)
    beta = np.arctan2(u_phi, u_theta)
    return alpha, beta


class Shooting_sph:
    def __init__(self, y0_guess, p):
        self.y0_guess = np.array(y0_guess, dtype=float)
        self.p = p
        self.params = {
            "epsilon": p.sph_rz_metric.epsilon,
            "a0": p.sph_rz_metric.a0,
            "b0": p.sph_rz_metric.b0,
            "a1": p.sph_rz_metric.a1,
            "b1": p.sph_rz_metric.b1,
            "a2": p.sph_rz_metric.a2,
            "b2": p.sph_rz_metric.b2,
        }
        self.target_x, self.target_y, self.target_z = self._get_target_position(p)
        self.D_nat = np.linalg.norm([self.target_x, self.target_y, self.target_z])

    def _get_target_position(self, p):
        """get target cartesian position in schw centered coordinate, i.e. rotated by omega, inc, Omega"""
        inc = p.Orbit.i
        omega = p.Orbit.omega
        Omega = p.Orbit.Omega
        R_omega = np.array(
            [
                [np.cos(omega), -np.sin(omega), 0],
                [np.sin(omega), np.cos(omega), 0],
                [0, 0, 1],
            ]
        )
        R_inc = np.array(
            [[1, 0, 0], [0, np.cos(inc), -np.sin(inc)], [0, np.sin(inc), np.cos(inc)]]
        )
        R_Omega = np.array(
            [
                [np.cos(Omega), -np.sin(Omega), 0],
                [np.sin(Omega), np.cos(Omega), 0],
                [0, 0, 1],
            ]
        )
        R = R_Omega @ R_inc @ R_omega
        D_phys_kpc = 8.0  # fixed physical distance
        D_phys_natural = D_phys_kpc * 1e6 * mpc / (G_NEWTON * p.BH.M / C_SPEED**2)
        D_IJK = np.array([0, 0, -D_phys_natural])

        D_sph = R.T @ D_IJK

        return D_sph[0], D_sph[1], D_sph[2]

    def get_residual(self, THETA):
        alpha, beta, Tau = THETA  # THETA = [alpha, beta, lam] 参数集合
        y0_copy = self.y0_guess.copy()
        t0, r0, theta0, phi0 = y0_copy[0], y0_copy[1], y0_copy[2], y0_copy[3]

        dr0 = np.cos(alpha)
        dtheta0 = np.sin(alpha) * np.cos(beta) / r0
        dphi0 = np.sin(alpha) * np.sin(beta) / (r0 * np.sin(theta0))

        y0 = np.array([t0, r0, theta0, phi0, dr0, dtheta0, dphi0])
        geo = sph_light.Geodesic(y0, self.params)
        trajectory = geo.get_trajectory((0.0, Tau))

        if trajectory is None:
            return [np.pi, np.pi, 1e10]

        final_r = trajectory["r"][-1]
        final_theta = trajectory["theta"][-1]
        final_phi = trajectory["phi"][-1]
        final_pos = _spherical_to_cartesian(final_r, final_theta, final_phi)
        dx = final_pos[0] - self.target_x
        dy = final_pos[1] - self.target_y
        dz = final_pos[2] - self.target_z
        return [dx, dy, dz]

    def find_initial_values(self):
        y0_copy = self.y0_guess.copy()
        t0, r0, theta0, phi0 = y0_copy[0], y0_copy[1], y0_copy[2], y0_copy[3]

        target = np.array([self.target_x, self.target_y, self.target_z])
        direction = _unit(target - _spherical_to_cartesian(r0, theta0, phi0))
        er, etheta, ephi = _spherical_basis(theta0, phi0)
        alpha_guess = np.arccos(np.clip(direction @ er, -1, 1))
        beta_guess = np.arctan2(direction @ ephi, direction @ etheta)

        def residual_scaled(values):
            alpha, beta, tau_scaled = values
            return (
                np.asarray(self.get_residual([alpha, beta, tau_scaled * self.D_nat]))
                / self.D_nat
            )

        res = root(residual_scaled, [alpha_guess, beta_guess, 1.0], tol=1e-12)
        miss = np.linalg.norm(residual_scaled(res.x))
        if not np.isfinite(miss) or miss > 1e-11 or res.x[2] <= 0:
            raise RuntimeError(
                f"Spherical shooting failed: {res.message}; relative miss={miss}"
            )
        return res.x * np.array([1.0, 1.0, self.D_nat])

    def find_IC(self):
        THETA = self.find_initial_values()
        alpha, beta, Tau = THETA
        y0_copy = self.y0_guess.copy()
        t0, r0, theta0, phi0 = y0_copy[0], y0_copy[1], y0_copy[2], y0_copy[3]

        dr0 = np.cos(alpha)
        dtheta0 = np.sin(alpha) * np.cos(beta) / r0
        dphi0 = np.sin(alpha) * np.sin(beta) / (r0 * np.sin(theta0))

        y0 = [t0, r0, theta0, phi0, dr0, dtheta0, dphi0]
        return y0, Tau


class Shooting_axis:
    def __init__(self, y0_guess, p):
        self.y0_guess = np.array(y0_guess, dtype=float)
        self.p = p
        self.params = {
            "epsilon0": p.axis_rz_metric.epsilon0,
            "A": p.BH.A,
            "a20": p.axis_rz_metric.a20,
            "a00": p.axis_rz_metric.a00,
            "b00": p.axis_rz_metric.b00,
            "a01": p.axis_rz_metric.a01,
            "a21": p.axis_rz_metric.a21,
            "w01": p.axis_rz_metric.w01,
            "w21": p.axis_rz_metric.w21,
            "b01": p.axis_rz_metric.b01,
            "b21": p.axis_rz_metric.b21,
        }
        self.target_x, self.target_y, self.target_z = self._get_target_position(p)
        self.D_nat = np.linalg.norm([self.target_x, self.target_y, self.target_z])

    def _get_target_position(self, p):
        eta = p.BH.eta
        lam = p.BH.lam
        Omega = p.Orbit.Omega
        R_lam = np.array(
            [[np.cos(lam), 0, np.sin(lam)], [0, 1, 0], [-np.sin(lam), 0, np.cos(lam)]]
        )
        R_eta = np.array(
            [
                [np.cos(eta + Omega), -np.sin(eta + Omega), 0],
                [np.sin(eta + Omega), np.cos(eta + Omega), 0],
                [0, 0, 1],
            ]
        )
        R = R_eta @ R_lam
        D_IJK = np.array([0, 0, -4e10])  # 4e10M ~ 8kpc
        D_sph = R.T @ D_IJK

        return D_sph[0], D_sph[1], D_sph[2]

    def get_residual(self, THETA):
        alpha, beta, Tau = THETA  # THETA = [alpha, beta, lam] 参数集合
        y0_copy = self.y0_guess.copy()
        t0, r0, theta0, phi0 = y0_copy[0], y0_copy[1], y0_copy[2], y0_copy[3]

        dr0 = np.cos(alpha)
        dtheta0 = np.sin(alpha) * np.cos(beta) / r0
        dphi0 = np.sin(alpha) * np.sin(beta) / (r0 * np.sin(theta0))

        dt0 = axis_light.get_dt_light(
            self.params, t0, r0, theta0, phi0, dr0, dtheta0, dphi0
        )
        y0 = np.array([t0, r0, theta0, phi0, dt0, dr0, dtheta0, dphi0])
        geo = axis_light.Geodesic(y0, self.params)
        trajectory = geo.get_trajectory((0.0, Tau))

        if trajectory is None:
            return [np.pi, np.pi, 1e10]

        final_r = trajectory["r"][-1]
        final_theta = trajectory["theta"][-1]
        final_phi = trajectory["phi"][-1]
        final_pos = _spherical_to_cartesian(final_r, final_theta, final_phi)
        dx = final_pos[0] - self.target_x
        dy = final_pos[1] - self.target_y
        dz = final_pos[2] - self.target_z
        return [dx, dy, dz]

    def find_initial_values(self):
        y0_copy = self.y0_guess.copy()
        t0, r0, theta0, phi0 = y0_copy[0], y0_copy[1], y0_copy[2], y0_copy[3]

        observer_dir = np.array([self.target_x, self.target_y, self.target_z])

        alpha_guess, beta_guess = _line_of_sight_guess(theta0, phi0, observer_dir)

        def scaled_residual(values):
            alpha, beta, tau_scaled = values
            residual = self.get_residual([alpha, beta, tau_scaled * self.D_nat])
            return np.asarray(residual) / self.D_nat

        result = root(scaled_residual, [alpha_guess, beta_guess, 1.0], tol=1e-12)
        relative_miss = np.linalg.norm(scaled_residual(result.x))
        if not np.isfinite(relative_miss) or relative_miss > 1e-11 or result.x[2] <= 0:
            raise RuntimeError(
                f"Axisymmetric shooting failed: {result.message}; "
                f"relative miss={relative_miss}"
            )
        return result.x * np.array([1.0, 1.0, self.D_nat])

    def find_IC(self):
        THETA = self.find_initial_values()
        alpha, beta, Tau = THETA
        y0_copy = self.y0_guess.copy()
        t0, r0, theta0, phi0 = y0_copy[0], y0_copy[1], y0_copy[2], y0_copy[3]

        dr0 = np.cos(alpha)
        dtheta0 = np.sin(alpha) * np.cos(beta) / r0
        dphi0 = np.sin(alpha) * np.sin(beta) / (r0 * np.sin(theta0))

        dt0 = axis_light.get_dt_light(
            self.params, t0, r0, theta0, phi0, dr0, dtheta0, dphi0
        )
        y0 = [t0, r0, theta0, phi0, dt0, dr0, dtheta0, dphi0]
        return y0, Tau
