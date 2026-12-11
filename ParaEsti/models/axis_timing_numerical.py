import numpy as np
from scipy.optimize import fsolve
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt

from numerics import trans_3d as tr
from numerics import axis_orbit_motion_jit_full_para as om
from numerics import axis_light_jit_full_para as lp
from numerics import shooting

from utils.params import Parameters
from utils.constant import *

from tqdm import tqdm

__all__ = [
    "get_delay",
    "sample_times_eccentric_anomaly",
    "table_T_toa",
    "get_N_from_toa",
]


def get_delay(T_list, p: Parameters):
    """
    Compute the total signal delay (Einstein + Romer + Shapiro) for each proper time in T_list.
    """
    y0, params = tr.get_y0_params_from_parameters(p)
    if len(y0) != 8:
        raise ValueError(
            "For axisymmetric spacetimes, y0 should have 8 components (t,r,theta,phi,dt,dr,dtheta,dphi)."
        )
    Pb = p.Orbit.Pb
    M = p.BH.M
    n = 2 * np.pi / Pb
    a_mpc = (G_NEWTON * M / n**2) ** (1 / 3)
    linear_correction = 1 - 3 * G_NEWTON * M / (C_SPEED * C_SPEED * 2 * a_mpc)

    T_list = np.atleast_1d(T_list)
    geo = om.Geodesic(y0, params)  # 注意这里已经限制初值为y0
    trajectory = geo.get_trajectory((y0[0], T_list[-1]), t_eval=T_list)
    # T_list 有序,  从y0[0]=t0开始积分很合理，这也是geodesic 类传入的初值，取t0=0也是一个自然的选择
    pos, vel, t, tau = tr.get_IJK_from_trajectory(trajectory, p)

    z = pos[2, :]  # z coordinate in IJK coord system in mpc
    x = pos[0, :]
    y = pos[1, :]
    r = np.linalg.norm(pos, axis=0)  # radial distance
    # v2 = np.sum(vel**2, axis=0)  # squared velocity

    # fig = plt.figure(figsize=(15,15))
    # ax = fig.add_subplot(111, projection='3d')
    # ax.scatter(pos[0,:], pos[1,:], pos[2,:], s=0.5, alpha=0.01)
    # plt.show()

    Einstein_delay = t - tau / linear_correction
    Romer_delay = z / C_SPEED

    tM = G_NEWTON * M / C_SPEED**3
    C = G_NEWTON * M / (C_SPEED**2 * r)
    skn = (
        np.sin(p.BH.lam) * np.sin(p.BH.eta) * x / r
        - np.sin(p.BH.lam) * np.cos(p.BH.eta) * y / r
    )
    b0 = p.axis_rz_metric.b00
    eps0 = p.axis_rz_metric.epsilon0
    if p.Option.case == "axis_rz-lp":
        FLAG = 1
    else:
        FLAG = 0
    Delta_S_N = (
        -(2 + FLAG * 2 * b0 / (1 + eps0)) * tM * np.log(r - z)
    )  # omit params['M']*z/r  (1 - z/r)
    Delta_S_DPN = -4.0 * tM * C / (1.0 - z / r)
    Delta_S_PPN = (
        C
        * tM
        * (-z / r / 4.0 + 15.0 / 4.0 * np.arccos(-z / r) / np.sqrt(1.0 - z / r * z / r))
    )
    Delta_FD = (
        -p.BH.A * 2.0 * tM * C / (1.0 - z / r) * skn
    )  # frame-dragging term, ~ 2PN, only appears in GR case(没有参数化的FD解析形式)
    Shapiro_delay = (
        Delta_S_N  # + Delta_S_DPN + Delta_S_PPN  # 目前只用1PN的Shapiro delay
    )
    # 2PN以及更高 的light延迟，原则上应该数值积分测地线得到full KRZ的结果，但是这个积分很费时（还没有实现），因此采用解析结果计算light delay；
    # 使用PN截断的解析结果在精度上是可以的，考虑到1ms的timing精度，至少2PN，即和Hu的code一致，但是2PN阶上的Shapiro delay 和FD delay不知道他们RZ参数化的形式，因此只有在GR case下才有完整的精度在1ms的timing model（无法估计RZ参数），估计RZ参数时只能用1PN的RZ参数Shapiro delay，其他的2PN以及更高阶的Shapiro delay和FD delay只能用GR的形式，这样在估计RZ参数时会有一些systematic bias，后续也许可以通过数值积分测地线得到full KRZ的结果来验证这个bias是否在可接受范围内。

    all_delay = Einstein_delay + Romer_delay + Shapiro_delay
    # all_delay = Romer_delay + Shapiro_delay

    if p.Option.case in ("kerr-lp", "axis_rz-lp"):
        t_arr = np.asarray(trajectory["t"])
        r_arr = np.asarray(trajectory["r"])
        theta_arr = np.asarray(trajectory["theta"])
        phi_arr = np.asarray(trajectory["phi"])

        all_delay_list = []
        for t0, r0, theta0, phi0 in tqdm(  # zip(t_arr, r_arr, theta_arr, phi_arr):
            zip(t_arr, r_arr, theta_arr, phi_arr),
            total=t_arr.size,
            desc="Computing light delays",
        ):
            psr_list = [t0, r0, theta0, phi0, 0.0, 0.0, 0.0]
            shooter = shooting.Shooting_axis(psr_list, p)
            y0_lp, tau = shooter.find_IC()
            delay = lp.Geodesic(y0=y0_lp, params=params).get_delay(t_span=(0, tau))
            all_delay_list.append(delay * tM)

        all_delay = np.asarray(all_delay_list)
        # print("Debug: shapiro delay =", np.asarray(all_delay_list)[0:10])  # Print first 10 Shapiro delay values for debugging
        # print("Debug: Romer delay =", Romer_delay[0:10])  # Print first 10 Romer delay values for debugging
    else:
        all_delay = Romer_delay + Shapiro_delay

    return all_delay, Einstein_delay, Romer_delay, Shapiro_delay, t, tau


def sample_times_eccentric_anomaly(p: Parameters, n_orbits: int, points_per_orbit: int):
    """
    Generate sample times based on uniform Eccentric Anomaly steps.
    This provides dense sampling near periastron where delay changes rapidly.
    Returns coordinate times which are used as proper time samples for the table.
    """
    Pb = p.Orbit.Pb
    e = p.Orbit.e
    # tp = p.Orbit.tp
    # sigma = -2 * np.pi * tp / Pb  # Mean anomaly at t=0
    sigma = p.Orbit.sigma
    n = 2 * np.pi / Pb

    # Solve for initial Eccentric Anomaly E0 at t=0 (M = sigma)
    # M = E - e*sin(E)
    # We want E such that E - e*sin(E) = sigma
    # Use sigma as initial guess
    E0 = fsolve(lambda E: E - e * np.sin(E) - sigma, sigma, xtol=1e-10)[0]

    # Generate E values covering n_orbits
    E_final = E0 + 2 * np.pi * n_orbits
    num_samples = int(n_orbits * points_per_orbit)

    E_values = np.linspace(E0, E_final, num_samples)

    # Convert to coordinate time t
    # M = E - e*sin(E)
    # t = (M - sigma) / n
    t_values = (E_values - e * np.sin(E_values) - sigma) / n
    t_values -= t_values[0]  # Align start time to 0
    return np.array(t_values)


# def sample_times_mean_anomaly(p: Parameters, n_orbits: int, points_per_orbit:int):
#     Pb = p.Orbit.Pb
#     # tp = p.Orbit.tp
#     # sigma = -2 * np.pi * tp / Pb  # Mean anomaly at t=0
#     sigma = p.Orbit.sigma
#     n = 2 * np.pi / Pb

#     M0 = sigma
#     M_final = M0 + 2 * np.pi * n_orbits
#     num_samples = int(n_orbits * points_per_orbit)

#     M_values = np.linspace(M0, M_final, num_samples)

#     # t = (M - sigma) / n
#     t_values = (M_values - sigma) / n
#     t_values -= t_values[0]  # Align start time to 0
#     return np.array(t_values)


def table_T_toa(p: Parameters, toa_max=None, ppo=10):
    """
    Build T-TOA spline table.

    Parameters:
        parameters: Parameters object
        num_points: number of points in table
        toa_max: optional maximum TOA to cover. If None, covers 10 periods.
    """
    # Unpack parameters
    Pb = p.Orbit.Pb

    n_orbits = 0
    # Determine how many periods to cover
    if toa_max is not None:
        # Cover at least toa_max + some margin (delays are typically < 1 period)
        n_orbits = max(10, int(np.ceil(toa_max / Pb)) + 2)
    else:
        n_orbits = 10

    # Use analytic sampling based on Eccentric Anomaly
    # This is faster (no integration) and smoother (analytic distribution) than adaptive_sampling
    T_list = sample_times_eccentric_anomaly(p, n_orbits=n_orbits, points_per_orbit=ppo)

    n = 2 * np.pi / Pb
    a_mpc = (G_NEWTON * p.BH.M / n**2) ** (1 / 3)
    linear_correction = 1 - 3 * G_NEWTON * p.BH.M / (C_SPEED * C_SPEED * 2 * a_mpc)
    # convert T_list(coordinate time, in yr) to proper time(in M)
    T_list = T_list * linear_correction
    coeff = G_NEWTON * p.BH.M / C_SPEED**3
    # print("T_list (in M):", T_list)
    delay_list, Einstein_delay, Romer_delay, Shapiro_delay, t, tau = get_delay(
        T_list / coeff, p
    )  # pass proper time in M to get_delay
    toa_prediction = t + delay_list  # tau + delay_list t + Romer_delay+ Shapiro_delay
    # print("toa_prediction:", toa_prediction)
    return CubicSpline(toa_prediction, tau)


def get_N_from_toa(toa_list, p: Parameters, table_T_toa_func=None):
    """
    Compute pulse number N for given TOA list.

    Parameters:
        toa_list: array of TOA values
        parameters: Parameters object
        table_T_toa_func: optional pre-computed T-TOA spline. If None, will be computed.
    """
    toa_list = np.array(toa_list)

    # Unpack parameters
    Pb = p.Orbit.Pb
    N0 = p.Timing.N0
    nu = p.Timing.nu
    dnu = p.Timing.dnu

    # 2. prepare T-TOA table (use cached one if provided)
    if table_T_toa_func is None:
        table_T_toa_func = table_T_toa(p, toa_max=toa_list[-1])
    T_inverse_list = table_T_toa_func(toa_list)
    # print("T_inverse_list:", T_inverse_list)
    # 3. compute N from T_inverse_list
    N = (
        N0 + nu * T_inverse_list + 0.5 * dnu * T_inverse_list**2
    )  # + (1/6)*ddnu*T_inverse_list**3
    return N
