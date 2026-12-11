import numpy as np
from scipy.optimize import fsolve

from utils.constant import G_NEWTON, C_SPEED
from utils.unitsTrans import *
from utils.params import Parameters
from numerics import sph_orbit_motion_3d_jit_full_para as som
from numerics import axis_orbit_motion_jit_full_para as aom

# Parameters -> rv0 -> y0_for_sph(t0,r0,phi0,dr0,dphi0) / y0_for_axis(t0,r0,theta0,phi0,dr0,dtheta0,dphi0)


def get_rv0_from_parameters(p: Parameters) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Convert parameters(harmonic gauge, mpc/yr) to cartesian coords and velocities(harmonic gauge, mpc/yr), i.e. Parameters -> r_cart, v_cart

    Parameters
    ----------
    p: Parameters
        input all parameters

    Returns
    -------
    cartesian_coords, cartesian_velocities: np.ndarray (x, y, z)_harmonic_mpc , (dx/dt, dy/dt, dz/dt)_harmonic_mpc/yr
        cartesian position(mpc) and velocities(mpc/yr)
    f: float
        initial true anomaly

    """
    # unpacking
    mu = p.BH.M * G_NEWTON  # gravitational parameter

    Pb = p.Orbit.Pb
    sigma = p.Orbit.sigma
    e = p.Orbit.e
    i = p.Orbit.i
    omega = p.Orbit.omega
    Omega = p.Orbit.Omega

    # Deduced elements
    n = 2 * np.pi / Pb  # mean motion (sqrt(mu / a^3))
    a = (mu / n**2) ** (1 / 3)
    semi_latus = a * (1 - e**2)  # semi-latus rectum

    # Solve Kepler's equation
    u = fsolve(lambda u: u - e * np.sin(u) - sigma, sigma, xtol=1e-10)[0]

    # True anomaly
    f = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(u / 2), np.sqrt(1 - e) * np.cos(u / 2))

    # Radius
    r = a * (1 - e * np.cos(u))  # same as p / (1 + e * np.cos(f))

    # Position and velocity in the orbital (perifocal) frame
    x_orb = r * np.cos(f)
    y_orb = r * np.sin(f)
    z_orb = 0.0

    # Standard two-body velocity in perifocal frame
    vx_orb = -np.sqrt(mu / semi_latus) * np.sin(f)
    vy_orb = np.sqrt(mu / semi_latus) * (e + np.cos(f))
    vz_orb = 0.0

    # Rotation matrices
    R_omega = np.array(
        [
            [np.cos(omega), -np.sin(omega), 0],
            [np.sin(omega), np.cos(omega), 0],
            [0, 0, 1],
        ]
    )

    R_i = np.array([[1, 0, 0], [0, np.cos(i), -np.sin(i)], [0, np.sin(i), np.cos(i)]])

    R_Omega = np.array(
        [
            [np.cos(Omega), -np.sin(Omega), 0],
            [np.sin(Omega), np.cos(Omega), 0],
            [0, 0, 1],
        ]
    )

    # Full rotation, here rotate from orbital plane frame to inertial frame
    R = R_Omega @ R_i @ R_omega

    # Transform to inertial frame
    r_cart = R @ np.array([x_orb, y_orb, z_orb])
    v_cart = R @ np.array([vx_orb, vy_orb, vz_orb])

    return r_cart, v_cart, f


def trans_rv0_to_natural(
    r: np.ndarray, v: np.ndarray, p: Parameters
) -> tuple[np.ndarray, np.ndarray]:
    """
    Trans rv0 from mpc-yr-solarMass to natural units

    Parameters
    -----------
    r , v : np.ndarray (x, y, z)_harmonic_mpc , (dx/dt, dy/dt, dz/dt)_harmonic_mpc/yr
        initial position and velocities,  in unit of mpc & mpc/yr
    p : Parameters
        parameters

    Returns
    -------
    r_natural, v_natural : np.ndarray (x, y, z)_harmonic_natural , (dx/dt, dy/dt, dz/dt)_harmonic_natural
        initial position and velocities in natural units

    """
    r = np.array(r)
    v = np.array(v)
    m_bh = p.BH.M
    coeff = mpc_to_natural(1, m_bh)
    r_natural = r * coeff
    v_natural = v / C_SPEED
    return r_natural, v_natural


def get_dtdtau0(y0: np.ndarray, p: Parameters) -> float:
    """
    get dt/dtau0 at initial point, for generating initial 4-velocity

    Parameters
    ----------
    y0 : np.ndarray
        initial condition [t0, r0, phi0, dr_dt0, dphi_dt0] or [t0, r0, theta0, phi0, dr_dt0, dtheta_dt0, dphi_dt0]
    p : Parameters
        parameters

    Returns
    -------
    dt_dtau0 : float
        initial dt/dtau value

    """
    if p.Option.case in ("schw-lp", "sph_rz-lp"):
        if len(y0) != 7:
            raise ValueError("y0 length mismatch for sph-lp cases in get_dtdtau0")
        # print("Debug: passed y0 =", y0)
        t0 = y0[0]
        r0 = y0[1]
        theta0 = y0[2]
        phi0 = y0[3]
        dr_dt = y0[4]
        dtheta_dt = y0[5]
        dphi_dt = y0[6]
        params = {
            "epsilon": p.sph_rz_metric.epsilon,
            "a0": p.sph_rz_metric.a0,
            "b0": p.sph_rz_metric.b0,
            "a1": p.sph_rz_metric.a1,
            "b1": p.sph_rz_metric.b1,
            "a2": p.sph_rz_metric.a2,
            "b2": p.sph_rz_metric.b2,
        }

        def func_dt(dt_dtau, dr_dt, dtheta_dt, dphi_dt, t0, r0, theta0, phi0, params):
            dr_dtau = dr_dt * dt_dtau
            dtheta_dtau = dtheta_dt * dt_dtau
            dphi_dtau = dphi_dt * dt_dtau
            # TODO: modify the func name, here is dt for particle
            dt_new = som.get_dt_light(
                params, t0, r0, theta0, phi0, dr_dtau, dtheta_dtau, dphi_dtau
            )
            return dt_new - dt_dtau

        dt_dtau = fsolve(
            func_dt,
            1.0,
            args=(dr_dt, dtheta_dt, dphi_dt, t0, r0, theta0, phi0, params),
            xtol=1e-10,
        )[0]
    elif p.Option.case in ("kerr-lp", "axis_rz-lp"):
        if len(y0) != 7:
            raise ValueError("y0 length mismatch for axisymmetric cases in get_dtdtau0")
        t0 = y0[0]
        r0 = y0[1]
        theta0 = y0[2]
        phi0 = y0[3]
        dr_dt = y0[4]
        dtheta_dt = y0[5]
        dphi_dt = y0[6]
        params = {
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

        def func_dt(dt_dtau, dr_dt, dtheta_dt, dphi_dt, t0, r0, theta0, phi0, params):
            dr_dtau = dr_dt * dt_dtau
            dtheta_dtau = dtheta_dt * dt_dtau
            dphi_dtau = dphi_dt * dt_dtau
            dt_new = aom.get_dt_particle(
                params, t0, r0, theta0, phi0, dr_dtau, dtheta_dtau, dphi_dtau
            )
            return dt_new - dt_dtau

        dt_dtau = fsolve(
            func_dt,
            1.0,
            args=(dr_dt, dtheta_dt, dphi_dt, t0, r0, theta0, phi0, params),
            xtol=1e-10,
        )[0]
    else:
        raise ValueError(f"{p.Option.case} is not a valid case in get_dtdtau0")
    # print("Debug: initial dt/dtau0 =", dt_dtau)
    return dt_dtau


def get_y0_dt_from_parameters(p: Parameters, t0: float = 0) -> tuple[np.ndarray, dict]:
    """
    get initial condition(velocity in dx/dt not dx/dtau) for orbit integration from parameters

    Parameters
    ----------
    p : Parameters
        parameters
    t0 : float
        initial time, default 0, optional

    Returns
    -------
    y0_dt : np.ndarray
        initial condition, velocity in dx/dt not dx/dtau
    params : dict
        metric parameters, epsilon, a0, b0

    """
    if p.Option.case in ("schw-lp", "sph_rz-lp"):  # sph case, only 5-dim y0
        r, v, f0 = get_rv0_from_parameters(p)
        r_natural, v_natural = trans_rv0_to_natural(r, v, p)
        # r_schw, v_schw = trans_harm_to_schw(r_natural, v_natural)
        inc = p.Orbit.i
        omega = p.Orbit.omega
        Omega = p.Orbit.Omega  # acending node
        # use eta and lam to ensure spin align with z axis
        K_vec = np.array([0, 0, 1])  # the direction of the line of sight

        # rotating matrix
        # R = np.array([
        #     [np.cos(Omega), -np.sin(Omega), 0],
        #     [np.sin(Omega), np.cos(Omega), 0],
        #     [0, 0, 1]
        # ])# rotate around z axis by Omega
        ######################################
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
        ######################################
        # here rotate from IJK inertial frame to spin-aligned frame, so use transpose
        # Transform to spin-aligned frame
        r_spin = R.T @ r_natural
        v_spin = R.T @ v_natural
        """ IJK坐标系先绕z轴逆时针转Omega, 这里code是从spin case 复制过来的, 不用在意这里的spin标记"""
        r0 = np.linalg.norm(r_spin)
        theta0 = np.arccos(r_spin[2] / r0)
        phi0 = np.arctan2(r_spin[1], r_spin[0])
        dr_dt0 = np.dot(r_spin, v_spin) / r0  # radial velocity
        dtheta_dt0 = (r_spin[2] * np.dot(r_spin, v_spin) - v_spin[2] * r0**2) / (
            r0**2 * np.sqrt(r0**2 - r_spin[2] ** 2)
        )
        dphi_dt0 = (r_spin[0] * v_spin[1] - r_spin[1] * v_spin[0]) / (
            r_spin[0] ** 2 + r_spin[1] ** 2
        )
        y0_dt = np.array(
            [t0, r0 + 1, theta0, phi0, dr_dt0, dtheta_dt0, dphi_dt0]
        )  # convert r from harm to schw gauge

        params = {
            "epsilon": p.sph_rz_metric.epsilon,
            "a0": p.sph_rz_metric.a0,
            "b0": p.sph_rz_metric.b0,
            "a1": p.sph_rz_metric.a1,
            "b1": p.sph_rz_metric.b1,
            "a2": p.sph_rz_metric.a2,
            "b2": p.sph_rz_metric.b2,
        }
    elif p.Option.case in ("kerr-lp", "axis_rz-lp"):
        r, v, f0 = get_rv0_from_parameters(p)
        r_natural, v_natural = trans_rv0_to_natural(r, v, p)
        # r_schw, v_schw = trans_harm_to_schw(r_natural, v_natural)
        eta = p.BH.eta
        lam = p.BH.lam
        Omega = p.Orbit.Omega
        # use eta and lam to ensure spin align with z axis
        K_vec = np.array([0, 0, 1])  # the direction of the line of sight
        spin_vec = np.array(
            [
                np.sin(lam) * np.cos(eta + Omega),
                np.sin(lam) * np.sin(eta + Omega),
                np.cos(lam),
            ]
        )  # spin vector
        # rotating matrix
        R_lam = np.array(
            [[np.cos(lam), 0, np.sin(lam)], [0, 1, 0], [-np.sin(lam), 0, np.cos(lam)]]
        )  # rotate around y axis by lam
        R_eta = np.array(
            [
                [np.cos(eta + Omega), -np.sin(eta + Omega), 0],
                [np.sin(eta + Omega), np.cos(eta + Omega), 0],
                [0, 0, 1],
            ]
        )  # rotate around z axis by eta+Omega
        # here rotate from IJK inertial frame to spin-aligned frame, so use transpose
        R = R_eta @ R_lam
        # Transform to spin-aligned frame
        r_spin = R.T @ r_natural
        v_spin = R.T @ v_natural
        """ IJK坐标系先绕z轴逆时针转eta+Omega, 再绕y轴逆时针转lam, 得到与黑洞自旋对齐的坐标系, 注意这里有转置因此先绕z轴转动"""
        r0 = np.linalg.norm(r_spin)
        theta0 = np.arccos(r_spin[2] / r0)
        phi0 = np.arctan2(r_spin[1], r_spin[0])
        dr_dt0 = np.dot(r_spin, v_spin) / r0  # radial velocity
        dtheta_dt0 = (r_spin[2] * np.dot(r_spin, v_spin) - v_spin[2] * r0**2) / (
            r0**2 * np.sqrt(r0**2 - r_spin[2] ** 2)
        )
        dphi_dt0 = (r_spin[0] * v_spin[1] - r_spin[1] * v_spin[0]) / (
            r_spin[0] ** 2 + r_spin[1] ** 2
        )
        y0_dt = np.array(
            [t0, r0 + 1, theta0, phi0, dr_dt0, dtheta_dt0, dphi_dt0]
        )  # convert r from harm to schw gauge
        params = {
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
    else:
        raise ValueError(
            f"{p.Option.case} is not a valid case in get_y0_dt_from_parameters"
        )

    return y0_dt, params


# 结合以上函数，从parameters得到初始条件
def get_y0_params_from_parameters(
    p: Parameters, t0: float = 0
) -> tuple[np.ndarray, dict]:
    """
    get initial condition for orbit integration from parameters

    Parameters
    ----------
    p : Parameters
        parameters
    t0 : float
        initial time, default 0, optional

    Returns
    -------
    y0 : np.ndarray
        initial condition in plane in Schw gauge for integration
    params : dict
        metric parameters, epsilon, a0, b0

    """
    y0_dt, params = get_y0_dt_from_parameters(p, t0=0)
    if p.Option.case in ("schw-lp", "sph_rz-lp"):
        if len(y0_dt) != 7:
            raise ValueError(
                "y0_dt length mismatch for sph cases in get_y0_params_from_parameters"
            )
        dt_dtau0 = get_dtdtau0(y0_dt, p)
        y0 = y0_dt.copy()
        y0[4] *= dt_dtau0
        y0[5] *= dt_dtau0
        y0[6] *= dt_dtau0
        # sph不需要演化dt，因此不需要在y0中插入dt/dtau0
    elif p.Option.case in ("kerr-lp", "axis_rz-lp"):
        if len(y0_dt) != 7:
            raise ValueError(
                "y0_dt length mismatch for axisymmetric cases in get_y0_params_from_parameters"
            )
        dt_dtau0 = get_dtdtau0(y0_dt, p)
        y0 = y0_dt.copy()
        y0[4] *= dt_dtau0
        y0[5] *= dt_dtau0
        y0[6] *= dt_dtau0
        y0 = np.insert(y0, 4, dt_dtau0)  # insert dt/dtau0 at index 4
    else:
        raise ValueError(
            f"{p.Option.case} is not a valid case in get_y0_params_from_parameters"
        )
    return y0, params


def get_IJK_from_trajectory(trajectory: dict, p: Parameters):
    """
    Convert trajectory in spherical coords to IJK cartesian coords

    Parameters
    ----------
    trajectory : dict
        trajectory output from Geodesic.get_trajectory(), on plane, schw gauge, natural units
    p : Parameters
        parameters

    Returns
    -------
    (X,Y,Z) : np.ndarray
    (VX,VY,VZ) : np.ndarray
        position and velocities in IJK cartesian coords in mpc & mpc/yr
    t_yr : np.ndarray
        coordinate time in yr
    tau_yr : np.ndarray
        proper time in yr

    """
    if p.Option.case in ("schw", "schw-lp", "sph_rz", "sph_rz-lp"):
        # trajectory in BH spin-aligned frame (BL coordinates)
        r = trajectory["r"]
        theta = trajectory["theta"]
        phi = trajectory["phi"]
        t = trajectory["t"]
        tau = trajectory["tau"]
        dt = trajectory["dt"]
        dr = trajectory["dr"]
        dtheta = trajectory["dtheta"]
        dphi = trajectory["dphi"]

        dr_dt = dr / dt  # 这里注意可能需要metric来转换
        dtheta_dt = dtheta / dt
        dphi_dt = dphi / dt

        # print("Debug: kerr case, r0 =", r[0])
        # print("Debug: kerr case, theta0 =", theta[0])
        # print("Debug: kerr case, phi0 =", phi[0])
        # print("Debug: kerr case, r= ", r)

        r = r - 1  # Preserve the areal radius in the input trajectory.
        # print("Debug: kerr case, r0 after convert to harmonic =", r[0])
        # print("Debug: kerr case, r =", r)

        # convert to IJK cartesian
        r_vec = np.array(
            [
                r * np.sin(theta) * np.cos(phi),
                r * np.sin(theta) * np.sin(phi),
                r * np.cos(theta),
            ]
        )
        v = np.array([dr_dt, dtheta_dt, dphi_dt])
        v_vec = np.array(
            [
                v[0] * np.sin(theta) * np.cos(phi)
                + r * np.cos(theta) * np.cos(phi) * v[1]
                - r * np.sin(theta) * np.sin(phi) * v[2],
                v[0] * np.sin(theta) * np.sin(phi)
                + r * np.cos(theta) * np.sin(phi) * v[1]
                + r * np.sin(theta) * np.cos(phi) * v[2],
                v[0] * np.cos(theta) - r * np.sin(theta) * v[1],
            ]
        )
        # rotate back to IJK coordinate
        # eta = 0
        # lam = 0
        # Omega = p.Orbit.Omega
        # # rotating matrix
        # R_lam = np.array([
        #     [np.cos(lam), 0, np.sin(lam)],
        #     [0, 1, 0],
        #     [-np.sin(lam), 0, np.cos(lam)]
        # ])# rotate around y axis by lam
        # R_eta = np.array([
        #     [np.cos(eta+Omega), -np.sin(eta+Omega), 0],
        #     [np.sin(eta+Omega), np.cos(eta+Omega), 0],
        #     [0, 0, 1]
        # ])# rotate around z axis by eta+Omega
        # # here rotate from BL to IJK inertial frame

        ######################################
        Omega = p.Orbit.Omega  # acending node
        inc = p.Orbit.i
        omega = p.Orbit.omega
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
        ######################################

        # R = R_eta @ R_lam
        r_cart = R @ r_vec
        v_cart = R @ v_vec
        """ spin-aligned坐标系先绕y轴顺时针转lam, 再绕z轴顺时针转eta+Omega, 得到IJK坐标系"""

        r_coeff = natural_to_mpc(1, p.BH.M)
        t_coeff = natural_to_yr(1, p.BH.M)
        r_cart_mpc = r_cart * r_coeff
        # print("Debug: kerr case, after convert to IJK, R0_mpc =", np.linalg.norm(r_cart_mpc[:,0]))
        v_cart_mpc_yr = v_cart * C_SPEED
        t_yr = t * t_coeff
        tau_yr = tau * t_coeff
    elif p.Option.case in ("kerr", "kerr-lp", "axis_rz", "axis_rz-lp"):
        if "theta" not in trajectory:
            raise ValueError(
                "trajectory missing theta for axisymmetric cases in get_IJK_from_trajectory, check Option.case"
            )
        # trajectory in BH spin-aligned frame (BL coordinates)
        r = trajectory["r"]
        theta = trajectory["theta"]
        phi = trajectory["phi"]
        t = trajectory["t"]
        tau = trajectory["tau"]
        dt = trajectory["dt_dtau"]
        dr = trajectory["dr_dtau"]
        dtheta = trajectory["dtheta_dtau"]
        dphi = trajectory["dphi_dtau"]

        dr_dt = dr / dt  # 这里注意可能需要metric来转换
        dtheta_dt = dtheta / dt
        dphi_dt = dphi / dt

        # print("Debug: kerr case, r0 =", r[0])
        # print("Debug: kerr case, theta0 =", theta[0])
        # print("Debug: kerr case, phi0 =", phi[0])
        # print("Debug: kerr case, r= ", r)

        r = r - 1  # Preserve the areal radius in the input trajectory.
        # print("Debug: kerr case, r0 after convert to harmonic =", r[0])
        # print("Debug: kerr case, r =", r)

        # convert to IJK cartesian
        r_vec = np.array(
            [
                r * np.sin(theta) * np.cos(phi),
                r * np.sin(theta) * np.sin(phi),
                r * np.cos(theta),
            ]
        )
        v = np.array([dr_dt, dtheta_dt, dphi_dt])
        v_vec = np.array(
            [
                v[0] * np.sin(theta) * np.cos(phi)
                + r * np.cos(theta) * np.cos(phi) * v[1]
                - r * np.sin(theta) * np.sin(phi) * v[2],
                v[0] * np.sin(theta) * np.sin(phi)
                + r * np.cos(theta) * np.sin(phi) * v[1]
                + r * np.sin(theta) * np.cos(phi) * v[2],
                v[0] * np.cos(theta) - r * np.sin(theta) * v[1],
            ]
        )
        # rotate back to IJK coordinate
        eta = p.BH.eta
        lam = p.BH.lam
        Omega = p.Orbit.Omega
        # rotating matrix
        R_lam = np.array(
            [[np.cos(lam), 0, np.sin(lam)], [0, 1, 0], [-np.sin(lam), 0, np.cos(lam)]]
        )  # rotate around y axis by lam
        R_eta = np.array(
            [
                [np.cos(eta + Omega), -np.sin(eta + Omega), 0],
                [np.sin(eta + Omega), np.cos(eta + Omega), 0],
                [0, 0, 1],
            ]
        )  # rotate around z axis by eta+Omega
        # here rotate from BL to IJK inertial frame
        R = R_eta @ R_lam
        r_cart = R @ r_vec
        v_cart = R @ v_vec
        """ spin-aligned坐标系先绕y轴顺时针转lam, 再绕z轴顺时针转eta+Omega, 得到IJK坐标系"""

        r_coeff = natural_to_mpc(1, p.BH.M)
        t_coeff = natural_to_yr(1, p.BH.M)
        r_cart_mpc = r_cart * r_coeff
        # print("Debug: kerr case, after convert to IJK, R0_mpc =", np.linalg.norm(r_cart_mpc[:,0]))
        v_cart_mpc_yr = v_cart * C_SPEED
        t_yr = t * t_coeff
        tau_yr = tau * t_coeff
    else:
        raise ValueError(
            f"{p.Option.case} is not a valid case in get_IJK_from_trajectory"
        )

    return r_cart_mpc, v_cart_mpc_yr, t_yr, tau_yr
