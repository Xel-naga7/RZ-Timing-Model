import numpy as np
from tqdm import tqdm

from utils.params import Parameters
from models import sph_timing as st
from models import axis_timing as at
from analysis.sph_delta import Delta as sph_Delta
from analysis.axis_delta import Delta as axis_Delta


def differential_parameters(delta_value: float, p: Parameters, name: str) -> Parameters:
    """Return a new Parameters with one field shifted by delta_value."""
    p_new = p.copy()
    step = delta_value
    p_new.set_value(name, p_new.get_value(name) + step)
    return p_new


def PE_gradient(toa_list, p: Parameters, err, fit_names, return_gradient=False):
    """
    Compute parameter estimation uncertainties using Fisher matrix.

    Pre-computes T-TOA tables for all perturbed parameter sets to ensure
    consistent sampling and avoid numerical noise.
    """
    if p.Option.case in ("schw", "schw-lp", "sph_rz", "sph_rz-lp"):
        d = sph_Delta(p, fit_names)
        grad = []

        for name in fit_names:  # tqdm(fit_names,  desc="Computing gradients"):
            delta_value = getattr(d, name)
            # 4th order method - create perturbed parameter sets
            params_plus2 = differential_parameters(2 * delta_value, p, name)
            params_plus = differential_parameters(delta_value, p, name)
            params_minus = differential_parameters(-delta_value, p, name)
            params_minus2 = differential_parameters(-2 * delta_value, p, name)

            # # Pre-compute T-TOA tables for each perturbed parameter set (cover full TOA range)
            # table_plus2 = table_T_toa(params_plus2,  toa_max=toa_max)
            # table_plus = table_T_toa(params_plus, toa_max=toa_max)
            # table_minus = table_T_toa(params_minus,  toa_max=toa_max)
            # table_minus2 = table_T_toa(params_minus2,  toa_max=toa_max)

            # Compute N using pre-computed tables
            N_plus2 = st.get_N_from_toa(toa_list, params_plus2)
            N_plus = st.get_N_from_toa(toa_list, params_plus)
            N_minus = st.get_N_from_toa(toa_list, params_minus)
            N_minus2 = st.get_N_from_toa(toa_list, params_minus2)

            # derivative = (N_plus - N_minus) / (2 * scaled_delta)
            derivative = (
                (N_minus2 - 8 * N_minus + 8 * N_plus - N_plus2)
                / (12 * delta_value)
                / err
                / p.Timing.nu
            )
            grad.append(derivative)
        # here grad is a list of arrays, each array corresponds to the derivative w.r.t a parameter
    elif p.Option.case in ("kerr", "kerr-lp", "axis_rz", "axis_rz-lp"):
        d = axis_Delta(p, fit_names)
        grad = []

        for name in fit_names:  # tqdm(fit_names,  desc="Computing gradients"):
            delta_value = getattr(d, name)
            # 4th order method - create perturbed parameter sets
            params_plus2 = differential_parameters(2 * delta_value, p, name)
            params_plus = differential_parameters(delta_value, p, name)
            params_minus = differential_parameters(-delta_value, p, name)
            params_minus2 = differential_parameters(-2 * delta_value, p, name)

            # # Pre-compute T-TOA tables for each perturbed parameter set (cover full TOA range)
            # table_plus2 = table_T_toa(params_plus2,  toa_max=toa_max)
            # table_plus = table_T_toa(params_plus, toa_max=toa_max)
            # table_minus = table_T_toa(params_minus,  toa_max=toa_max)
            # table_minus2 = table_T_toa(params_minus2,  toa_max=toa_max)

            # Compute N using pre-computed tables
            N_plus2 = at.get_N_from_toa(toa_list, params_plus2)
            N_plus = at.get_N_from_toa(toa_list, params_plus)
            N_minus = at.get_N_from_toa(toa_list, params_minus)
            N_minus2 = at.get_N_from_toa(toa_list, params_minus2)

            # derivative = (N_plus - N_minus) / (2 * scaled_delta)
            derivative = (
                (N_minus2 - 8 * N_minus + 8 * N_plus - N_plus2)
                / (12 * delta_value)
                / err
                / p.Timing.nu
            )
            grad.append(derivative)
    else:
        raise ValueError(f"Unrecognized case: {p.Option.case}")
    # print("Debug: Gradient shapes:", np.array(grad).shape)
    # print("Debug: Sample gradient for all parameters, show first 5 toa gradient:", np.array(grad).T[:][0:5])
    # np.savetxt("gradient_debug_axis_AddConstrint_pb02.txt", np.array(grad).T, fmt="%.6e")

    # Invert the Jacobian directly: forming J.T @ J squares its condition number.
    jacobian = np.asarray(grad, dtype=float).T
    if not np.all(np.isfinite(jacobian)):
        raise ValueError("Parameter Jacobian contains non-finite values")

    column_scales = np.linalg.norm(jacobian, axis=0)
    if np.any(column_scales == 0):
        raise np.linalg.LinAlgError("A fitted parameter has a zero timing derivative")
    scaled_jacobian = jacobian / column_scales

    _, singular_values, right_vectors = np.linalg.svd(
        scaled_jacobian, full_matrices=False
    )
    tolerance = np.finfo(float).eps * max(scaled_jacobian.shape) * singular_values[0]
    rank = np.count_nonzero(singular_values > tolerance)
    if rank < len(fit_names):
        raise np.linalg.LinAlgError(
            f"Fisher matrix is numerically rank deficient ({rank}/{len(fit_names)}); "
            "the fitted parameter combination is not resolved by these TOAs"
        )

    covariance_scaled = (right_vectors.T / singular_values**2) @ right_vectors
    cov_matrix = covariance_scaled / np.outer(column_scales, column_scales)

    # get the standard deviation for each parameter
    std_devs = np.sqrt(np.diag(cov_matrix))
    # print("Parameter standard deviations of M:", std_devs[0]/parameters.M)
    if return_gradient:
        return std_devs, cov_matrix, fit_names, jacobian
    return std_devs, cov_matrix, fit_names


def get_q(p: Parameters):
    """Return the dimensionless quadrupole for the current parameter values."""
    A = p.BH.A
    a20 = p.axis_rz_metric.a20
    eps = p.axis_rz_metric.epsilon0
    return (-a20 * (2 / (1 + eps)) ** 3 - A**2) / 3


def get_sigma_q(p: Parameters, cov_matrix, fit_names):
    """
    Propagate the fitted-parameter covariance through q(A, a20, epsilon0).
    Parameters absent from fit_names are treated as fixed.
    """
    A = p.BH.A
    a20 = p.axis_rz_metric.a20
    eps = p.axis_rz_metric.epsilon0

    if p.Option.case in ("kerr", "kerr-lp"):
        derivatives = {"A": -2 * A}
    else:
        derivatives = {
            "A": -2 * A / 3,
            "a20": -((2 / (1 + eps)) ** 3) / 3,
            "epsilon0": 8 * a20 / (1 + eps) ** 4,
        }
    gradient = np.array([derivatives.get(name, 0.0) for name in fit_names])
    covariance = np.asarray(cov_matrix)
    if covariance.shape != (len(fit_names), len(fit_names)):
        raise ValueError("cov_matrix shape must match fit_names")

    sigma_q_squared = gradient @ covariance @ gradient
    return np.sqrt(max(sigma_q_squared, 0.0))


def get_sigma_q_over_abs_q(p: Parameters, cov_matrix, fit_names):
    """Return the positive fractional quadrupole uncertainty, sigma_q / |q|."""
    q = get_q(p)
    if q == 0:
        raise ValueError(
            "Fractional quadrupole uncertainty is undefined when q is zero"
        )
    return get_sigma_q(p, cov_matrix, fit_names) / abs(q)
