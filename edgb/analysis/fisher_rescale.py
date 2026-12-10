import numpy as np
from tqdm import tqdm

from utils.params import Parameters
from models import sph_timing as st
from models import axis_timing as at
from analysis.sph_delta import Delta as sph_Delta
from analysis.axis_delta import Delta as axis_Delta


def get_rescale_factors(p: Parameters, fit_names: list[str]) -> dict:
    """
    Get rescaling factors for each parameter based on their characteristic scale.
    This helps with numerical stability when parameters have very different magnitudes.

    Parameters
    ----------
    p : Parameters
        The parameter object
    fit_names : list[str]
        Names of parameters to fit

    Returns
    -------
    dict
        Dictionary mapping parameter names to their rescaling factors
    """
    rescale_factors = {}
    for name in fit_names:
        value = p.get_value(name)
        # Use absolute value to avoid division by zero or sign issues
        if abs(value) > 1e-15:
            rescale_factors[name] = abs(value)
        else:
            # For small parameters, use a characteristic scale
            rescale_factors[name] = 1.0
    return rescale_factors


def differential_parameters(delta_value: float, p: Parameters, name: str) -> Parameters:
    """Return a new Parameters with one field shifted by delta_value."""
    p_new = p.copy()
    step = delta_value
    p_new.set_value(name, p_new.get_value(name) + step)
    return p_new


def PE_gradient_rescaled(toa_list, p: Parameters, err, fit_names):
    """
    Compute parameter estimation uncertainties using Fisher matrix with rescaled parameters.

    This function:
    1. Rescales parameters by their characteristic scales
    2. Computes gradients with respect to rescaled parameters
    3. Builds the Fisher matrix in rescaled space
    4. Inverts it to get the covariance matrix in rescaled space
    5. Un-rescales the covariance matrix back to physical units

    Parameters
    ----------
    toa_list : array_like
        List of TOA (Time of Arrival) values
    p : Parameters
        Parameter object containing all physical parameters
    err : float
        Measurement error/noise level
    fit_names : list[str]
        Names of parameters to fit

    Returns
    -------
    tuple
        (std_devs, cov_matrix, fit_names, rescale_factors)
        - std_devs: Standard deviations of each parameter (physical units)
        - cov_matrix: Covariance matrix in physical units
        - fit_names: Names of fitted parameters
        - rescale_factors: Dictionary of rescaling factors used
    """

    # Get rescaling factors for each parameter
    rescale_factors = get_rescale_factors(p, fit_names)

    if p.Option.case in ("schw", "schw-lp", "sph_rz", "sph_rz-lp"):
        d = sph_Delta(p, fit_names)
        grad = []

        for name in fit_names:
            delta_value = getattr(d, name)
            # 4th order method - create perturbed parameter sets
            params_plus2 = differential_parameters(2 * delta_value, p, name)
            params_plus = differential_parameters(delta_value, p, name)
            params_minus = differential_parameters(-delta_value, p, name)
            params_minus2 = differential_parameters(-2 * delta_value, p, name)

            # Compute N using pre-computed tables
            N_plus2 = st.get_N_from_toa(toa_list, params_plus2)
            N_plus = st.get_N_from_toa(toa_list, params_plus)
            N_minus = st.get_N_from_toa(toa_list, params_minus)
            N_minus2 = st.get_N_from_toa(toa_list, params_minus2)

            # 4th-order finite difference derivative w.r.t. physical parameter
            derivative = (
                (N_minus2 - 8 * N_minus + 8 * N_plus - N_plus2)
                / (12 * delta_value)
                / err
                / p.Timing.nu
            )

            # Rescale: dN/d(theta_rescaled) = dN/d(theta) * d(theta)/d(theta_rescaled)
            # where theta_rescaled = theta / theta_0, so dtheta = d(theta_rescaled) * theta_0
            # Therefore: dN/d(theta_rescaled) = dN/d(theta) * theta_0
            derivative_rescaled = derivative * rescale_factors[name]
            grad.append(derivative_rescaled)

    elif p.Option.case in ("kerr", "kerr-lp", "axis_rz", "axis_rz-lp"):
        d = axis_Delta(p, fit_names)
        grad = []

        for name in fit_names:
            delta_value = getattr(d, name)
            # 4th order method - create perturbed parameter sets
            params_plus2 = differential_parameters(2 * delta_value, p, name)
            params_plus = differential_parameters(delta_value, p, name)
            params_minus = differential_parameters(-delta_value, p, name)
            params_minus2 = differential_parameters(-2 * delta_value, p, name)

            # Compute N using pre-computed tables
            N_plus2 = at.get_N_from_toa(toa_list, params_plus2)
            N_plus = at.get_N_from_toa(toa_list, params_plus)
            N_minus = at.get_N_from_toa(toa_list, params_minus)
            N_minus2 = at.get_N_from_toa(toa_list, params_minus2)

            # 4th-order finite difference derivative w.r.t. physical parameter
            derivative = (
                (N_minus2 - 8 * N_minus + 8 * N_plus - N_plus2)
                / (12 * delta_value)
                / err
                / p.Timing.nu
            )

            # Rescale gradient
            derivative_rescaled = derivative * rescale_factors[name]
            grad.append(derivative_rescaled)
    else:
        raise ValueError(f"Unrecognized case: {p.Option.case}")

    # Build Fisher matrix in rescaled parameter space
    fisher_matrix_rescaled = np.zeros((len(fit_names), len(fit_names)))
    for i in range(len(fit_names)):
        for j in range(len(fit_names)):
            fisher_matrix_rescaled[i, j] = np.sum(grad[i] * grad[j])

    # Enforce symmetry to reduce numerical noise
    fisher_matrix_rescaled = 0.5 * (fisher_matrix_rescaled + fisher_matrix_rescaled.T)

    # Invert Fisher matrix using Cholesky decomposition (for positive definite matrices)
    # This is more numerically stable than direct inversion
    L = np.linalg.cholesky(fisher_matrix_rescaled)
    n = fisher_matrix_rescaled.shape[0]
    I = np.eye(n)
    Y = np.linalg.solve(L, I)
    cov_matrix_rescaled = np.linalg.solve(L.T, Y)

    # Un-rescale the covariance matrix back to physical units
    # If C_rescaled is the covariance in rescaled space, then:
    # C_physical[i,j] = C_rescaled[i,j] * rescale_factors[i] * rescale_factors[j]
    scaling_matrix = np.diag([rescale_factors[name] for name in fit_names])
    cov_matrix = scaling_matrix @ cov_matrix_rescaled @ scaling_matrix

    # Get standard deviations in physical units
    std_devs = np.sqrt(np.diag(cov_matrix))

    return std_devs, cov_matrix, fit_names, rescale_factors


def get_sigma_q(p: Parameters, cov_matrix, fit_names):
    """
    Compute sigma_q from the full covariance matrix using error propagation:
        q = (-a20 * (2/(1+eps))^3 - A^2) / 3
        sigma_q^2 = J @ C_sub @ J^T
    where J = [dq/dA, dq/da20, dq/deps0] and C_sub is the covariance subblock.
    """
    A = p.BH.A
    a20 = p.axis_rz_metric.a20
    eps = p.axis_rz_metric.epsilon0

    # Jacobian dq/d(A, a20, epsilon0)
    dq_dA = -2 * A / 3
    dq_da20 = -8 / (3 * (1 + eps) ** 3)
    dq_deps = 8 * a20 / ((1 + eps) ** 4)

    q_params = ["A", "a20", "epsilon0"]
    indices = []
    for qp in q_params:
        if qp not in fit_names:
            raise ValueError(f"'{qp}' must be in fit_names to compute sigma_q")
        indices.append(fit_names.index(qp))

    # Extract the relevant covariance subblock
    idx = np.array(indices)
    C_sub = cov_matrix[np.ix_(idx, idx)]
    J = np.array([dq_dA, dq_da20, dq_deps])

    sigma_q_squared = J @ C_sub @ J
    return np.sqrt(max(sigma_q_squared, 0.0))
