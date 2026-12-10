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


def PE_gradient(toa_list, p: Parameters, err, fit_names):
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

    # get the fisher information matrix
    fisher_matrix = np.zeros((len(fit_names), len(fit_names)))
    for i in range(len(fit_names)):
        for j in range(len(fit_names)):
            fisher_matrix[i, j] = np.sum(grad[i] * grad[j])
    # enforce symmetry to reduce numerical noise
    fisher_matrix = 0.5 * (fisher_matrix + fisher_matrix.T)
    # get the covariance matrix

    # Cholesky decomposition
    L = np.linalg.cholesky(fisher_matrix)

    # Solve L Y = I
    n = fisher_matrix.shape[0]
    I = np.eye(n)
    Y = np.linalg.solve(L, I)

    # Solve L^T Cov = Y
    cov_matrix = np.linalg.solve(L.T, Y)

    # cov_matrix = np.linalg.cholesky(fisher_matrix) # for positive definite
    # try:
    #     cov_matrix = np.linalg.cholesky(fisher_matrix) # for positive definite
    # except np.linalg.LinAlgError:
    #     cov_matrix = np.linalg.pinv(fisher_matrix, rcond=1e-12)

    # get the standard deviation for each parameter
    std_devs = np.sqrt(np.diag(cov_matrix))
    # print("Parameter standard deviations of M:", std_devs[0]/parameters.M)
    return std_devs, cov_matrix, fit_names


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
