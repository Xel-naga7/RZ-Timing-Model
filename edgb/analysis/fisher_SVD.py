import numpy as np
import warnings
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


def _safe_get_N(get_N_func, toa_list, params, label=""):
    """Call get_N_from_toa, return None if it fails or produces NaN/Inf."""
    try:
        N = get_N_func(toa_list, params)
        if not np.all(np.isfinite(N)):
            n_bad = np.sum(~np.isfinite(N))
            warnings.warn(f"{label}: {n_bad}/{len(N)} non-finite N values")
            return None
        return N
    except Exception as e:
        warnings.warn(f"{label}: get_N_from_toa failed: {e}")
        return None


def _compute_gradient(get_N_func, toa_list, p, name, delta_value, err, nu):
    """
    Compute dN/d(param) using 4th-order finite differences.
    Falls back to 2nd-order if outer stencil points fail.
    Returns None if derivative cannot be computed.
    """
    # 4th order stencil: (-N_{+2} + 8*N_{+1} - 8*N_{-1} + N_{-2}) / (12*h)
    params_plus2 = differential_parameters(2 * delta_value, p, name)
    params_plus = differential_parameters(delta_value, p, name)
    params_minus = differential_parameters(-delta_value, p, name)
    params_minus2 = differential_parameters(-2 * delta_value, p, name)

    N_plus2 = _safe_get_N(get_N_func, toa_list, params_plus2, f"{name}+2h")
    N_plus = _safe_get_N(get_N_func, toa_list, params_plus, f"{name}+h")
    N_minus = _safe_get_N(get_N_func, toa_list, params_minus, f"{name}-h")
    N_minus2 = _safe_get_N(get_N_func, toa_list, params_minus2, f"{name}-2h")

    if N_plus is not None and N_minus is not None:
        if N_plus2 is not None and N_minus2 is not None:
            # 4th order
            derivative = (
                (N_minus2 - 8 * N_minus + 8 * N_plus - N_plus2)
                / (12 * delta_value)
                / err
                / nu
            )
        else:
            # Fall back to 2nd order central difference
            warnings.warn(f"{name}: falling back to 2nd-order finite difference")
            derivative = (N_plus - N_minus) / (2 * delta_value) / err / nu
        if np.all(np.isfinite(derivative)):
            return derivative
        else:
            n_bad = np.sum(~np.isfinite(derivative))
            warnings.warn(
                f"{name}: {n_bad}/{len(derivative)} non-finite derivative values"
            )
            return None
    else:
        warnings.warn(f"{name}: cannot compute derivative (inner stencil failed)")
        return None


def PE_gradient(toa_list, p: Parameters, err, fit_names):
    """
    Compute parameter estimation uncertainties using Fisher matrix.

    Pre-computes T-TOA tables for all perturbed parameter sets to ensure
    consistent sampling and avoid numerical noise.
    """
    if p.Option.case in ("schw", "schw-lp", "sph_rz", "sph_rz-lp"):
        d = sph_Delta(p, fit_names)
        get_N_func = st.get_N_from_toa
    elif p.Option.case in ("kerr", "kerr-lp", "axis_rz", "axis_rz-lp"):
        d = axis_Delta(p, fit_names)
        get_N_func = at.get_N_from_toa
    else:
        raise ValueError(f"Unrecognized case: {p.Option.case}")

    grad = []
    valid_names = []
    for name in fit_names:
        delta_value = getattr(d, name)
        derivative = _compute_gradient(
            get_N_func, toa_list, p, name, delta_value, err, p.Timing.nu
        )
        if derivative is not None:
            grad.append(derivative)
            valid_names.append(name)
        else:
            warnings.warn(
                f"Skipping parameter '{name}' due to numerical failure in gradient."
            )

    if len(grad) == 0:
        raise RuntimeError("All gradients failed — cannot build Fisher matrix.")

    n_params = len(grad)
    # Build Fisher matrix as G @ G^T (guaranteed PSD)
    G = np.array(grad)  # shape: (n_params, n_toa)
    fisher_matrix = G @ G.T

    # Invert via eigendecomposition (robust to near-singular Fisher matrices)
    eigvals, eigvecs = np.linalg.eigh(fisher_matrix)
    if eigvals[0] <= 0 or eigvals[-1] / eigvals[0] > 1e15:
        warnings.warn(
            f"Fisher matrix near-singular (min eigval={eigvals[0]:.2e}, "
            f"max eigval={eigvals[-1]:.2e}). "
            "Some parameter combinations are poorly constrained."
        )
    # Truncate eigenvalues below threshold to regularize
    threshold = eigvals[-1] * 1e-14
    inv_eigvals = np.where(eigvals > threshold, 1.0 / eigvals, 0.0)
    cov_matrix = (eigvecs * inv_eigvals) @ eigvecs.T

    # Map back to full parameter list (fill skipped params with inf)
    n_full = len(fit_names)
    cov_full = np.full((n_full, n_full), np.inf)
    valid_idx = [fit_names.index(n) for n in valid_names]
    for i_local, i_full in enumerate(valid_idx):
        for j_local, j_full in enumerate(valid_idx):
            cov_full[i_full, j_full] = cov_matrix[i_local, j_local]

    std_devs = np.sqrt(np.diag(cov_full))
    return std_devs, cov_full, fit_names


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
