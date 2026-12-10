import numpy as np
import os
import h5py
import multiprocessing as mp

from utils.constant import *
from utils.params import Parameters
from analysis import fisher as fm
from tqdm import tqdm

# Set environment to avoid oversubscription
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"


def compute_pe_point_with_toa(args):
    idx, Pb_val, err, toa_list, fit_names = args
    # Use a fresh parameter copy so workers stay independent
    p_copy = Parameters.from_values(
        case="sph_rz",
        M=4.3e6,
        A=0.6,
        lam=np.pi / 3,
        eta=np.pi * 5 / 9,
        Pb=Pb_val,
        e=0.8,
        i=np.pi / 5,
        omega=np.pi * 5 / 7,
        Omega=0,
        sigma=-np.pi / 3,
        N0=0,
        nu=2.0 / SEC,
        dnu=1e-15 / SEC / SEC,
        ddnu=0.0 / SEC / SEC / SEC,
        epsilon=0,
        a0=0,
        a1=0.0,
        a2=0.0,
        b0=0.0,
        b1=0.0,
        b2=0.0,
        epsilon0=0.1111111111111111,
        a20=0.12345679012345677,
        a00=0.0,
        b00=0.0,
        a01=0.0,
        a21=0.0,
        w01=0.0,
        w21=0.0,
        b01=0.0,
        b21=0.0,
        b=0,  # 认为b的真值是0
    )
    std_devs, cov_matrix, names = fm.PE_gradient(toa_list, p_copy, err, fit_names)
    # sigma_q = fm.get_sigma_q(p_copy, cov_matrix, names)
    return idx, std_devs  # , sigma_q

    # std_devs = fm.PE_gradient(toa_list, p_copy, err, fit_names)
    # return idx, std_devs


"""
    std_devs, cov_matrix, names = fm.PE_gradient(toa_list, p_copy, err, fit_names)
    sigma_q = fm.get_sigma_q(p_copy, cov_matrix, names)
    return idx, std_devs, sigma_q


# sigma_q is now computed inside compute_pe_point_with_toa via fm.get_sigma_q"""

# def get_sigma_q(p, dA, da20, deps):
#     A = p.BH.A
#     a20 = p.axis_rz_metric.a20
#     eps = p.axis_rz_metric.epsilon0
#     sigma_q = -((2 * A * dA) / 3) - (8 * (da20 - 3 * a20 * deps + da20 * eps)) / (3 * (1 + eps) ** 4)
#     return sigma_q


def get_q(p):
    A = p.BH.A
    a20 = p.axis_rz_metric.a20
    eps = p.axis_rz_metric.epsilon0
    q = (-a20 * (2 / (1 + eps)) ** 3 - A**2) / 3
    return q


if __name__ == "__main__":
    p = Parameters.from_values(
        case="sph_rz",
        M=4.3e6,
        A=0.6,
        lam=np.pi / 3,
        eta=np.pi * 5 / 9,
        Pb=0.5,
        e=0.8,
        i=np.pi / 5,
        omega=np.pi * 5 / 7,
        Omega=0,
        sigma=-np.pi / 3,
        N0=0,
        nu=2.0 / SEC,
        dnu=1e-15 / SEC / SEC,
        ddnu=0.0 / SEC / SEC / SEC,
        epsilon=0,
        a0=0,
        a1=0.0,
        a2=0.0,
        b0=0.0,
        b1=0.0,
        b2=0.0,
        epsilon0=0.1111111111111111,
        a20=0.12345679012345677,
        a00=0.0,
        b00=0.0,
        a01=0.0,
        a21=0.0,
        w01=0.0,
        w21=0.0,
        b01=0.0,
        b21=0.0,
        b=0,
    )
    toa_list = np.arange(0, 5 * yr, 1 * WEEK)[0:260]
    toa_list += 1 * DAY  # add 1 day offset to avoid T_inverse start from negative value

    err = 1e-3 * SEC  # 1 ms timing error
    fit_names = [
        "M",
        "e",
        "Pb",
        "i",
        "omega",
        "sigma",
        "N0",
        "nu",
        "dnu",
        "b",
    ]  # "a20","epsilon0"

    Pb_pe_list = np.logspace(np.log10(0.1), np.log10(1), 10) * yr  # 0.1 - 1 year
    # Pb_pe_list = np.linspace(0.5,1,100)
    # print(Pb_pe_list[0])
    print(f"Running parallel PE for {len(Pb_pe_list)} orbital periods...")
    flush_every = 20  # flush HDF5 every N writes
    output_path = "spin06_rerun.h5"

    with h5py.File(output_path, "w") as h5f:
        pb_ds = h5f.create_dataset(
            "Pb_list", shape=(len(Pb_pe_list),), dtype="f8", chunks=True
        )
        sigma_m_ds = h5f.create_dataset(
            "sigma_M", shape=(len(Pb_pe_list),), dtype="f8", chunks=True
        )
        # sigma_chi_ds = h5f.create_dataset("sigma_chi", shape=(len(Pb_pe_list),), dtype="f8", chunks=True)
        sigma_b_ds = h5f.create_dataset(
            "sigma_b", shape=(len(Pb_pe_list),), dtype="f8", chunks=True
        )
        # sigma_epsilon0_ds = h5f.create_dataset("sigma_epsilon0", shape=(len(Pb_pe_list),), dtype="f8", chunks=True)
        # sigma_q_ds = h5f.create_dataset("sigma_q", shape=(len(Pb_pe_list),), dtype="f8", chunks=True)

        work_items = (
            (idx, Pb_val, err, toa_list, fit_names)
            for idx, Pb_val in tqdm(enumerate(Pb_pe_list), desc="Computing its")
        )

        with mp.get_context("spawn").Pool(processes=10) as pool:
            for idx, sigma_val in pool.imap_unordered(
                compute_pe_point_with_toa, work_items
            ):
                pb_ds[idx] = Pb_pe_list[idx] / yr
                sigma_m_ds[idx] = sigma_val[0] / p.BH.M
                # sigma_chi_ds[idx] = sigma_val[1] / p.BH.A
                sigma_b_ds[idx] = sigma_val[-1] / p.BH.M
                # sigma_q_ds[idx] = sigma_q / abs(get_q(p))
                # print("sigma_b =",sigma_b_ds)
                if (idx + 1) % flush_every == 0:
                    h5f.flush()

        h5f.flush()
    print(f"Finished saving mass error vs Pb data to {output_path}.")

"""
        with mp.get_context("spawn").Pool(processes=10) as pool:
            for idx, sigma_val, sigma_q in pool.imap_unordered(compute_pe_point_with_toa, work_items):
                pb_ds[idx] = Pb_pe_list[idx] / yr
                sigma_m_ds[idx] = sigma_val[0]/p.BH.M
                sigma_chi_ds[idx] = sigma_val[1]/p.BH.A
                sigma_a20_ds[idx] = sigma_val[12]
                sigma_epsilon0_ds[idx] = sigma_val[13]
                sigma_q_ds[idx] = sigma_q / abs(get_q(p))
                if (idx + 1) % flush_every == 0:
                    h5f.flush()"""
