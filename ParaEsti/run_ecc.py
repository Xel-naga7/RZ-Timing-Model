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
    idx, e_val, err, toa_list, fit_names = args
    # Use a fresh parameter copy so workers stay independent
    p_copy = Parameters.from_values(
        case="schw",
        M=4.3e6,
        A=0.6,
        lam=np.pi / 3,
        eta=np.pi * 5 / 9,
        Pb=0.5,
        e=e_val,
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
    )
    std_devs, cov_matrix, names = fm.PE_gradient(toa_list, p_copy, err, fit_names)
    _ = cov_matrix
    return idx, std_devs[names.index("M")]


if __name__ == "__main__":
    p = Parameters.from_values(
        case="schw",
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
    )
    toa_list = np.arange(0, 5 * yr, 1 * WEEK)[0:260]
    toa_list += 1 * DAY  # add 1 day offset to avoid T_inverse start from negative value

    err = 1e-3 * SEC  # 1 ms timing error
    fit_names = ["M", "e", "Pb", "i", "omega", "sigma", "N0", "nu", "dnu"]

    e_pe_list = np.linspace(0.1, 0.9, 50)

    print(f"Running parallel PE for {len(e_pe_list)} eccentricities...")
    flush_every = 20  # flush HDF5 every N writes
    output_path = "Ecc_50.h5"

    with h5py.File(output_path, "w") as h5f:
        e_ds = h5f.create_dataset(
            "e_list", shape=(len(e_pe_list),), dtype="f8", chunks=True
        )
        sigma_m_ds = h5f.create_dataset(
            "sigma_M", shape=(len(e_pe_list),), dtype="f8", chunks=True
        )

        work_items = (
            (idx, e_val, err, toa_list, fit_names)
            for idx, e_val in enumerate(e_pe_list)
        )

        with mp.get_context("spawn").Pool(processes=mp.cpu_count()) as pool:
            for idx, sigma_val in pool.imap_unordered(
                compute_pe_point_with_toa, work_items
            ):
                e_ds[idx] = e_pe_list[idx]
                sigma_m_ds[idx] = sigma_val / p.BH.M
                if (idx + 1) % flush_every == 0:
                    h5f.flush()

        h5f.flush()
    print(f"Finished saving mass error vs eccentricity data to {output_path}.")
