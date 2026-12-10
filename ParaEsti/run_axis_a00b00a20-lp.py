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
    i_pb, i_e, Pb_val, e_val, err, toa_list, fit_names = args
    # Use a fresh parameter copy so workers stay independent
    p_copy = Parameters.from_values(
        case="axis_rz-lp",
        M=4.3e6,
        A=0.6,
        lam=np.pi / 3,
        eta=np.pi * 5 / 9,
        Pb=Pb_val,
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

    # Robustly locate sigma_b even if output ordering changes.

    return (
        i_pb,
        i_e,
        std_devs[names.index("a00")],
        std_devs[names.index("b00")],
        std_devs[names.index("a20")],
        std_devs[names.index("M")],
        std_devs[names.index("A")],
    )

    # std_devs = fm.PE_gradient(toa_list, p_copy, err, fit_names)
    # return idx, std_devs


"""
    std_devs, cov_matrix, names = fm.PE_gradient(toa_list, p_copy, err, fit_names)
    sigma_q = fm.get_sigma_q(p_copy, cov_matrix, names)
    return idx, std_devs, sigma_q


# sigma_q is now computed inside compute_pe_point_with_toa via fm.get_sigma_q"""


if __name__ == "__main__":
    p = Parameters.from_values(
        case="axis_rz-lp",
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
    fit_names = [
        "M",
        "A",
        "lam",
        "eta",
        "e",
        "Pb",
        "i",
        "omega",
        "sigma",
        "N0",
        "nu",
        "dnu",
        "a00",
        "b00",
        "a20",
    ]  # "a20","epsilon0"

    Pb_pe_list = np.logspace(np.log10(0.1), np.log10(1.0), 20) * yr  # 0.1 - 1 year
    e_pe_list = np.linspace(0.1, 0.9, 9)

    print(
        f"Running parallel a0/a1 estimates for {len(Pb_pe_list) * len(e_pe_list)} parameter points..."
    )
    flush_every = 20  # flush HDF5 every N writes
    output_path = "Para_axis_a00b00a20-lp.h5"

    with h5py.File(output_path, "w") as h5f:
        pb_ds = h5f.create_dataset(
            "Pb_list", shape=(len(Pb_pe_list),), dtype="f8", chunks=True
        )
        e_ds = h5f.create_dataset(
            "e_list", shape=(len(e_pe_list),), dtype="f8", chunks=True
        )
        sigma_a00_ds = h5f.create_dataset(
            "sigma_a00",
            shape=(len(Pb_pe_list), len(e_pe_list)),
            dtype="f8",
            chunks=True,
        )
        sigma_b00_ds = h5f.create_dataset(
            "sigma_b00",
            shape=(len(Pb_pe_list), len(e_pe_list)),
            dtype="f8",
            chunks=True,
        )
        sigma_a20_ds = h5f.create_dataset(
            "sigma_a20",
            shape=(len(Pb_pe_list), len(e_pe_list)),
            dtype="f8",
            chunks=True,
        )
        sigma_M_ds = h5f.create_dataset(
            "sigma_M",
            shape=(len(Pb_pe_list), len(e_pe_list)),
            dtype="f8",
            chunks=True,
        )
        sigma_A_ds = h5f.create_dataset(
            "sigma_A",
            shape=(len(Pb_pe_list), len(e_pe_list)),
            dtype="f8",
            chunks=True,
        )

        pb_ds[:] = Pb_pe_list / yr
        e_ds[:] = e_pe_list

        work_items = (
            (i_pb, i_e, Pb_val, e_val, err, toa_list, fit_names)
            for i_pb, Pb_val in enumerate(Pb_pe_list)
            for i_e, e_val in enumerate(e_pe_list)
        )

        with mp.get_context("spawn").Pool(processes=10) as pool:
            for n_done, (
                i_pb,
                i_e,
                sigma_a00_val,
                sigma_b00_val,
                sigma_a20_val,
                sigma_M_val,
                sigma_A_val,
            ) in enumerate(
                tqdm(
                    pool.imap_unordered(compute_pe_point_with_toa, work_items),
                    total=len(Pb_pe_list) * len(e_pe_list),
                    desc="Computing sigma_a00/sigma_b00/sigma_a20",
                ),
                start=1,
            ):
                sigma_a00_ds[i_pb, i_e] = sigma_a00_val
                sigma_b00_ds[i_pb, i_e] = sigma_b00_val
                sigma_a20_ds[i_pb, i_e] = sigma_a20_val
                sigma_M_ds[i_pb, i_e] = sigma_M_val / p.BH.M
                sigma_A_ds[i_pb, i_e] = sigma_A_val / p.BH.A
                if n_done % flush_every == 0:
                    h5f.flush()

        h5f.flush()
    print(f"Finished saving sigma_a0 grid data to {output_path}.")
