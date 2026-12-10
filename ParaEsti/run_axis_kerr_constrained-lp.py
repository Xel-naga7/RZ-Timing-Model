"""Fisher precision for a Kerr-constrained axisymmetric timing model."""

import multiprocessing as mp
import os

import h5py
import numpy as np
from tqdm import tqdm

from analysis import fisher as fm
from utils.constant import *
from utils.params import Parameters

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"


def compute_pe_point_with_toa(args):
    i_pb, Pb_val, err, toa_list, fit_names = args
    p = Parameters.from_values(
        case="kerr-lp",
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
        ddnu=0.0,
        epsilon=0,
        a0=0.0,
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
        a21=-0.012345679012345678,
        w01=0.0,
        w21=0.0,
        b01=0.0,
        b21=0.0,
    )
    std_devs, covariance, names = fm.PE_gradient(toa_list, p, err, fit_names)
    sigma_q_over_abs_q = fm.get_sigma_q_over_abs_q(p, covariance, names)
    return (
        i_pb,
        std_devs[names.index("M")],
        std_devs[names.index("A")],
        sigma_q_over_abs_q,
    )


if __name__ == "__main__":
    p = Parameters.from_values(
        case="kerr-lp",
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
        ddnu=0.0,
        epsilon=0,
        a0=0.0,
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
        a21=-0.012345679012345678,
        w01=0.0,
        w21=0.0,
        b01=0.0,
        b21=0.0,
    )
    toa_list = np.arange(0, 5 * yr, WEEK)[:260] + DAY
    err = 1e-3 * SEC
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
    ]
    Pb_list = np.linspace(0.1, 3.0, 100) * yr

    output_path = "Para_axis_kerr_constrained-lp.h5"
    with h5py.File(output_path, "w") as h5f:
        h5f.create_dataset("Pb_list", data=Pb_list / yr)
        sigma_M = h5f.create_dataset("sigma_M", shape=Pb_list.shape, dtype="f8")
        sigma_A = h5f.create_dataset("sigma_A", shape=Pb_list.shape, dtype="f8")
        sigma_q = h5f.create_dataset(
            "sigma_q_over_abs_q", shape=Pb_list.shape, dtype="f8"
        )

        work_items = (
            (i_pb, Pb_val, err, toa_list, fit_names)
            for i_pb, Pb_val in enumerate(Pb_list)
        )
        with mp.get_context("spawn").Pool(processes=mp.cpu_count()) as pool:
            for i_pb, sigma_M_val, sigma_A_val, sigma_q_over_abs_q in tqdm(
                pool.imap_unordered(compute_pe_point_with_toa, work_items),
                total=len(Pb_list),
                desc="Computing Kerr-constrained precision",
            ):
                sigma_M[i_pb] = sigma_M_val / p.BH.M
                sigma_A[i_pb] = sigma_A_val / p.BH.A
                sigma_q[i_pb] = sigma_q_over_abs_q

    print(f"Finished saving Kerr-constrained precision to {output_path}.")
