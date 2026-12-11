"""Plot delay residual HDF5 files without smoothing the scientific data."""

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter


def plot_heatmap(path, smooth=0.0):
    path = Path(path)
    with h5py.File(path, "r") as handle:
        residual = handle["diff_matrix"][:]
        periods = handle["pbs"][:]
        phase = handle["phase"][:]
        order = handle.attrs.get("pn_order")
        phase_definition = handle.attrs.get("phase_definition", "")
    if residual.shape != (len(phase), len(periods)):
        raise ValueError(f"Unexpected residual grid shape: {residual.shape}")
    if not np.all(np.isfinite(residual)):
        raise ValueError("Residual grid contains failed or non-finite calculations")
    if smooth < 0:
        raise ValueError("Smoothing width cannot be negative")

    magnitude = np.abs(residual)
    raw_max = magnitude.max()
    if smooth:
        from scipy.ndimage import gaussian_filter

        magnitude = gaussian_filter(magnitude, sigma=smooth)

    with plt.rc_context(
        {
            "font.family": "serif",
            "font.size": 14,
            "mathtext.fontset": "stix",
            "text.usetex": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    ):
        fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
        mesh = ax.pcolormesh(
            periods,
            phase,
            magnitude,
            shading="nearest",
            cmap="plasma",
            rasterized=True,
            norm=Normalize(vmin=0, vmax=magnitude.max()),
        )
        ax.set_xscale("log")
        ax.set_xlabel("Orbital period [yr]")
        ax.set_ylabel(
            r"$(f_{\rm K}+\pi)/(2\pi)$" if phase_definition else "Sampling phase"
        )
        title = f"Full GR minus {order}PN" if order else "Delay residual"
        ax.set_title(title + (f" (smoothed, sigma={smooth:g})" if smooth else ""))
        ax.set_ylim(phase[0], phase[-1])
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5)))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        colorbar = fig.colorbar(mesh, ax=ax, pad=0.025)
        colorbar.set_label(r"$|\Delta t|$ [s]")
        colorbar.formatter.set_powerlimits((-3, 4))
        colorbar.update_ticks()
        suffix = "_smoothed" if smooth else ""
        output = path.with_name(path.stem + suffix + ".pdf")
        fig.savefig(output)
        plt.close(fig)
    print(
        f"{path}: raw max={raw_max:.9g} s, displayed max={magnitude.max():.9g} s -> {output}"
    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        default=["heatmap_1pn_corrected.h5", "heatmap_2pn_corrected.h5"],
    )
    parser.add_argument(
        "--smooth",
        type=float,
        default=0,
        help="Optional Gaussian width in grid cells; default is no smoothing",
    )
    args = parser.parse_args()
    for path in args.paths:
        plot_heatmap(path, smooth=args.smooth)
