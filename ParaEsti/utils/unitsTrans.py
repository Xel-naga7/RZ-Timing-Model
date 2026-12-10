from utils.constant import *

__all__ = ["yr_to_natural", "natural_to_yr", "mpc_to_natural", "natural_to_mpc"]


# 在代码数值计算部分无量纲化, G=c=M=1
def yr_to_natural(t_yr: float, M_bh: float) -> float:
    """
    Convert time from years to natural units (G=c=M=1)

    Parameters
    -----------
    t_yr : float
        Time in years
    M_bh : float
        Black hole mass in solar masses

    Returns
    --------
    t_natural: float
        Time in natural units

    """
    M_in_yr = G_NEWTON * M_bh / (C_SPEED**3)  # Convert mass to time units (years)
    t_natural = t_yr / M_in_yr
    return t_natural


def natural_to_yr(t_natural: float, M_bh: float) -> float:
    """
    Convert time from natural units (G=c=M=1) to years

    Parameters
    -----------
    t_natural : float
        Time in natural units
    M_bh : float
        Black hole mass in solar masses

    Returns
    --------
    t_yr: float
        Time in years

    """
    M_in_yr = G_NEWTON * M_bh / (C_SPEED**3)  # Convert mass to time units (years)
    t_yr = t_natural * M_in_yr
    return t_yr


def mpc_to_natural(l_mpc: float, M_bh: float) -> float:
    """
    Convert length from mpc to natural units (G=c=M=1)

    Paramsters
    -----------
    l_mpc: float
        length in mpc
    M_bh: float
        Black hole mass in solar masses

    Returns
    --------
    l_natural : float
        length in natural units

    """
    M_in_mpc = G_NEWTON * M_bh / (C_SPEED**2)  # Convert mass to length units (mpc)
    l_natural = l_mpc / M_in_mpc
    return l_natural


def natural_to_mpc(l_natural: float, M_bh: float) -> float:
    """
    Convert length from natural units (G=c=M=1) to mpc

    Paramsters
    -----------
    l_natural: float
        length in natural units
    M_bh: float
        Black hole mass in solar masses

    Returns
    --------
    l_mpc: float
        length in mpc
    """
    M_in_mpc = G_NEWTON * M_bh / (C_SPEED**2)  # Convert mass to length units (mpc)
    l_mpc = l_natural * M_in_mpc
    return l_mpc
