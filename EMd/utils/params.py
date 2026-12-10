import numpy as np


class BH:
    """
    parameters for BH, sph case only keep M
    include M, A, eta, lam
    """

    def __init__(self, M: float, A: float, eta: float, lam: float):
        self.M = M  # Black hole mass
        self.A = A  # Black hole spin
        self.eta = eta  # angle between the BH spin and the direction of the line of sight, cf Wex et al. 1999
        self.lam = lam  # angle between the projection of the BH spin on to the plane of the sky and the ascending node of the binary orbit


# pulsar 的参数在这个项目里不需要, 如果加测地进动或者abbreviation delay的时候需要考虑
#  class Pulsar:
#     """
#     parameters for pulsar, as test particle
#     """
#     def __init__(self):
#         pass


# 这里注意后面要把tp换成sigma= -n*tp或者真近点角好一点, 但是我想先和Hu的结果对照,因此先用着tp
class Orbit:
    """
    parameters for the orbit of the pulsar
    include Pb, e, i, omega, Omega, tp
    """

    def __init__(
        self, Pb: float, e: float, i: float, omega: float, Omega: float, sigma: float
    ):
        self.Pb = Pb  # orbital period
        self.e = e  # eccentricity
        self.i = i  # inclination angle
        self.omega = omega  # argument of periastron
        self.Omega = Omega  # longitude of ascending node
        self.sigma = sigma  # mean anomaly at t=0 -n*tp


class Timing:
    """
    parameters for timing observation
    include N0, nu, dnu, ddnu
    """

    def __init__(self, N0: float, nu: float, dnu: float, ddnu: float):
        self.N0 = N0  # initial number of roations
        self.nu = nu  # freq
        self.dnu = dnu  # freq derivative
        self.ddnu = ddnu  # second freq derivative


class sph_rz_metric:
    """
    metric parameters for the sph case rz_metric
    include a0, a1, b0, b1
    """

    def __init__(
        self,
        epsilon: float,
        a0: float,
        a1: float,
        a2: float,
        b0: float,
        b1: float,
        b2: float,
    ):
        self.epsilon = epsilon
        self.a0 = a0
        self.a1 = a1
        self.a2 = a2
        self.b0 = b0
        self.b1 = b1
        self.b2 = b2


class axis_rz_metric:
    """
    metric parameters for the axisymmetric case rz_metric
    include epsilon0, a20, a00, b00.
    spin A is included in BH class,
    epsilon0 is the deviation parameter of event horizon radius,
    a20 is related to quadrupole moment deviation
    a00,b00 are related to PPN parameters
    """

    def __init__(
        self,
        epsilon0: float,
        a20: float,
        a00: float,
        b00: float,
        a01: float,
        a21: float,
        w01: float,
        w21: float,
        b01: float,
        b21: float,
    ):
        self.epsilon0 = epsilon0
        self.a20 = a20
        self.a00 = a00
        self.b00 = b00
        self.a01 = a01
        self.a21 = a21
        self.w01 = w01
        self.w21 = w21
        self.b01 = b01
        self.b21 = b21


class Theory_specific:
    def __init__(self, b: float):
        self.b = b


class Option:
    """
    control options for different cases
    include case: 'schw', 'sph_rz', 'schw-lp', 'sph_rz-lp',  'kerr', 'kerr-lp', 'axis_rz', 'axis_rz-lp'
    "lp" means light propagation by numerical integration
    "rz" means open additional metric deviation parameters
    """

    def __init__(self, case: str):
        if case not in (
            "schw",
            "schw-lp",
            "sph_rz",
            "sph_rz-lp",
            "kerr",
            "kerr-lp",
            "axis_rz",
            "axis_rz-lp",
        ):
            raise ValueError(
                f"{case} is not a valid str, choose from "
                "'schw', 'schw-lp', 'sph_rz', 'sph_rz-lp'"
            )
        self.case = case  #'schw', 'schw-lp', 'sph_rz', 'sph_rz-lp', 'kerr', 'kerr-lp', 'axis_rz', 'axis_rz-lp'


class Parameters:
    """
    all parameters for the simulation
    use method from_values() to instantiate
    """

    def __init__(
        self,
        BH: BH,
        Orbit: Orbit,
        Timing: Timing,
        Option: Option,
        sph_rz_metric: sph_rz_metric,
        axis_rz_metric: axis_rz_metric,
        Theory_specific: Theory_specific,
    ):
        self.BH = BH
        self.Orbit = Orbit
        self.Timing = Timing
        self.Option = Option
        self.sph_rz_metric = sph_rz_metric
        self.axis_rz_metric = axis_rz_metric
        self.Theory_specific = Theory_specific

    def from_values(
        case: str,
        M: float,
        A: float,
        eta: float,
        lam: float,
        Pb: float,
        e: float,
        i: float,
        omega: float,
        Omega: float,
        sigma: float,
        N0: float,
        nu: float,
        dnu: float,
        ddnu: float,
        epsilon: float,
        a0: float,
        a1: float,
        a2: float,
        b0: float,
        b1: float,
        b2: float,
        epsilon0: float,
        a20: float,
        a00: float,
        b00: float,
        a01: float,
        a21: float,
        w01: float,
        w21: float,
        b01: float,
        b21: float,
        b: float,
    ) -> "Parameters":
        if case in (
            "schw",
            "schw-lp",
            "sph_rz",
            "sph_rz-lp",
        ):  # for spherical cases, set spin and angles to zero, axis_rz_metric params to zero
            A = 0.0  # for sph cases, set A=0
            eta = 0.0
            lam = 0.0
            epsilon0 = 0.0
            a20 = 0.0
            a00 = 0.0
            b00 = 0.0
            a01 = 0.0
            a21 = 0.0
            w01 = 0.0
            w21 = 0.0
            b01 = 0.0
            b21 = 0.0

            if case in (
                "schw",
                "schw-lp",
            ):  # for schw cases, set all deviation parameters to zero
                epsilon = 0.0
                a0 = 0.0
                a1 = 0.0
                a2 = 0.0
                b0 = 0.0
                b1 = 0.0
                b2 = 0.0
            else:
                pass  # keep sph_rz_metric params as given
            # TRY pass schw case initial params to all sph case, it would not affect PE results, but can asure code working from schw initial params.
            # epsilon = 0.0
            # a0 = 0.0
            # a1 = 0.0
            # a2 = 0.0
            # b0 = 0.0
            # b1 = 0.0
            # b2 = 0.0
        elif case in (
            "kerr",
            "kerr-lp",
            "axis_rz",
            "axis_rz-lp",
        ):  # for axisymmetric cases, set sph_rz_metric params to zero
            epsilon = 0.0
            a0 = 0.0
            a1 = 0.0
            a2 = 0.0
            b0 = 0.0
            b1 = 0.0
            b2 = 0.0
            if case in (
                "kerr",
                "kerr-lp",
            ):  # for kerr cases, set axis_rz_metric PPN params to zero
                a00 = 0.0
                b00 = 0.0
                r0 = 1 + np.sqrt(1 - A**2)  # event horizon radius for Kerr
                epsilon0 = (2 - r0) / r0
                a20 = 2 * A**2 / r0**3
                a01 = 0.0
                a21 = -(A**4) / r0**4
                w01 = 0.0
                w21 = 0.0
                b01 = 0.0
                b21 = 0.0
            else:
                pass  # keep axis_rz_metric params as given
            # a00 = 0.0
            # b00 = 0.0
            # r0 = 1 + np.sqrt(1 - A**2)  # event horizon radius for Kerr
            # epsilon0 = (2 - r0) / r0
            # a20 = 2 * A**2 / r0**3
        else:
            raise ValueError(
                f"{case} is not a valid str, choose from "
                "'schw', 'schw-lp', 'sph_rz', 'sph_rz-lp', 'kerr', 'kerr-lp', 'axis_rz', 'axis_rz-lp'"
            )
        return Parameters(
            BH=BH(M, A, eta, lam),
            Orbit=Orbit(Pb, e, i, omega, Omega, sigma),
            Timing=Timing(N0, nu, dnu, ddnu),
            Option=Option(case),
            sph_rz_metric=sph_rz_metric(epsilon, a0, a1, a2, b0, b1, b2),
            axis_rz_metric=axis_rz_metric(
                epsilon0, a20, a00, b00, a01, a21, w01, w21, b01, b21
            ),
            Theory_specific=Theory_specific(b),
        )

    def copy(self) -> "Parameters":
        """Deep-copy all parameter groups to avoid shared references."""
        return Parameters(
            BH=BH(self.BH.M, self.BH.A, self.BH.eta, self.BH.lam),
            Orbit=Orbit(
                self.Orbit.Pb,
                self.Orbit.e,
                self.Orbit.i,
                self.Orbit.omega,
                self.Orbit.Omega,
                self.Orbit.sigma,
            ),
            Timing=Timing(
                self.Timing.N0,
                self.Timing.nu,
                self.Timing.dnu,
                self.Timing.ddnu,
            ),
            Option=Option(self.Option.case),
            sph_rz_metric=sph_rz_metric(
                self.sph_rz_metric.epsilon,
                self.sph_rz_metric.a0,
                self.sph_rz_metric.a1,
                self.sph_rz_metric.a2,
                self.sph_rz_metric.b0,
                self.sph_rz_metric.b1,
                self.sph_rz_metric.b2,
            ),
            axis_rz_metric=axis_rz_metric(
                self.axis_rz_metric.epsilon0,
                self.axis_rz_metric.a20,
                self.axis_rz_metric.a00,
                self.axis_rz_metric.b00,
                self.axis_rz_metric.a01,
                self.axis_rz_metric.a21,
                self.axis_rz_metric.w01,
                self.axis_rz_metric.w21,
                self.axis_rz_metric.b01,
                self.axis_rz_metric.b21,
            ),
            Theory_specific=Theory_specific(
                self.Theory_specific.b,
            ),
        )

    def GRconstraint_axis(self):
        """Apply physical constraints to parameters."""
        r0 = 1 + np.sqrt(1 - self.BH.A**2)  # event horizon radius for Kerr
        setattr(self.axis_rz_metric, "epsilon0", (2 - r0) / r0)  # GR constrint
        setattr(self.axis_rz_metric, "a20", 2 * self.BH.A**2 / r0**3)
        setattr(self.axis_rz_metric, "a21", -self.BH.A**4 / r0**4)
        setattr(self.axis_rz_metric, "w01", 0.0)
        setattr(self.axis_rz_metric, "w21", 0.0)
        setattr(self.axis_rz_metric, "b01", 0.0)
        setattr(self.axis_rz_metric, "b21", 0.0)
        setattr(
            self.axis_rz_metric, "a00", 0.0
        )  # GR constraint, so PPN parameters are zero
        setattr(self.axis_rz_metric, "b00", 0.0)

    def GRconstraint_sph(self):
        """Apply physical constraints to parameters."""
        setattr(self.sph_rz_metric, "epsilon", 0.0)  # GR constrint
        setattr(self.sph_rz_metric, "a0", 0.0)
        setattr(self.sph_rz_metric, "a1", 0.0)
        setattr(self.sph_rz_metric, "a2", 0.0)
        setattr(self.sph_rz_metric, "b0", 0.0)
        setattr(self.sph_rz_metric, "b1", 0.0)
        setattr(self.sph_rz_metric, "b2", 0.0)

    def EMdconstraint_sph(self):
        b = self.Theory_specific.b
        mu = self.BH.M - b
        setattr(self.sph_rz_metric, "epsilon", np.sqrt(1 + b / mu) - 1)  # GR constrint
        setattr(self.sph_rz_metric, "a0", b / 2 / mu)
        setattr(
            self.sph_rz_metric,
            "a1",
            2 * np.sqrt(1 + b / mu) + 1 / (1 + b / 2 / mu) - 3 - b / 2 / mu,
        )
        setattr(
            self.sph_rz_metric,
            "a2",
            (
                np.sqrt(1 + b / mu)
                - 0.5
                - b * b / 4 / mu / mu
                + (b / 2 / mu) * (np.sqrt(1 + b / mu) - 1)
            )
            / (1 + b / 2 / mu)
            / (1 + b / 2 / mu),
        )
        setattr(self.sph_rz_metric, "b0", 0.0)
        setattr(self.sph_rz_metric, "b1", np.sqrt(1 + b / mu) / (1 + b / 2 / mu) - 1)
        setattr(
            self.sph_rz_metric,
            "b2",
            np.sqrt(1 + b / mu) / (1 + b / 2 / mu)
            - 1
            - b * b / (b + 2 * mu) / (b + 2 * mu),
        )

    def EMdconstraint_axis(self):
        b = self.Theory_specific.b
        mu = self.BH.M - b
        a = self.BH.A * self.BH.M
        r0 = np.sqrt((mu + b + np.sqrt(mu * mu - a * a)) ** 2 - b * b)
        setattr(self.axis_rz_metric, "epsilon0", (2 * self.BH.M - r0) / r0)
        setattr(self.axis_rz_metric, "k00", a * a / r0 / r0)
        setattr(self.axis_rz_metric, "w00", 2 * a * self.BH.M / r0 / r0)
        setattr(self.axis_rz_metric, "a00", 2 * b * self.BH.M / r0 / r0)
        setattr(self.axis_rz_metric, "b00", 0.0)
        setattr(self.axis_rz_metric, "a20", 2 * a**2 * self.BH.M / r0**3)
        setattr(
            self.axis_rz_metric,
            "a01",
            (
                2
                * (mu + b)
                * (2 * b**2 + r0**2 + (2 * r0 - 3 * b) * np.sqrt(r0**2 + b**2))
                / (r0**2 * np.sqrt(r0**2 + b**2))
                - 3 * (r0**2 + a**2) / r0**2
            ),
        )
        setattr(
            self.axis_rz_metric,
            "a21",
            -(a**4 + 2 * a**2 * (mu + b) * (b + r0 - np.sqrt(r0**2 + b**2))) / r0**4,
        )
        setattr(
            self.axis_rz_metric,
            "k21",
            (a**4 - 2 * a**2 * (mu + b) * (np.sqrt(r0**2 + b**2) - b)) / r0**4,
        )
        setattr(
            self.axis_rz_metric,
            "w01",
            (2 * a * (mu + b) * (b + r0 - np.sqrt(r0**2 + b**2))) / r0**3,
        )
        setattr(self.axis_rz_metric, "w21", 0.0)
        setattr(self.axis_rz_metric, "b01", (r0 / np.sqrt(r0**2 + b**2)) - 1)
        setattr(self.axis_rz_metric, "b21", 0.0)

    def set_value(self, name: str, value: float):
        """Set parameter value by name, e.g., 'BH.M', 'Orbit.e'."""
        if name in vars(self.BH):
            section_name = "BH"
            param_name = name
        elif name in vars(self.Orbit):
            section_name = "Orbit"
            param_name = name
        elif name in vars(self.Timing):
            section_name = "Timing"
            param_name = name
        elif name in vars(self.sph_rz_metric):
            section_name = "sph_rz_metric"
            param_name = name
        elif name in vars(self.axis_rz_metric):
            section_name = "axis_rz_metric"
            param_name = name
        elif name in vars(self.Theory_specific):
            section_name = "Theory_specific"
            param_name = name
        else:
            raise ValueError(f"Parameter name '{name}' not recognized.")
        section = getattr(self, section_name)
        setattr(section, param_name, value)
        if self.Option.case in ("schw", "schw-lp"):
            self.GRconstraint_sph()
        elif self.Option.case in ("kerr", "kerr-lp"):
            self.GRconstraint_axis()
        elif self.Option.case in ("sph_rz", "sph_rz-lp"):
            self.EMdconstraint_sph()  # 这个程序专门计算EMd， 这里加入EMd约束
            # pass  # no additional constraints for general metric cases
        elif self.Option.case in ("axis_rz", "axis_rz-lp"):
            self.EMdconstraint_axis()
        else:
            raise ValueError(f"Unrecognized case: {self.Option.case}")

    def get_value(self, name: str) -> float:
        """Get parameter value by name, e.g., 'BH.M', 'Orbit.e'."""
        # section_name, param_name = name.split('.')
        if name in vars(self.BH):
            section_name = "BH"
            param_name = name
        elif name in vars(self.Orbit):
            section_name = "Orbit"
            param_name = name
        elif name in vars(self.Timing):
            section_name = "Timing"
            param_name = name
        elif name in vars(self.sph_rz_metric):
            section_name = "sph_rz_metric"
            param_name = name
        elif name in vars(self.axis_rz_metric):
            section_name = "axis_rz_metric"
            param_name = name
        elif name in vars(self.Theory_specific):
            section_name = "Theory_specific"
            param_name = name
        else:
            raise ValueError(f"Parameter name '{name}' not recognized.")
        section = getattr(self, section_name)
        return getattr(section, param_name)
