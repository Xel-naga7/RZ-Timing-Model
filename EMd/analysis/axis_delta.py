from utils.params import Parameters

# 同时控制fit的参数以及要fit的参数的delta, 不和Parameters绑定


class Delta:
    _builders = {
        "M": lambda p: p.BH.M * 1e-6,
        "A": lambda p: 5.0 * 1e-4,
        "eta": lambda p: 2.0 * 1e-3,
        "lam": lambda p: 2.0 * 1e-3,
        "Pb": lambda p: p.Orbit.Pb * 2e-6,
        "e": lambda p: 3e-6,
        "i": lambda p: 2e-6,
        "omega": lambda p: 3e-6,
        "Omega": lambda p: 1.0 * 1e-2,
        "sigma": lambda p: p.Orbit.sigma * 1e-6,
        "N0": lambda p: 0.07,
        "nu": lambda p: p.Timing.nu * 1e-10 * 0.8,
        "dnu": lambda p: p.Timing.dnu * 1e-3 * 2.0,
        "epsilon0": lambda p: p.axis_rz_metric.epsilon0 * 1e-6,
        "a20": lambda p: 1e-4,  # Convergence-tested absolute step.
        "a00": lambda p: p.axis_rz_metric.a00 * 1e-6,
        "b00": lambda p: p.axis_rz_metric.b00 * 1e-6,
        "a01": lambda p: p.axis_rz_metric.a01 * 1e-6,
        "a21": lambda p: p.axis_rz_metric.a21 * 1e-6,
        "w01": lambda p: p.axis_rz_metric.w01 * 1e-6,
        "w21": lambda p: p.axis_rz_metric.w21 * 1e-6,
        "b01": lambda p: p.axis_rz_metric.b01 * 1e-6,
        "b21": lambda p: p.axis_rz_metric.b21 * 1e-6,
        "b": lambda p: p.BH.M * 2e-3,
    }
    """all Delta value of parameters maybe fitted, specific p to be fitted are stored in fit_names[]"""

    def __init__(self, p: Parameters, fit_names: list[str]):
        unknown = set(fit_names) - self._builders.keys()
        if unknown:
            raise ValueError(f"Unrecognized params: {unknown}")
        # give every known param a default of 0
        for name in self._builders:
            setattr(self, name, 0.0)
        # override the ones we’re fitting
        for name in fit_names:
            setattr(self, name, self._builders[name](p))

    # def __getattr__(self, name):
    #     if name in self._builders:
    #         return 0.0
    #     raise AttributeError(name)
