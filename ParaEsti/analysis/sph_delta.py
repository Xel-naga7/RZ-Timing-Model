from utils.params import Parameters

# 同时控制fit的参数以及要fit的参数的delta, 不和Parameters绑定


class Delta:
    _builders = {
        "M": lambda p: p.BH.M * 1e-6,
        "Pb": lambda p: p.Orbit.Pb * 0.2 * 1e-8,
        "e": lambda p: 0.3 * 1e-6,
        "i": lambda p: 2 * 1e-7,
        "omega": lambda p: 3.0 * 1e-7,
        "Omega": lambda p: 1.0 * 1e-2,
        "sigma": lambda p: p.Orbit.sigma * 1e-6,
        "N0": lambda p: 0.07,
        "nu": lambda p: p.Timing.nu * 1e-10 * 0.8,
        "dnu": lambda p: p.Timing.dnu * 1e-3 * 2.0,
        "epsilon": lambda p: 1e-6,
        "a0": lambda p: 1e-6,
        "b0": lambda p: 1e-6,
        "a1": lambda p: 1e-6,
        "b1": lambda p: 1e-6,
        "a2": lambda p: 1e-6,  # no use to change a2,b2 step size, because when a1=b1=0, a2,b2 can not be fitted, so the gradient will be 0, and the fisher matrix will be singular
        "b2": lambda p: 1e-6,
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
