# All parameters calculated in natural units (G = 1, c = 1)
# BH mass M is explicitly set to 1 in the code

# 需要用到constan的地方: 单位转换(特别是注意频率等); 绘图
# 考虑到pulsar的频率和M无关, 因此考虑在整个外部的代码(算N,PE等过程)中单位选择为 mpc-yr-solar mass 体系
# 但是在计算轨道以及时间延迟的代码中仍然使用G=c=M=1的无量纲体系, 因此需要在参数传递的时候进行单位转换

mpc = 1.0
yr = 1.0
solar_mass = 1.0

BH_MASS_REF = 4.3e6 * solar_mass
"""BH mass reference value 4.3e6 M_solar"""

SEC = yr / 31557600.0
"""1 seconds in yr, about 3.1688e-8 yr"""
METER = mpc / 3.085677581491367e13
"""1 meter in mpc, about 3.2408e-14 mpc"""
KG = solar_mass / 1.988409870698051e30
"""1 kg in solar mass, about 5.0279e-31 solar mass"""

C_SPEED = 299792458 * METER / SEC
"""speed of light in mpc/yr, about 9.7156e-15 mpc/yr"""
DAY = 86400.0 * SEC
"""1 day in yr, about 2.7379e-3 yr"""
WEEK = 7.0 * DAY
"""1 week in yr, about 1.9165e-2 yr"""

G_NEWTON = 6.6743e-11 * METER * METER * METER / (KG * SEC * SEC)
"""gravitational constant in mpc^3 / (solar_mass * yr^2), about 4.4985e-06 mpc^3 / (solar_mass * yr^2)"""

AU = 149597870700.0 * METER
"""1 AU in mpc, about 4.8481e-9 mpc"""
