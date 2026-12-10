### Numerics functions

This folder contains numerical integrate codes; both orbital and light propagation

**in this folder; use G=c=M=1 natural units**

- *trans.py* trans Parameters(Harmonic cartesian coord) to initial condition(Schwarz spherical coord) and essential parameters(a0,b0...), trans output Schw coord($t$,$r$, $\theta$, $\phi$) to Harmonic IJK coord (t,X,Y,Z)
- *sph_orbit_motion.py* sph case, orbit integrator on the orbit plane
  - introduce epsilon, remove a1, b1
  - deviatiion about 1e-8 compare to old code; same with romer delay precision
  - integration span use proper time in M
- *axis_orbit_motion* axisymmetric case, in full 4-d spacetime
