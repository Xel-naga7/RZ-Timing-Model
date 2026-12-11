### Numerics functions

This folder contains numerical integrate codes; both orbital and light propagation

**in this folder; use G=c=M=1 natural units**

- *trans.py* trans Parameters(Harmonic cartesian coord) to initial condition(Schwarz spherical coord) and essential parameters(a0,b0...), trans output Schw coord($t$,$r$, $\theta$, $\phi$) to Harmonic IJK coord (t,X,Y,Z)
- *sph_orbit_motion.py* sph case, orbit integrator on the orbit plane
  - introduce epsilon, remove a1, b1
  - deviatiion about 1e-8 compare to old code; same with romer delay precision
  - integration span use proper time in M
- *axis_orbit_motion* axisymmetric case, in full 4-d spacetime

## Null-geodesic light propagation

- `sph_light_jit_full_para_finite_observer.py` integrates spherical null
  geodesics and accumulates the retarded delay to a finite observer sphere.
- `axis_light_jit_full_para.py` integrates axisymmetric RZ null geodesics and
  accumulates the flat-path-subtracted delay.
- `shooting.py` solves the ray initial direction and affine endpoint needed to
  reach the observer.
- `sph_orbit_motion_3d_jit_full_para.py` and `trans_3d.py` provide the full
  three-dimensional spherical orbit and coordinate-transform bridge used by
  the numerical timing wrappers.

The corresponding timing wrappers and validation commands are documented in
`../models/` and `../validation/README.md`.
