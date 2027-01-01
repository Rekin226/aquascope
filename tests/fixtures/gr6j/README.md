# Independent GR6J reference

Run `python generate.py` from this directory with NumPy and gfortran installed.
The generator downloads and checksums the unmodified Fortran core of CRAN
airGR 1.7.9, compiles it in a temporary directory, and calls `frun_gr6j` directly.
It does not import AquaScope or require R. The call uses the same 67-element
initial-state layout and output indices as airGR's `RunModel_GR6J` R wrapper.

The input is the synthetic 64-day forcing in `../gr5j/forcing.csv`. All runs
start with production/routing stores at 30%/50% of capacity, an exponential
store of zero, and empty unit hydrographs. There is no implicit warm-up.
The four cases cover both exchange signs, exchange disabled, strong losses,
and rapid exponential-store depletion, including both signs of the numerical
exponential branches at 7 and the clamps at 33.

`airgr-gr6j-1.7.9.csv` contains 256 case-days. Tests compare Qsim, Prod, Rout,
Exp, Exch, and AExch at an absolute tolerance of 1e-6. In the reference core,
the 0.9/0.4 split constants are single-precision literals promoted to doubles;
AquaScope uses double-precision constants. This accounts for small trace
differences. The largest observed absolute error across these fixtures is
8.35e-7. AExch includes all three branches; Exp can be negative.

The reference was generated twice with byte-identical results using Windows
x86-64, GNU Fortran 14.2.0 and NumPy 1.26.4. CSV SHA-256:
`ef28a5127f7d435aa163a612b5fc480f3a616249bf5c8ed931d0d20c0f373a19`.
The generator pins source SHA-256 values:

- `frun_GR6J.f90`: `bd64bf72b411cdda22e7093a52c4667d6f6ad288770f16fb19868411d8d8c153`
- `utils_D.f90`: `3e8b94eff22def207cf61ba8efab59537ba659ec334b7fc2b4fa83eadcde1167`

This establishes numerical agreement for the tested parameter sets, rather
than skill on observed catchments. Calibration and CLI/Analyst selection are
separate work. In particular, airGR's core has fixed 20/40-day hydrograph
arrays; AquaScope uses the existing complete, dynamically sized GR4J
hydrographs, so X4 > 20 is outside this parity check.

Sources:

- [airGR 1.7.9 GR6J core](https://github.com/cran/airGR/blob/1.7.9/src/frun_GR6J.f90)
- [airGR 1.7.9 daily hydrographs](https://github.com/cran/airGR/blob/1.7.9/src/utils_D.f90)
- [airGR 1.7.9 R wrapper](https://github.com/cran/airGR/blob/1.7.9/R/RunModel_GR6J.R)
- Pushpalatha et al. (2011), [A downward structural sensitivity analysis of hydrological models to improve low-flow simulation](https://doi.org/10.1016/j.jhydrol.2011.09.034).
