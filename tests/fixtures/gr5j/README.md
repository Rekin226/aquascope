# AquaScope #311 — independent GR5J reference

From this directory, run `Rscript generate.R` with R and CRAN airGR 1.7.9.
The generator uses the public `RunModel_GR5J` API, not AquaScope, and writes
`airgr-gr5j-1.7.9.csv`.

The synthetic input is a 64-day UTC run with ten wet days and a dry recession.
Parameters start from the reference manual example, but X5 is set to 0.60 to
ensure the test covers positive and negative exchange. The control sets only
X2 to zero. Production/routing start at 30%/50%; warm-up is disabled and
the GR5J hydrograph state (UH2 in airGR) starts empty.

Use Qsim for daily comparison and Prod, Rout, Exch, and AExch for diagnosis.
A match does not by itself establish calibration or fit to real catchments.

- airGR 1.7.9 from the [CRAN source archive](https://cran.r-project.org/src/contrib/airGR_1.7.9.tar.gz), SHA-256 `7af0d1858a116f7525f2615c392acbd2d91baa6d8df3ba2d667bb2ddb3d8b082`.
- R 4.5.3, Linux x86_64, isolated conda-forge environment.
- 128 data rows; consecutive runs are byte-identical, SHA-256 `71645b7ff109f079a26ae575be55427675a7dee86533bd54b42e145c4fb77a60`; date alignment and both exchange cases verified.
- [airGR GR5J reference manual](https://cran.r-project.org/web/packages/airGR/refman/airGR.html).
- AquaScope parity test: `tests/test_models/test_gr5j.py` compares all 128 case-days of discharge, production/routing storage and exchange against this fixture. An absolute tolerance of 1e-6 allows small implementation-level differences in the numerical unit hydrograph.
