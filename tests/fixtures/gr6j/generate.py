"""Generate independent GR6J traces with airGR's unmodified Fortran core.

Requires NumPy, a C-compatible Fortran compiler (gfortran), and network access
to the pinned CRAN mirror sources. Does not import AquaScope. Run here with:
    python generate.py
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = "https://raw.githubusercontent.com/cran/airGR/1.7.9/src/"
SOURCES = {
    "frun_GR6J.f90": "bd64bf72b411cdda22e7093a52c4667d6f6ad288770f16fb19868411d8d8c153",
    "utils_D.f90": "3e8b94eff22def207cf61ba8efab59537ba659ec334b7fc2b4fa83eadcde1167",
}


def main() -> None:
    """Compile the reference and write deterministic per-day CSV results."""
    import csv

    compiler = shutil.which("gfortran")
    if compiler is None:
        raise RuntimeError("Install gfortran to generate the independent reference")
    forcing_path = ROOT.parent / "gr5j" / "forcing.csv"
    with forcing_path.open(newline="", encoding="utf-8") as handle:
        forcing = list(csv.DictReader(handle))
    p = np.array([float(row["precip_mm_day"]) for row in forcing], dtype=np.float64)
    e = np.array([float(row["pet_mm_day"]) for row in forcing], dtype=np.float64)
    cases = {
        "exchange_gain_and_loss": (245.918, 1.027, 90.017, 2.198, 0.6, 4.5),
        "exchange_off": (245.918, 0, 90.017, 2.198, 0.6, 4.5),
        "strong_loss": (200, 100, 80, 2, 1, 0.1),
        "fast_exponential_store": (245.918, 0, 90.017, 2.198, 0.6, 0.01),
    }
    output = []
    with tempfile.TemporaryDirectory(prefix="airgr-gr6j-") as build:
        build_path = Path(build)
        for filename, expected in SOURCES.items():
            data = urllib.request.urlopen(BASE + filename, timeout=45).read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise RuntimeError(f"Source checksum mismatch: {filename}")
            (build_path / filename).write_bytes(data)
        library_name = "gr6j.dll" if sys.platform == "win32" else "gr6j.so"
        library_path = build_path / library_name
        subprocess.run(
            [
                compiler,
                "-shared",
                "-fPIC",
                "-O2",
                "-o",
                str(library_path),
                *(str(build_path / name) for name in SOURCES),
            ],
            check=True,
        )
        # On Windows the gfortran runtime DLLs reside beside the compiler.
        dll_directory = None
        if sys.platform == "win32":
            dll_directory = os.add_dll_directory(str(Path(compiler).resolve().parent))
        library = ctypes.CDLL(str(library_path))
        run = library.frun_gr6j_
        pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
        integer = ctypes.POINTER(ctypes.c_int)
        run.argtypes = [
            integer,
            pointer,
            pointer,
            integer,
            pointer,
            integer,
            pointer,
            integer,
            np.ctypeslib.ndpointer(dtype=np.int32),
            pointer,
            pointer,
        ]
        run.restype = None
        for name, values in cases.items():
            params = np.array(values, dtype=np.float64)
            initial = np.zeros(67, dtype=np.float64)
            initial[:3] = (0.3 * values[0], 0.5 * values[2], 0)
            trace = np.zeros((len(p), 20), dtype=np.float64, order="F")
            final = np.zeros_like(initial)
            indices = np.arange(1, 21, dtype=np.int32)
            lengths = [ctypes.c_int(v) for v in (len(p), 6, 67, 20)]
            run(
                ctypes.byref(lengths[0]),
                p,
                e,
                ctypes.byref(lengths[1]),
                params,
                ctypes.byref(lengths[2]),
                initial,
                ctypes.byref(lengths[3]),
                indices,
                trace,
                final,
            )
            if not np.isfinite(trace).all() or (trace[:, 19] < 0).any():
                raise RuntimeError(f"Invalid reference output for {name}")
            for row, state in zip(forcing, trace):
                output.append(
                    [
                        name,
                        row["date"],
                        row["precip_mm_day"],
                        row["pet_mm_day"],
                        *values,
                        state[19],
                        state[2],
                        state[10],
                        state[17],
                        state[11],
                        state[14],
                        state[5],
                        state[8],
                        state[9],
                        state[15],
                        state[16],
                        state[18],
                    ]
                )
        # Release the library before Windows removes the temporary directory.
        if sys.platform == "win32":
            import _ctypes

            _ctypes.FreeLibrary(library._handle)
            if dll_directory is not None:
                dll_directory.close()
        del run, library
    columns = [
        "case",
        "date",
        "precip_mm_day",
        "pet_mm_day",
        "X1",
        "X2",
        "X3",
        "X4",
        "X5",
        "X6",
        "Qsim_mm_day",
        "Prod_mm",
        "Rout_mm",
        "Exp_mm",
        "Exch_mm_day",
        "AExch_mm_day",
        "AE_mm_day",
        "Q9_mm_day",
        "Q1_mm_day",
        "QR_mm_day",
        "QRExp_mm_day",
        "QD_mm_day",
    ]
    with (ROOT / "airgr-gr6j-1.7.9.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(output)
    print(f"Wrote {len(output)} independent case-days")


if __name__ == "__main__":
    main()
