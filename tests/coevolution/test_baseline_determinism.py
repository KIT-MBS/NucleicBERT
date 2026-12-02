"""Baseline determinism across OMP_NUM_THREADS + torch-free regression stubs.

MSABaselines must be reproducible across BLAS thread counts.
MI takes the strict branch (``np.array_equal`` on the raw float32 bytes);
DCA takes the relaxed branch (``np.allclose(rtol=1e-7, atol=1e-12)``) because
``np.linalg.inv`` is not bit-reproducible.

Plus torch-free regression stubs:
  - baselines_cache: must not pull torch at import
  - _mpi: must not pull torch at import
  - _mpi: must not pull mpi4py at module import either
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


_PROBE = Path(__file__).parent / "_blas_det_probe.py"


def _run_probe(omp_threads: int, kind: str) -> bytes:
    """Run the BLAS determinism probe with a forced thread count."""
    env = {
        **os.environ,
        "OMP_NUM_THREADS": str(omp_threads),
        "OPENBLAS_NUM_THREADS": str(omp_threads),
        "MKL_NUM_THREADS": str(omp_threads),
    }
    r = subprocess.run(
        [sys.executable, str(_PROBE), kind],
        env=env, capture_output=True, check=True, timeout=60,
    )
    return r.stdout


def test_mi_bitequal_across_threads():
    """MI branch: byte-equal across OMP_NUM_THREADS in {1, 8}."""
    out1 = _run_probe(1, "mi")
    out8 = _run_probe(8, "mi")
    assert out1 == out8, (
        "MI must be bit-reproducible across OMP_NUM_THREADS -- "
        f"lengths {len(out1)} vs {len(out8)}"
    )


def test_dca_allclose_across_threads():
    """DCA branch: allclose (rtol=1e-7, atol=1e-12) across thread counts.

    #! np.linalg.inv in the DCA path is NOT bit-reproducible across thread
    #! counts. Empirical drift on numpy 2.2.6 / OpenBLAS 0.3.29 is below
    #! abs~1.3e-12, rel~7.4e-8.
    """
    out1 = _run_probe(1, "dca")
    out8 = _run_probe(8, "dca")
    a1 = np.frombuffer(out1, dtype=np.float32)
    a8 = np.frombuffer(out8, dtype=np.float32)
    assert a1.shape == a8.shape, (
        f"probe returned different sizes: {a1.shape} vs {a8.shape}"
    )
    assert np.allclose(a1, a8, rtol=1e-7, atol=1e-12), (
        "DCA values drifted beyond the allclose tolerance"
    )


def test_baseline_cache_torch_free():
    """Invariant: importing baselines_cache must not pull torch."""
    r = subprocess.run(
        [sys.executable, "-c",
         "import sys; import nucleicbert.coevolution.baselines_cache; "
         "assert 'torch' not in sys.modules, 'torch leaked via baselines_cache'"],
        capture_output=True, timeout=30,
    )
    assert r.returncode == 0, r.stderr.decode()


def test_mpi_module_torch_free():
    """Invariant: importing _mpi must not pull torch."""
    r = subprocess.run(
        [sys.executable, "-c",
         "import sys; import nucleicbert.coevolution._mpi; "
         "assert 'torch' not in sys.modules, 'torch leaked via _mpi'"],
        capture_output=True, timeout=30,
    )
    assert r.returncode == 0, r.stderr.decode()


def test_mpi_module_stdlib_only_at_import():
    """_mpi MUST NOT import mpi4py at module load.

    Even when mpi4py is installed, ``import nucleicbert.coevolution._mpi``
    on a plain python process (no launcher env vars) must leave ``mpi4py``
    absent from ``sys.modules``. _mpi must use lazy ``_get_comm`` --
    no module-top ``from mpi4py import MPI``.
    """
    # Filter launcher env vars so the lazy _get_comm() path stays in degenerate mode.
    filtered_env = {
        k: v for k, v in os.environ.items()
        if k not in ("OMPI_COMM_WORLD_SIZE", "OMPI_COMM_WORLD_RANK",
                     "PMI_SIZE", "PMI_RANK",
                     "SLURM_NTASKS", "SLURM_PROCID")
    }
    r = subprocess.run(
        [sys.executable, "-c",
         "import sys; import nucleicbert.coevolution._mpi as m; "
         "m.get_size(); "
         "assert 'mpi4py' not in sys.modules, "
         "'mpi4py leaked at import'"],
        env=filtered_env, capture_output=True, timeout=30,
    )
    assert r.returncode == 0, r.stderr.decode()
