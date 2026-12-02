"""MPI helpers with degenerate single-rank fallback.

Torch-free AND stdlib-only at
module import: mpi4py is imported lazily inside
``_get_comm()`` only when a launcher has actually requested size > 1.
Default ``import nucleicbert.coevolution._mpi`` on a plain python process
does NOT pull mpi4py — the torch-free login-node
surface is preserved even when mpi4py happens to be installed.

Canonical launcher env vars:
  OMPI_COMM_WORLD_SIZE   (OpenMPI)
  PMI_SIZE               (MPICH / Intel MPI / SLURM with PMI2)
  SLURM_NTASKS           (SLURM srun fallback)
The first one present wins; if none is set, we are running under plain
python and return size=1 without ever importing mpi4py.

Crash-loud on misconfig:
  - Launcher requests size>1 but mpi4py missing -> RuntimeError with
    "pip install -e '.[mpi]'" instructions.
  - Launcher env disagrees with COMM_WORLD.Get_size() -> RuntimeError
    naming both values (check_mpi_consistency).

Oversubscription warning:
  warn_if_oversubscribed() emits warnings.warn when
  OMP_NUM_THREADS * size > os.cpu_count(). Called once from rank 0
  by scripts/run_pipeline.py after MPI init.
"""
from __future__ import annotations

import os
import warnings
from typing import Any

__all__ = [
    "get_rank",
    "get_size",
    "is_root",
    "barrier",
    "scatter_families",
    "check_mpi_consistency",
    "warn_if_oversubscribed",
]

# Canonical launcher env-var list.
_LAUNCHER_SIZE_ENV_KEYS: tuple[str, ...] = (
    "OMPI_COMM_WORLD_SIZE",   # OpenMPI
    "PMI_SIZE",               # MPICH / Intel MPI / SLURM+PMI2
    "SLURM_NTASKS",           # SLURM srun fallback
)

# Memoised COMM object — populated by _get_comm() on first call that
# requires MPI. None means "not yet imported" OR "mpi4py not installed
# AND launcher said size==1" (same observable behaviour from a
# degenerate-fallback perspective).
_COMM: Any | None = None
_COMM_TRIED: bool = False


def _launcher_size() -> int | None:
    """Return the launcher-requested world size, or None if plain python.

    Checks ``_LAUNCHER_SIZE_ENV_KEYS`` in order; first hit wins. Does NOT
    import mpi4py under any circumstance.
    """
    for key in _LAUNCHER_SIZE_ENV_KEYS:
        raw = os.environ.get(key)
        if raw is not None:
            try:
                return int(raw)
            except ValueError:
                raise RuntimeError(
                    f"_mpi: env var {key}={raw!r} is not an integer"
                )
    return None


def _get_comm() -> Any | None:
    """Lazy-import mpi4py and return ``COMM_WORLD``. None when NOT needed.

    This is the SOLE function that imports mpi4py.
    All public helpers route through it.

    Semantics:
      - launcher env says size <= 1 (or no launcher env) -> return None
        without importing mpi4py (degenerate fallback).
      - launcher env says size > 1 AND mpi4py importable -> return the
        COMM_WORLD object and memoise.
      - launcher env says size > 1 AND mpi4py MISSING -> raise
        RuntimeError with install instructions (NOT silent fallback).
    """
    global _COMM, _COMM_TRIED
    if _COMM_TRIED:
        return _COMM
    lsize = _launcher_size()
    if lsize is None or lsize <= 1:
        _COMM_TRIED = True
        _COMM = None
        return None
    try:
        from mpi4py import MPI  # function-local: auto-inits MPI
    except ImportError as e:
        raise RuntimeError(
            f"Launcher requested MPI size={lsize} "
            f"(via one of {_LAUNCHER_SIZE_ENV_KEYS!r}) but mpi4py is "
            f"not installed. Run `pip install -e '.[mpi]'` to enable "
            f"multi-rank execution."
        ) from e
    _COMM = MPI.COMM_WORLD
    _COMM_TRIED = True
    return _COMM


def get_rank() -> int:
    """Return this rank's index (0 when mpi4py-less OR size==1)."""
    comm = _get_comm()
    if comm is None:
        return 0
    return int(comm.Get_rank())


def get_size() -> int:
    """Return the world size (1 when mpi4py-less OR plain python)."""
    comm = _get_comm()
    if comm is None:
        return 1
    return int(comm.Get_size())


def is_root() -> bool:
    """True on rank 0 (always True in degenerate fallback)."""
    return get_rank() == 0


def barrier() -> None:
    """Collective barrier. No-op when size==1 (degenerate fallback).

    Fail loudly: do NOT swallow MPI errors — let them propagate.
    """
    comm = _get_comm()
    if comm is None:
        return
    if int(comm.Get_size()) == 1:
        return
    comm.Barrier()


def scatter_families(entries: list[Any]) -> list[Any]:
    """Return this rank's round-robin slice of ``entries``.

    Uses Python slicing ``entries[rank::size]`` — pure map-only, no
    MPI communication. For rank=2, size=3, entries=[a,b,c,d,e,f,g]
    returns [c, f]. For size==1 returns entries unchanged.
    """
    rank = get_rank()
    size = get_size()
    return list(entries[rank::size])


def check_mpi_consistency() -> None:
    """Raise RuntimeError if the launcher's world-size hint disagrees
    with ``COMM_WORLD.Get_size()`` (crash loudly).

    Uses the canonical launcher env-var list. When size==1 (no launcher
    hint present), this is a no-op.
    """
    comm = _get_comm()
    if comm is None:
        return
    actual = int(comm.Get_size())
    hinted = _launcher_size()  # first-hit int or None
    if hinted is None:
        return
    if hinted != actual:
        raise RuntimeError(
            f"MPI misconfiguration: launcher hint={hinted} "
            f"(via {_LAUNCHER_SIZE_ENV_KEYS!r}) does not match "
            f"COMM_WORLD.Get_size()={actual}. "
            f"Check your mpiexec / srun launcher arguments."
        )


def warn_if_oversubscribed() -> None:
    """Warn when ``OMP_NUM_THREADS * size > os.cpu_count()``.

    Called once from rank 0 by ``scripts/run_pipeline.py`` after MPI init.
    Uses ``warnings.warn`` (NOT print) so callers can capture / filter.
    """
    omp_raw = os.environ.get("OMP_NUM_THREADS")
    if omp_raw is None:
        return
    try:
        omp = int(omp_raw)
    except ValueError:
        return  # malformed OMP value; not our job to validate
    size = get_size()
    cpu_count = os.cpu_count() or 1
    if omp * size > cpu_count:
        warnings.warn(
            f"MPI oversubscription: OMP_NUM_THREADS={omp} * "
            f"size={size} = {omp * size} exceeds os.cpu_count()="
            f"{cpu_count}. Reduce OMP_NUM_THREADS or ntasks.",
            stacklevel=2,
        )
