"""Tests for nucleicbert.coevolution._mpi.

Design properties under test:
  - MPI across families, BLAS within family
  - single-family runs degenerate gracefully
  - MPI orthogonal to the torch.multiprocessing.spawn MLM path
  - mpi4py optional -- rank=0/size=1 fallback when absent or
    MPI.Is_initialized() False
  - crash-loudly on MPI misconfig (env size disagrees with Get_size)
  - helper discriminator is ``Get_size()==1``, NOT ``Is_initialized()``
  - mpi4py is imported lazily; oversubscription emits a warning
"""
from __future__ import annotations

import importlib
import os
import sys
from unittest import mock

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _mock_comm(rank: int, size: int):
    """Build a mock MPI.COMM_WORLD-like object with Get_rank / Get_size."""
    comm = mock.MagicMock()
    comm.Get_rank.return_value = rank
    comm.Get_size.return_value = size
    return comm


def _reload_mpi():
    """Reload nucleicbert.coevolution._mpi after mutating sys.modules or env."""
    from nucleicbert.coevolution import _mpi
    importlib.reload(_mpi)
    return _mpi


def _clear_launcher_env(monkeypatch):
    """Clear MPI launcher env vars so the lazy _get_comm stays in degenerate path."""
    for key in (
        "OMPI_COMM_WORLD_SIZE",
        "OMPI_COMM_WORLD_RANK",
        "PMI_SIZE",
        "PMI_RANK",
        "SLURM_NTASKS",
        "SLURM_PROCID",
    ):
        monkeypatch.delenv(key, raising=False)


# ---------------------------------------------------------------------------
# 1. Degenerate fallback
# ---------------------------------------------------------------------------
def test_degenerate_fallback_when_mpi4py_missing(monkeypatch):
    """when mpi4py import fails, helpers return rank=0/size=1."""
    monkeypatch.setitem(sys.modules, "mpi4py", None)
    _clear_launcher_env(monkeypatch)
    _mpi = _reload_mpi()
    assert _mpi.get_rank() == 0
    assert _mpi.get_size() == 1
    assert _mpi.is_root() is True
    _mpi.barrier()  # must be a no-op, must not raise


def test_degenerate_fallback_when_size_is_one(monkeypatch):
    """Plain python -> Get_size==1 -> degenerate."""
    _clear_launcher_env(monkeypatch)
    _mpi = _reload_mpi()
    assert _mpi.get_size() == 1
    assert _mpi.is_root() is True


# ---------------------------------------------------------------------------
# 2. scatter_families round-robin
# ---------------------------------------------------------------------------
def test_scatter_families_round_robin_rank0(monkeypatch):
    """entries[rank::size] with size=3, rank=0 -> [a, d, g]."""
    _clear_launcher_env(monkeypatch)
    _mpi = _reload_mpi()
    monkeypatch.setattr(_mpi, "_COMM", _mock_comm(rank=0, size=3), raising=False)
    monkeypatch.setattr(_mpi, "_COMM_TRIED", True, raising=False)
    assert _mpi.scatter_families(["a", "b", "c", "d", "e", "f", "g"]) == ["a", "d", "g"]


def test_scatter_families_round_robin_rank1(monkeypatch):
    """entries[rank::size] with size=3, rank=1 -> [b, e]."""
    _clear_launcher_env(monkeypatch)
    _mpi = _reload_mpi()
    monkeypatch.setattr(_mpi, "_COMM", _mock_comm(rank=1, size=3), raising=False)
    monkeypatch.setattr(_mpi, "_COMM_TRIED", True, raising=False)
    assert _mpi.scatter_families(["a", "b", "c", "d", "e", "f", "g"]) == ["b", "e"]


def test_scatter_families_round_robin_rank2(monkeypatch):
    """entries[rank::size] with size=3, rank=2 -> [c, f]."""
    _clear_launcher_env(monkeypatch)
    _mpi = _reload_mpi()
    monkeypatch.setattr(_mpi, "_COMM", _mock_comm(rank=2, size=3), raising=False)
    monkeypatch.setattr(_mpi, "_COMM_TRIED", True, raising=False)
    assert _mpi.scatter_families(["a", "b", "c", "d", "e", "f", "g"]) == ["c", "f"]


def test_scatter_families_empty_rank(monkeypatch):
    """Rank 3 of size 4 with 3 entries gets []."""
    _clear_launcher_env(monkeypatch)
    _mpi = _reload_mpi()
    monkeypatch.setattr(_mpi, "_COMM", _mock_comm(rank=3, size=4), raising=False)
    monkeypatch.setattr(_mpi, "_COMM_TRIED", True, raising=False)
    assert _mpi.scatter_families(["a", "b", "c"]) == []


def test_scatter_families_size_one(monkeypatch):
    """Degenerate: size==1 -> scatter returns the full list unchanged."""
    _clear_launcher_env(monkeypatch)
    _mpi = _reload_mpi()
    assert _mpi.get_size() == 1
    assert _mpi.scatter_families(["a", "b", "c"]) == ["a", "b", "c"]


# ---------------------------------------------------------------------------
# 3. barrier() semantics
# ---------------------------------------------------------------------------
def test_barrier_noop_when_size_one(monkeypatch):
    """size==1 -> barrier is a no-op; the mock COMM.Barrier must not be touched."""
    _clear_launcher_env(monkeypatch)
    _mpi = _reload_mpi()
    comm = _mock_comm(rank=0, size=1)
    monkeypatch.setattr(_mpi, "_COMM", comm, raising=False)
    monkeypatch.setattr(_mpi, "_COMM_TRIED", True, raising=False)
    _mpi.barrier()
    assert comm.Barrier.call_count == 0


def test_barrier_calls_comm_when_size_gt_one(monkeypatch):
    """size>1 -> barrier delegates to COMM.Barrier exactly once."""
    _clear_launcher_env(monkeypatch)
    _mpi = _reload_mpi()
    comm = _mock_comm(rank=0, size=2)
    monkeypatch.setattr(_mpi, "_COMM", comm, raising=False)
    monkeypatch.setattr(_mpi, "_COMM_TRIED", True, raising=False)
    _mpi.barrier()
    assert comm.Barrier.call_count == 1


# ---------------------------------------------------------------------------
# 4. Discriminator semantics
# ---------------------------------------------------------------------------
def test_discriminator_is_get_size_not_is_initialized(monkeypatch):
    """Get_size()==1 is the degenerate trigger, not Is_initialized.

    Even if an MPI run happens to report Is_initialized()==True and Get_size()==1
    (single-rank mpiexec), the helper must treat the run as degenerate.
    """
    _clear_launcher_env(monkeypatch)
    _mpi = _reload_mpi()
    comm = _mock_comm(rank=0, size=1)
    monkeypatch.setattr(_mpi, "_COMM", comm, raising=False)
    monkeypatch.setattr(_mpi, "_COMM_TRIED", True, raising=False)
    assert _mpi.get_size() == 1
    assert _mpi.is_root() is True


# ---------------------------------------------------------------------------
# 5. MPI misconfig crash
# ---------------------------------------------------------------------------
def test_mpi_size_env_mismatch_raises(monkeypatch):
    """if OMPI_COMM_WORLD_SIZE disagrees with Get_size() -> RuntimeError naming both."""
    _clear_launcher_env(monkeypatch)
    _mpi = _reload_mpi()
    comm = _mock_comm(rank=0, size=2)
    monkeypatch.setattr(_mpi, "_COMM", comm, raising=False)
    monkeypatch.setattr(_mpi, "_COMM_TRIED", True, raising=False)
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "4")
    with pytest.raises(RuntimeError, match=r"(?s)4.*2|2.*4"):
        _mpi.check_mpi_consistency()


# ---------------------------------------------------------------------------
# 6. Lazy-import invariant + canonical launcher-env list
# ---------------------------------------------------------------------------
def test_no_mpi4py_import_on_default_path(monkeypatch):
    """mpi4py MUST NOT be imported on a plain-python
    process where no launcher env var is set — even if mpi4py is
    actually installed on the system."""
    # Clear launcher env vars (fixture may have them).
    for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "SLURM_NTASKS"):
        monkeypatch.delenv(key, raising=False)
    # Force a clean mpi4py re-import so the module-level caches reset. Note
    # we intentionally do NOT delitem 'nucleicbert.coevolution._mpi' from
    # sys.modules here — that would leave a stale package attribute on
    # nucleicbert.coevolution after the test ends (monkeypatch restores the
    # sys.modules entry but not the parent package's submodule attribute),
    # which poisoned later tests (test_vis_size_gt1_crashes). importlib.reload
    # alone re-executes the module's top-level code in place, resetting
    # _COMM / _COMM_TRIED without changing module identity.
    monkeypatch.delitem(sys.modules, "mpi4py", raising=False)
    monkeypatch.delitem(sys.modules, "mpi4py.MPI", raising=False)
    import nucleicbert.coevolution._mpi as m
    importlib.reload(m)
    assert m.get_size() == 1
    assert "mpi4py" not in sys.modules, (
        "mpi4py must not be imported when no "
        "launcher env var is set. Current sys.modules entries: "
        f"{[n for n in sys.modules if 'mpi' in n]}"
    )


def test_launcher_env_no_mpi4py_raises(monkeypatch):
    """Launcher says size>1 but mpi4py missing -> RuntimeError."""
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "2")
    monkeypatch.delenv("PMI_SIZE", raising=False)
    monkeypatch.delenv("SLURM_NTASKS", raising=False)
    # Poison sys.modules so `import mpi4py` inside _get_comm() raises.
    monkeypatch.setitem(sys.modules, "mpi4py", None)
    monkeypatch.delitem(sys.modules, "nucleicbert.coevolution._mpi",
                        raising=False)
    import nucleicbert.coevolution._mpi as m
    importlib.reload(m)
    with pytest.raises(RuntimeError, match=r"mpi4py.*install.*\[mpi\]"):
        m.get_size()


def test_warn_if_oversubscribed_emits(monkeypatch):
    """Warn when OMP*size > cpu_count."""
    import nucleicbert.coevolution._mpi as m
    monkeypatch.setenv("OMP_NUM_THREADS", "16")
    monkeypatch.setattr("os.cpu_count", lambda: 4)
    monkeypatch.setattr(m, "get_size", lambda: 2)
    with pytest.warns(UserWarning, match="oversubscription"):
        m.warn_if_oversubscribed()


def test_warn_if_oversubscribed_silent_when_balanced(monkeypatch):
    """No warning when OMP*size <= cpu_count."""
    import warnings as _w
    import nucleicbert.coevolution._mpi as m
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setattr("os.cpu_count", lambda: 8)
    monkeypatch.setattr(m, "get_size", lambda: 2)
    with _w.catch_warnings():
        _w.simplefilter("error")
        m.warn_if_oversubscribed()  # must not raise


def test_pmi_size_launcher_env_recognised(monkeypatch):
    """Canonical launcher-env list includes PMI_SIZE."""
    monkeypatch.delenv("OMPI_COMM_WORLD_SIZE", raising=False)
    monkeypatch.setenv("PMI_SIZE", "3")
    monkeypatch.delenv("SLURM_NTASKS", raising=False)
    monkeypatch.delitem(sys.modules, "nucleicbert.coevolution._mpi",
                        raising=False)
    import nucleicbert.coevolution._mpi as m
    importlib.reload(m)
    assert m._launcher_size() == 3


def test_slurm_ntasks_launcher_env_recognised(monkeypatch):
    """Canonical launcher-env list includes SLURM_NTASKS."""
    monkeypatch.delenv("OMPI_COMM_WORLD_SIZE", raising=False)
    monkeypatch.delenv("PMI_SIZE", raising=False)
    monkeypatch.setenv("SLURM_NTASKS", "5")
    monkeypatch.delitem(sys.modules, "nucleicbert.coevolution._mpi",
                        raising=False)
    import nucleicbert.coevolution._mpi as m
    importlib.reload(m)
    assert m._launcher_size() == 5
