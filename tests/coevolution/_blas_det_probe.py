"""BLAS-determinism probe script.

Invoked as a subprocess by ``tests/coevolution/test_baseline_determinism.py``
under different ``OMP_NUM_THREADS`` values. Builds a reproducible synthetic
MSA, constructs ``MSABaselines``, computes either ``compute_mi()`` or
``compute_pseudo_dca()`` based on argv[1], and writes the raw float32 bytes
of the result to stdout.

Usage:
  OMP_NUM_THREADS=1 python tests/coevolution/_blas_det_probe.py mi > out1.bin
  OMP_NUM_THREADS=8 python tests/coevolution/_blas_det_probe.py mi > out8.bin
  cmp out1.bin out8.bin   # byte-equal for MI

Notes:
  np.linalg.inv in DCA is NOT bit-reproducible across thread
    counts -- DCA path uses np.allclose(rtol=1e-7, atol=1e-12) not cmp.
  MI branch uses np.array_equal / cmp; DCA uses np.allclose.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np


def _write_synthetic_msa(path: Path) -> None:
    """Write a deterministic aligned FASTA. Shape: 32 seqs x 40 cols, alphabet ACGU-."""
    rng = np.random.default_rng(42)
    alphabet = np.array(list("ACGU-"))
    n_seqs, seq_len = 32, 40
    matrix = alphabet[rng.integers(0, 5, size=(n_seqs, seq_len))]
    with path.open("w") as f:
        for i, row in enumerate(matrix):
            f.write(f">seq{i}\n{''.join(row)}\n")


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in ("mi", "dca"):
        print("usage: _blas_det_probe.py {mi|dca}", file=sys.stderr)
        return 2
    kind = sys.argv[1]

    # Local import so the CLI errors surface cleanly even if imports fail.
    from nucleicbert.coevolution.msa_baselines import MSABaselines

    with tempfile.TemporaryDirectory() as td:
        fasta = Path(td) / "msa.fa"
        _write_synthetic_msa(fasta)
        baselines = MSABaselines(fasta)
        if kind == "mi":
            m = baselines.compute_mi()
        else:
            m = baselines.compute_pseudo_dca()
    sys.stdout.buffer.write(np.asarray(m, dtype=np.float32).tobytes())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
