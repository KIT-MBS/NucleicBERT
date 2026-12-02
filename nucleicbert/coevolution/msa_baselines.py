"""MSABaselines — MSA-derived coupling matrices (MI and mean-field DCA).

Implements mutual information with pseudocount + APC correction
and mean-field DCA via matrix inversion. Pure NumPy — no torch
dependency. Reads aligned FASTA via stdlib parser.

#! All sequences in the input FASTA must be the same length (aligned FASTA);
#! constructor raises ValueError otherwise.
#! U and T are mapped to the same alphabet index (3) — RNA and DNA inputs
#! are treated equivalently for frequency counting.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from nucleicbert.coevolution.apc import apply_apc
from nucleicbert.coevolution.fasta_utils import parse_aligned_fasta

# Internal alphabet for frequency counting. Both U (RNA) and T (DNA) map to
# index 3 — MSA frequency statistics are alphabet-agnostic for U/T.
ALPHABET: dict[str, int] = {'A': 0, 'C': 1, 'G': 2, 'U': 3, 'T': 3, '-': 4}
ALPHABET_SIZE: int = 5  # A, C, G, U/T, gap (fifth_state default)
VALID_GAP_STRATEGIES: tuple[str, ...] = ('fifth_state', 'filter')

_TIKHONOV_REG: float = 0.01   # conventional mfDCA default (Morcos et al. 2011)
_MI_EPS: float = 1e-12        # float64 underflow floor for log stability


def _encode_msa(seqs: list[str]) -> np.ndarray:
    """Encode list of equal-length uppercase sequences as a [N, L] int8 array.

    Unknown characters (not in ALPHABET) raise KeyError — fail loud.
    Both U and T map to index 3.
    """
    N = len(seqs)
    L = len(seqs[0])
    msa = np.zeros((N, L), dtype=np.int8)  # [N, L]
    for n, seq in enumerate(seqs):
        for pos, ch in enumerate(seq):
            msa[n, pos] = ALPHABET[ch]
    return msa


def _compute_weights(msa: np.ndarray, threshold: float) -> np.ndarray:
    """Sequence reweighting per Morcos et al. 2011.

    weights[i] = 1 / |{j : hamming_similarity(seq_i, seq_j) >= threshold}|
    where the count includes self (so weights[i] is at most 1.0).

    Args:
        msa: [N, L] int8 array of encoded sequences.
        threshold: similarity threshold in [0, 1] (e.g. 0.8 per default).
    Returns:
        [N] float64 array of weights.
    """
    block_size = 64
    n_rows = int(msa.shape[0])
    neighbors = np.empty(n_rows, dtype=np.int64)

    for start in range(0, n_rows, block_size):
        stop = min(start + block_size, n_rows)
        block = msa[start:stop]                                # [B, L]
        similarity = (block[:, None, :] == msa[None, :, :]).mean(axis=-1)  # [B, N]
        neighbors[start:stop] = (similarity >= threshold).sum(axis=1)
    return 1.0 / neighbors.astype(np.float64)              # [N]


class MSABaselines:
    """MSA-derived coupling baselines (mutual information and mean-field DCA).

    Pure NumPy — no model checkpoint required. Constructor parses the FASTA
    file, encodes the alignment, and computes per-sequence reweighting weights;
    these are stored on the instance and reused by both `compute_mi()` and
    `compute_pseudo_dca()`.

    Args:
        fasta_path: Path or str to an aligned FASTA file. All sequences must
            have equal length; ValueError is raised otherwise.
        pseudocount: Pseudocount strength for frequency regularization
            (default 0.5; standard mfDCA value).
        gap_strategy: 'fifth_state' (gaps counted as a 5th symbol, default)
            or 'filter' (high-gap columns removed before frequency counting,
            then zero-filled in output to preserve L×L shape).
        reweight_threshold: Sequence-identity threshold for reweighting
            (default 0.8; Hamming similarity on encoded alignment).

    Public methods:
        compute_mi: L×L MI matrix with pseudocount + APC correction.
        compute_pseudo_dca: L×L mean-field DCA coupling matrix.
    """

    def __init__(
        self,
        fasta_path,
        pseudocount: float = 0.5,
        gap_strategy: str = 'fifth_state',
        reweight_threshold: float = 0.8,
        gap_filter_threshold: float = 0.5,
        *,
        baselines_cache: Path | str | None = None,
    ) -> None:
        if gap_strategy not in VALID_GAP_STRATEGIES:
            raise ValueError(
                f"gap_strategy must be one of {VALID_GAP_STRATEGIES}, got {gap_strategy!r}"
            )
        self.fasta_path = Path(fasta_path)
        self.pseudocount = float(pseudocount)
        self.gap_strategy = gap_strategy
        self.reweight_threshold = float(reweight_threshold)
        self.gap_filter_threshold = float(gap_filter_threshold)

        # Cache hook (read at entry, write at exit).
        # Import placed function-locally so the module is still importable without
        # pulling the cache module at module-import time (eager tier already
        # places baselines_cache next to msa_baselines in __init__.py).
        from nucleicbert.coevolution import baselines_cache as _bcache

        self._cache_path: Path | None = (
            Path(baselines_cache) if baselines_cache is not None else None
        )

        # Initialize the final-matrix memos unconditionally so every exit path
        # from __init__ has them defined. A populated memo (non-None) on
        # compute_mi / compute_pseudo_dca triggers the cache-hit short-circuit.
        self._mi_cache: np.ndarray | None = None
        self._dca_cache: np.ndarray | None = None

        if self._cache_path is not None:
            header = _bcache.compute_key(
                self.fasta_path,
                pseudocount=self.pseudocount,
                gap_strategy=self.gap_strategy,
                reweight_threshold=self.reweight_threshold,
                gap_filter_threshold=self.gap_filter_threshold,
            )
            self._header: dict | None = header
            # load() returns None on missing file, raises ValueError on mismatch.
            loaded = _bcache.load(self._cache_path, expected_header=header)
            if loaded is not None:
                self._restore_from_cache(loaded)
                return  # skip all compute — pure cache hit.
        else:
            self._header = None

        seqs = parse_aligned_fasta(self.fasta_path)      # raises ValueError on unequal lengths
        self._N: int = len(seqs)
        msa_full = _encode_msa(seqs)                     # [N, L_full] int8
        self._orig_L: int = int(msa_full.shape[1])
        self._keep_columns = np.ones(self._orig_L, dtype=bool)
        if self.gap_strategy == 'filter':
            gap_frac = (msa_full == ALPHABET['-']).mean(axis=0)  # [L_full]
            self._keep_columns = gap_frac < self.gap_filter_threshold
            if not np.any(self._keep_columns):
                raise ValueError(
                    "gap_strategy='filter' removed all columns; "
                    f"gap_filter_threshold={self.gap_filter_threshold}"
                )
            self._msa = msa_full[:, self._keep_columns]
        else:
            self._msa = msa_full
        self._L: int = int(self._msa.shape[1])
        self._weights: np.ndarray = _compute_weights(    # [N] float64
            self._msa, self.reweight_threshold,
        )
        self._M_eff: float = float(self._weights.sum())
        self._f_i_cache: np.ndarray | None = None
        self._f_ij_cache: np.ndarray | None = None

        if self._cache_path is not None:
            # Eagerly populate f_i / f_ij only when we intend to WRITE the
            # cache (otherwise default MSABaselines(fasta) behavior would drift).
            self._single_site_freqs()
            self._pair_freqs()

            # Eagerly compute final matrices so the cache-hit common case is a
            # pure file read. The assignments populate
            # _mi_cache and _dca_cache AFTER the right-hand compute_mi /
            # compute_pseudo_dca returns; inside those calls _mi_cache /
            # _dca_cache are still None so the short-circuit branch is not
            # taken on this first write-side compute.
            self._mi_cache = self.compute_mi()
            self._dca_cache = self.compute_pseudo_dca()

            _bcache.save(
                self._cache_path,
                self._serialize_arrays(),
                self._header,
            )

    def _restore_full_shape(self, matrix: np.ndarray) -> np.ndarray:
        """Restore a compact active-alignment matrix to the original aligned shape."""
        M = np.asarray(matrix, dtype=np.float32)
        if self._L == self._orig_L:
            return M.astype(np.float32, copy=False)

        full = np.zeros((self._orig_L, self._orig_L), dtype=np.float32)
        keep_idx = np.flatnonzero(self._keep_columns)
        full[np.ix_(keep_idx, keep_idx)] = M
        return full

    def _single_site_freqs(self) -> np.ndarray:
        """Weighted single-site frequencies f_i(a). Returns [L, A] float64.

        Each row sums to 1.0 (within float tolerance). Uses self._weights
        (per-sequence reweighting) normalized by self._M_eff. Cached on the
        instance for reuse across compute_mi / compute_pseudo_dca.
        """
        if self._f_i_cache is not None:
            return self._f_i_cache
        A = ALPHABET_SIZE
        onehot = np.eye(A, dtype=np.float64)[self._msa]       # [N, L, A]
        f_i = np.einsum('n,nia->ia', self._weights, onehot)   # [L, A]
        f_i /= self._M_eff
        self._f_i_cache = f_i
        return f_i

    def _pair_freqs(self) -> np.ndarray:
        """Weighted pair frequencies f_ij(a, b). Returns [L, L, A, A] float64.

        For each (i, j) the [A, A] block sums to 1.0 (within float tolerance).
        Diagonal blocks (i == j) are also computed (used by mfDCA later).
        Cached on the instance for reuse across compute_mi / compute_pseudo_dca.
        """
        if self._f_ij_cache is not None:
            return self._f_ij_cache
        A = ALPHABET_SIZE
        onehot = np.eye(A, dtype=np.float64)[self._msa]                   # [N, L, A]
        f_ij = np.einsum('n,nia,njb->ijab', self._weights, onehot, onehot)
        f_ij /= self._M_eff
        self._f_ij_cache = f_ij
        return f_ij

    def _regularize_single(self, f_i: np.ndarray) -> np.ndarray:
        """Apply Dirichlet pseudocount shrinkage to single-site frequencies.

        lambda = pseudocount / (M_eff + pseudocount)
        f_i_reg(a) = (1 - lambda) * f_i(a) + lambda / A
        """
        A = ALPHABET_SIZE
        lam = self.pseudocount / (self._M_eff + self.pseudocount)
        return (1.0 - lam) * f_i + lam / A

    def _regularize_pair(self, f_ij: np.ndarray) -> np.ndarray:
        """Apply Dirichlet pseudocount shrinkage to pair frequencies.

        lambda = pseudocount / (M_eff + pseudocount)
        f_ij_reg(a, b) = (1 - lambda) * f_ij(a, b) + lambda / A^2
        """
        A = ALPHABET_SIZE
        lam = self.pseudocount / (self._M_eff + self.pseudocount)
        return (1.0 - lam) * f_ij + lam / (A * A)

    def _connected_correlations(
        self,
        f_i_reg: np.ndarray,
        f_ij_reg: np.ndarray,
    ) -> np.ndarray:
        """Connected correlation tensor C_ij(a, b) = f_ij(a, b) - f_i(a) * f_j(b).

        Args:
            f_i_reg:  [L, A] regularized single-site frequencies.
            f_ij_reg: [L, L, A, A] regularized pair frequencies.
        Returns:
            [L, L, A, A] float64 connected correlations.
        """
        outer = f_i_reg[:, None, :, None] * f_i_reg[None, :, None, :]  # [L, L, A, A]
        return f_ij_reg - outer

    def _frobenius_couplings(self, J_full: np.ndarray) -> np.ndarray:
        """Extract per-(i, j) Frobenius-norm coupling strengths from the inverted matrix.

        Args:
            J_full: [L*(A-1), L*(A-1)] float64 — the inverted (and Tikhonov-
                regularized) connected-correlation matrix in gauge-fixed form
                (last alphabet symbol dropped).
        Returns:
            [L, L] float32 matrix of Frobenius norms ||J_ij||_F. Non-negative.
        """
        L = self._L
        A1 = ALPHABET_SIZE - 1                              # gauge-fixed dimension
        J_blk = J_full.reshape(L, A1, L, A1)                # axes: (i, a, j, b)
        return np.sqrt((J_blk ** 2).sum(axis=(1, 3))).astype(np.float32)  # [L, L]

    def compute_mi(self) -> np.ndarray:
        """Mutual information matrix with pseudocount + APC correction.

        Cache-hit path: when ``_mi_cache`` is populated
        (either from ``_restore_from_cache`` on a cache-hit construction or
        from the eager write-side precompute at the end of ``__init__``),
        return ``_mi_cache.copy()`` to preserve the existing "fresh array per
        call" contract. Callers that mutate the returned matrix do not
        corrupt the cached copy.

        Pipeline:
          1. Build weighted single-site f_i and pair f_ij frequencies.
          2. Apply pseudocount regularization: lambda = pc / (M_eff + pc),
             f_reg = (1 - lambda) * f + lambda / A (or A^2 for pairs).
          3. MI[i, j] = sum_{a,b} f_ij_reg(a,b) * log(f_ij_reg(a,b) / (f_i_reg(a) * f_j_reg(b))).
          4. Apply Average Product Correction (apc.apply_apc).
          5. Zero the diagonal (MI[i,i] is self-information, not coupling).
          6. If gap_strategy='filter', zero-fill removed rows/columns back to the
             original aligned L × L output shape.

        #! Result is symmetric by construction (MI is symmetric in (i, j) when
        #! computed from the same frequency matrices for both arguments).
        #! Pre-APC entries are non-negative (MI is mathematically >= 0); post-APC
        #! entries can be slightly negative due to background subtraction.

        Returns:
            [L_aligned, L_aligned] float32 ndarray, symmetric, diagonal zero,
            APC-corrected. In gap_strategy='filter' mode, removed rows/columns
            are zero-filled.
        """
        if self._mi_cache is not None:
            return self._mi_cache.copy()
        # Step 1: weighted frequencies
        f_i = self._single_site_freqs()                    # [L, A]
        f_ij = self._pair_freqs()                          # [L, L, A, A]

        # Step 2: pseudocount regularization
        f_i_reg = self._regularize_single(f_i)             # [L, A]
        f_ij_reg = self._regularize_pair(f_ij)             # [L, L, A, A]

        # Step 3: MI via the standard formula.
        # f_i_reg[i, a] * f_j_reg[j, b] expanded via broadcasting to [L, L, A, A].
        outer = f_i_reg[:, None, :, None] * f_i_reg[None, :, None, :]  # [L, L, A, A]

        # Numerical safety: skip the log entirely where the joint freq underflows.
        # f_ij_reg is mathematically > 0 (lambda/A^2 floor) but float64 underflow
        # is still possible for extreme inputs.
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = f_ij_reg / (outer + _MI_EPS)           # [L, L, A, A]
            log_ratio = np.where(
                f_ij_reg > _MI_EPS,
                np.log(ratio + _MI_EPS),
                0.0,
            )                                              # [L, L, A, A]
        mi_terms = f_ij_reg * log_ratio                    # [L, L, A, A]
        MI = mi_terms.sum(axis=(-2, -1)).astype(np.float32)  # [L, L]

        # Step 4: APC correction on the active alignment.
        MI = apply_apc(MI)

        # Step 5: zero diagonal after APC so the public contract holds.
        np.fill_diagonal(MI, 0.0)

        # Step 6: restore the original aligned output shape for filter mode.
        return self._restore_full_shape(MI)

    def compute_pseudo_dca(self) -> np.ndarray:
        """Mean-field DCA coupling matrix (Morcos et al. 2011).

        Cache-hit path: when ``_dca_cache`` is populated
        (either from ``_restore_from_cache`` on a cache-hit construction or
        from the eager write-side precompute at the end of ``__init__``),
        return ``_dca_cache.copy()`` — avoids the expensive ``np.linalg.inv``
        on repeated calls and preserves the "fresh array per call" contract.

        Pipeline:
          1. Build regularized single-site f_i_reg and pair f_ij_reg frequencies
             (reuses the MI frequency helpers).
          2. Connected correlations C_ij(a, b) = f_ij(a, b) - f_i(a) * f_j(b).
          3. Gauge fix: drop the last alphabet symbol — keep only the first A-1
             states. Reshape to [L*(A-1), L*(A-1)].
          4. Tikhonov-regularized inversion: J_full = inv(C + lambda_reg * I).
          5. Frobenius norm per (i, j) block: ||J_ij||_F → [L, L] float32.
          6. Zero diagonal.

        #! No APC correction is applied here.
        #! The Frobenius norm is itself a coupling-strength metric; users who want
        #! APC on top can call `apply_apc(baselines.compute_pseudo_dca())`.
        #! Tikhonov lambda_reg = 0.01 is the conventional mfDCA default and
        #! ensures the correlation matrix is well-conditioned for inversion.

        Returns:
            [L_aligned, L_aligned] float32 ndarray, symmetric, non-negative,
            diagonal zero. In gap_strategy='filter' mode, removed rows/columns
            are zero-filled.
        """
        if self._dca_cache is not None:
            return self._dca_cache.copy()
        # Step 1: regularized frequencies (reuse the MI frequency helpers).
        f_i = self._single_site_freqs()                     # [L, A]
        f_ij = self._pair_freqs()                           # [L, L, A, A]
        f_i_reg = self._regularize_single(f_i)              # [L, A]
        f_ij_reg = self._regularize_pair(f_ij)              # [L, L, A, A]

        # Step 2: connected correlations.
        C = self._connected_correlations(f_i_reg, f_ij_reg)  # [L, L, A, A]

        # Step 3: gauge fix — drop the last alphabet symbol as the reference state.
        L = self._L
        A1 = ALPHABET_SIZE - 1                              # gauge-fixed dimension
        C_sub = C[:, :, :A1, :A1]                           # [L, L, A-1, A-1]
        # Reshape into a 2D matrix: rows = (i, a), cols = (j, b), with the natural
        # ordering pos*A1 + state. transpose(0, 2, 1, 3) interleaves position and
        # state correctly so consecutive A1 rows belong to the same position.
        C_mat = C_sub.transpose(0, 2, 1, 3).reshape(L * A1, L * A1)  # [L*(A-1), L*(A-1)]

        # Step 4: Tikhonov regularization + inversion. Always add lambda_reg * I
        # before inverting (never inv without regularization).
        J_full = np.linalg.inv(C_mat + _TIKHONOV_REG * np.eye(L * A1))  # [L*(A-1), L*(A-1)]

        # Step 5: Frobenius-norm per (i, j) block.
        J_mat = self._frobenius_couplings(J_full)           # [L, L] float32

        # Step 6: zero the diagonal (self-coupling has no biological meaning here).
        np.fill_diagonal(J_mat, 0.0)
        return self._restore_full_shape(J_mat)

    def _serialize_arrays(self) -> dict[str, np.ndarray]:
        """Return the 11 cache tensors (both intermediate and final tiers).

        ``_keep_columns`` stays ``bool`` (not
        ``int64``); ``_N`` is included so the round-trip preserves the
        post-filter sequence count.

        Required by ``baselines_cache.save`` call at end of ``__init__``.
        Only meaningful to call when
        ``_mi_cache``/``_dca_cache`` are populated (cache-write branch).
        """
        if self._f_i_cache is None or self._f_ij_cache is None:
            raise RuntimeError(
                "_serialize_arrays requires _f_i_cache and _f_ij_cache populated; "
                "call _single_site_freqs() and _pair_freqs() first."
            )
        if self._mi_cache is None or self._dca_cache is None:
            raise RuntimeError(
                "_serialize_arrays requires _mi_cache and _dca_cache populated; "
                "call compute_mi() and compute_pseudo_dca() first."
            )
        return {
            "_weights": self._weights.astype(np.float64, copy=False),
            "_f_i": self._f_i_cache,
            "_f_ij": self._f_ij_cache,
            "_M_eff": np.float64(self._M_eff),
            # Preserve bool dtype — do NOT cast to int64.
            "_keep_columns": np.asarray(self._keep_columns, dtype=np.bool_),
            "_msa": self._msa.astype(np.int8, copy=False),
            "_L": np.int64(self._L),
            "_orig_L": np.int64(self._orig_L),
            "_N": np.int64(self._N),
            "mi_matrix": self._mi_cache.astype(np.float32, copy=False),
            "dca_matrix": self._dca_cache.astype(np.float32, copy=False),
        }

    def _restore_from_cache(self, arrays: dict[str, np.ndarray]) -> None:
        """Restore all MSABaselines attributes from a cache-hit arrays dict.

        ``_N`` is restored; ``_keep_columns`` dtype
        is preserved as ``np.bool_`` (defensive cast back to bool after
        ``np.load`` round-trip).
        """
        self._weights = np.asarray(arrays["_weights"], dtype=np.float64)
        self._f_i_cache = np.asarray(arrays["_f_i"], dtype=np.float64)
        self._f_ij_cache = np.asarray(arrays["_f_ij"], dtype=np.float64)
        self._M_eff = float(arrays["_M_eff"])
        # Force dtype back to bool_ so downstream
        # callers (and the original fancy-indexing paths in this class) see
        # the identical dtype to the fresh-compute path.
        kc = np.asarray(arrays["_keep_columns"], dtype=np.bool_)
        assert kc.dtype == np.bool_, (
            f"_keep_columns must round-trip as bool; got {kc.dtype}"
        )
        self._keep_columns = kc
        self._msa = np.asarray(arrays["_msa"], dtype=np.int8)
        self._L = int(arrays["_L"])
        self._orig_L = int(arrays["_orig_L"])
        self._N = int(arrays["_N"])
        self._mi_cache = np.asarray(arrays["mi_matrix"], dtype=np.float32)
        self._dca_cache = np.asarray(arrays["dca_matrix"], dtype=np.float32)
