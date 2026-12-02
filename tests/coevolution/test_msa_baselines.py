"""TDD tests for MSABaselines (MI, mean-field DCA, FASTA parsing)."""
import numpy as np
import pytest

from nucleicbert.coevolution import MSABaselines
from nucleicbert.coevolution.msa_baselines import (
    ALPHABET_SIZE,
    _compute_weights,
)


def test_mi_shape(synthetic_msa_fasta):
    """compute_mi returns a 30x30 float32 ndarray (matches fixture L=30)."""
    baselines = MSABaselines(synthetic_msa_fasta)
    M = baselines.compute_mi()
    assert isinstance(M, np.ndarray)
    assert M.dtype == np.float32
    assert M.shape == (30, 30)


def test_mi_symmetry(synthetic_msa_fasta):
    """compute_mi is symmetric (MI(i,j) == MI(j,i))."""
    M = MSABaselines(synthetic_msa_fasta).compute_mi()
    assert np.allclose(M, M.T, atol=1e-6)


def test_mi_nonnegative(synthetic_msa_fasta):
    """APC-corrected MI values are not pathologically negative.

    Note: APC subtraction produces negative values in the corrected matrix
    whenever an entry is below the row/col-mean product divided by global mean.
    With a small fixture (N=10 sequences), sampling variance in MI is large
    (~(A^2-1)/(2*N) nats per position pair), so the APC correction can shift
    entries by up to ~0.7 nats. The tolerance -1.0 guards against implementation
    errors (e.g. non-symmetric frequency matrices, sign-error in formula) while
    accepting the expected range for small-N fixtures.

    The strict MI >= 0 guarantee applies BEFORE APC. Post-APC, the meaningful
    invariant is that values are not catastrophically negative (no large outliers
    caused by numerical errors such as log(negative) or overflow).
    """
    M = MSABaselines(synthetic_msa_fasta).compute_mi()
    # With N=10 random sequences, APC shifts entries by up to ~0.7 nats.
    # Tolerance -1.0 catches catastrophic failures while accepting small-N noise.
    assert (M >= -1.0).all(), f"Catastrophically negative MI value (possible formula bug): {M.min()}"


def test_mi_apc_applied(synthetic_msa_fasta):
    """APC correction was applied — corrected matrix has near-zero row/col/global means."""
    M = MSABaselines(synthetic_msa_fasta).compute_mi()
    # APC enforces row-means, col-means, and global mean ≈ 0 on symmetric input.
    # The diagonal is zeroed AFTER APC inside compute_mi, so the row/col-mean
    # property is approximate (the diagonal zeroing perturbs it slightly).
    # Use a loose tolerance that still distinguishes APC-applied from raw MI.
    assert abs(M.mean()) < 3e-2, f"global mean not near zero (APC not applied?): {M.mean()}"


def test_mi_diagonal_zero_after_apc(synthetic_msa_fasta):
    """MI regression: diagonal is zeroed after APC, not before it."""
    M = MSABaselines(synthetic_msa_fasta).compute_mi()
    np.testing.assert_allclose(np.diag(M), 0.0, atol=1e-7)


def test_dca_shape(synthetic_msa_fasta):
    """compute_pseudo_dca returns a 30x30 float32 ndarray."""
    baselines = MSABaselines(synthetic_msa_fasta)
    J = baselines.compute_pseudo_dca()
    assert isinstance(J, np.ndarray)
    assert J.dtype == np.float32
    assert J.shape == (30, 30)


def test_dca_symmetry(synthetic_msa_fasta):
    """compute_pseudo_dca is symmetric."""
    J = MSABaselines(synthetic_msa_fasta).compute_pseudo_dca()
    assert np.allclose(J, J.T, atol=1e-5)


def test_dca_nonnegative(synthetic_msa_fasta):
    """Frobenius-norm coupling strengths are non-negative."""
    J = MSABaselines(synthetic_msa_fasta).compute_pseudo_dca()
    assert (J >= 0.0).all(), f"Frobenius norm produced negative value: {J.min()}"


def test_fasta_unequal_length_raises(tmp_path):
    """ValueError raised when input FASTA has sequences of different lengths."""
    bad = tmp_path / "uneven.fasta"
    bad.write_text(">a\nACGU\n>b\nACGUACGU\n")
    with pytest.raises(ValueError, match="different lengths"):
        MSABaselines(bad)


def test_empty_fasta_raises(tmp_path):
    """ValueError raised when input FASTA contains no sequences."""
    empty = tmp_path / "empty.fasta"
    empty.write_text("")
    with pytest.raises(ValueError, match="no sequences"):
        MSABaselines(empty)


def test_compute_weights_blocked_matches_reference_vectorization():
    """Row-blocked reweighting must match the original full-pairwise result exactly."""
    rng = np.random.default_rng(0)
    msa = rng.integers(0, 5, size=(70, 12), dtype=np.int8)
    msa[1] = msa[0]
    msa[2] = msa[0]
    msa[65] = msa[64]
    msa[66] = msa[64]
    threshold = 0.75

    matches = msa[:, None, :] == msa[None, :, :]
    similarity = matches.mean(axis=-1)
    expected = 1.0 / (similarity >= threshold).sum(axis=1).astype(np.float64)

    actual = _compute_weights(msa, threshold)

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)


def _write_random_msa_fasta(tmp_path, n_seqs: int, seq_len: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    alphabet = "ACGU"
    fasta = tmp_path / "rand.fasta"
    with fasta.open("w") as f:
        for i in range(n_seqs):
            seq = "".join(alphabet[c] for c in rng.integers(0, 4, size=seq_len))
            f.write(f">seq{i}\n{seq}\n")
    return fasta


def test_pair_freqs_vectorized_matches_loop_reference(tmp_path):
    """_pair_freqs vectorized form must match the original triple-loop reference."""
    fasta = _write_random_msa_fasta(tmp_path, n_seqs=8, seq_len=12, seed=0)
    b = MSABaselines(fasta)

    L = b._L
    A = ALPHABET_SIZE
    expected = np.zeros((L, L, A, A), dtype=np.float64)
    for n in range(b._N):
        w = float(b._weights[n])
        seq = b._msa[n]
        for i in range(L):
            a = int(seq[i])
            for j in range(L):
                bb = int(seq[j])
                expected[i, j, a, bb] += w
    expected /= b._M_eff

    actual = b._pair_freqs()
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


def test_single_site_freqs_vectorized_matches_loop_reference(tmp_path):
    """_single_site_freqs vectorized form must match a loop-based reference."""
    fasta = _write_random_msa_fasta(tmp_path, n_seqs=8, seq_len=12, seed=1)
    b = MSABaselines(fasta)

    L = b._L
    A = ALPHABET_SIZE
    expected = np.zeros((L, A), dtype=np.float64)
    for n in range(b._N):
        w = float(b._weights[n])
        np.add.at(expected, (np.arange(L), b._msa[n]), w)
    expected /= b._M_eff

    actual = b._single_site_freqs()
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


def test_frobenius_couplings_vectorized_matches_norm_reference(tmp_path):
    """_frobenius_couplings reshape form must match per-block np.linalg.norm(..., 'fro')."""
    fasta = _write_random_msa_fasta(tmp_path, n_seqs=8, seq_len=12, seed=2)
    b = MSABaselines(fasta)

    L = b._L
    A1 = ALPHABET_SIZE - 1
    rng = np.random.default_rng(123)
    J_full = rng.standard_normal((L * A1, L * A1))

    expected = np.zeros((L, L), dtype=np.float32)
    for i in range(L):
        for j in range(L):
            block = J_full[i * A1:(i + 1) * A1, j * A1:(j + 1) * A1]
            expected[i, j] = float(np.linalg.norm(block, 'fro'))

    actual = b._frobenius_couplings(J_full)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-6)


def test_caching_reuses_f_ij_across_mi_and_dca(tmp_path, monkeypatch):
    """compute_mi then compute_pseudo_dca should compute f_ij exactly once."""
    fasta = _write_random_msa_fasta(tmp_path, n_seqs=8, seq_len=12, seed=3)
    b = MSABaselines(fasta)

    original_pair = MSABaselines._pair_freqs
    pair_calls = {"n": 0}

    def counting_pair(self):
        pair_calls["n"] += 1
        return original_pair(self)

    original_single = MSABaselines._single_site_freqs
    single_calls = {"n": 0}

    def counting_single(self):
        single_calls["n"] += 1
        return original_single(self)

    monkeypatch.setattr(MSABaselines, "_pair_freqs", counting_pair)
    monkeypatch.setattr(MSABaselines, "_single_site_freqs", counting_single)

    b.compute_mi()
    assert b._f_ij_cache is not None
    assert b._f_i_cache is not None
    cached_ij_id = id(b._f_ij_cache)
    cached_i_id = id(b._f_i_cache)

    b.compute_pseudo_dca()

    # Caches reused (same object identity), not recomputed.
    assert id(b._f_ij_cache) == cached_ij_id
    assert id(b._f_i_cache) == cached_i_id
    # Each method is called twice (once per public method), but actual
    # computation runs only on the first call — the cache short-circuits.
    assert pair_calls["n"] == 2
    assert single_calls["n"] == 2


def test_gap_filter_mode_restores_full_shape_and_zero_fills_removed_columns(
    gapped_msa_fasta,
):
    """gap_strategy='filter' should remove high-gap columns for scoring but restore LxL output."""
    baselines = MSABaselines(
        gapped_msa_fasta,
        gap_strategy="filter",
        gap_filter_threshold=0.3,
    )
    removed = [0, 3, 4, 8, 9]

    for matrix in (baselines.compute_mi(), baselines.compute_pseudo_dca()):
        assert matrix.shape == (10, 10)
        for idx in removed:
            np.testing.assert_allclose(matrix[idx, :], 0.0, atol=1e-7)
            np.testing.assert_allclose(matrix[:, idx], 0.0, atol=1e-7)


# ---------------------------------------------------------------------------
# baselines_cache hook tests.
#
# Covers both intermediate + final tiers in the cache file, the
# baselines_cache kwarg on MSABaselines, mismatched header crashing with
# ValueError, compute_mi/compute_pseudo_dca cache-hit short-circuit,
# default (no-cache) path unchanged, and _N round-trip + bool
# _keep_columns dtype.
# ---------------------------------------------------------------------------
def _write_fasta(path, seqs: list[str]) -> None:
    """Write an aligned FASTA (all seqs must be equal length)."""
    with open(path, "w") as f:
        for i, s in enumerate(seqs):
            f.write(f">seq{i}\n{s}\n")


def test_baselines_cache_miss_creates_file(tmp_path):
    """a cache-miss construction writes a .npz with all 11 tensors + _meta."""
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU-A", "ACGG-A", "ACGU-C", "ACGC-A"])
    cache = tmp_path / "baselines.npz"
    assert not cache.exists()

    _ = MSABaselines(fasta, baselines_cache=cache)

    assert cache.exists(), "cache file must be created on cache miss"
    with np.load(cache, allow_pickle=False) as z:
        names = set(z.files)
    expected = {
        "_weights", "_f_i", "_f_ij", "_M_eff", "_keep_columns",
        "_msa", "_L", "_orig_L", "_N",
        "mi_matrix", "dca_matrix",
        "_meta",
    }
    assert expected.issubset(names), (
        f"cache file missing tensors; got {sorted(names)}, expected {sorted(expected)}"
    )


def test_baselines_cache_hit_skips_compute(tmp_path, monkeypatch):
    """Cache-hit __init__ must NOT call _compute_weights / _pair_freqs."""
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU-A", "ACGG-A", "ACGU-C", "ACGC-A"])
    cache = tmp_path / "baselines.npz"

    # Populate cache.
    _ = MSABaselines(fasta, baselines_cache=cache)
    assert cache.exists()

    # Spy on _pair_freqs; second construction should not call it at all.
    import nucleicbert.coevolution.msa_baselines as mb

    call_count = {"pair": 0, "single": 0}
    original_pair = mb.MSABaselines._pair_freqs
    original_single = mb.MSABaselines._single_site_freqs

    def counting_pair(self):
        call_count["pair"] += 1
        return original_pair(self)

    def counting_single(self):
        call_count["single"] += 1
        return original_single(self)

    monkeypatch.setattr(mb.MSABaselines, "_pair_freqs", counting_pair)
    monkeypatch.setattr(mb.MSABaselines, "_single_site_freqs", counting_single)

    cached = MSABaselines(fasta, baselines_cache=cache)

    assert call_count["pair"] == 0, (
        "cache hit must NOT call _pair_freqs during __init__; "
        f"got {call_count['pair']} calls"
    )
    assert call_count["single"] == 0, (
        "cache hit must NOT call _single_site_freqs during __init__; "
        f"got {call_count['single']} calls"
    )
    # And the restored instance has populated memos.
    assert cached._mi_cache is not None
    assert cached._dca_cache is not None


def test_baselines_cache_hit_short_circuits_compute_mi(tmp_path, monkeypatch):
    """compute_mi() on a cache-hit instance must return
    the cached array directly, NOT recompute from _f_i / _f_ij."""
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU-A", "ACGG-A", "ACGU-C", "ACGC-A"])
    cache = tmp_path / "baselines.npz"
    fresh = MSABaselines(fasta, baselines_cache=cache)  # miss -> write
    mi_ref = fresh.compute_mi()

    # Cache hit — second construction.
    cached = MSABaselines(fasta, baselines_cache=cache)

    # Any attempt to recompute via the lazy frequency path should trip.
    def _boom(self, *a, **kw):
        raise AssertionError(
            "compute_mi on cache hit MUST NOT call _pair_freqs / _single_site_freqs"
        )

    monkeypatch.setattr(type(cached), "_pair_freqs", _boom)
    monkeypatch.setattr(type(cached), "_single_site_freqs", _boom)

    got = cached.compute_mi()
    assert np.array_equal(got, mi_ref), (
        "cache-hit compute_mi must return bit-identical cached copy"
    )
    # Fresh-array-per-call contract: caller mutation must not corrupt cache.
    got[0, 0] = 42.0
    again = cached.compute_mi()
    assert again[0, 0] != 42.0


def test_baselines_cache_hit_short_circuits_compute_pseudo_dca(
    tmp_path, monkeypatch,
):
    """compute_pseudo_dca() on cache hit must not recompute."""
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU-A", "ACGG-A", "ACGU-C", "ACGC-A"])
    cache = tmp_path / "baselines.npz"
    fresh = MSABaselines(fasta, baselines_cache=cache)
    dca_ref = fresh.compute_pseudo_dca()

    cached = MSABaselines(fasta, baselines_cache=cache)

    def _boom(self, *a, **kw):
        raise AssertionError(
            "compute_pseudo_dca on cache hit MUST NOT call _pair_freqs / "
            "_single_site_freqs"
        )

    monkeypatch.setattr(type(cached), "_pair_freqs", _boom)
    monkeypatch.setattr(type(cached), "_single_site_freqs", _boom)

    got = cached.compute_pseudo_dca()
    # DCA involves np.linalg.inv so use allclose rather than array_equal.
    assert np.allclose(got, dca_ref, rtol=1e-7, atol=1e-12)


def test_baselines_cache_mi_determinism(tmp_path):
    """MI from cached path == MI from fresh path (bit-equal)."""
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU-A", "ACGG-A", "ACGU-C", "ACGC-A"])
    cache = tmp_path / "baselines.npz"

    fresh = MSABaselines(fasta, baselines_cache=cache)
    mi_fresh = fresh.compute_mi()

    cached = MSABaselines(fasta, baselines_cache=cache)  # hit
    mi_cached = cached.compute_mi()

    assert np.array_equal(mi_fresh, mi_cached), (
        "MI across fresh-compute and cached-read paths must be bit-identical"
    )


def test_baselines_cache_dca_determinism(tmp_path):
    """DCA from cached path ~= DCA from fresh path (allclose)."""
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU-A", "ACGG-A", "ACGU-C", "ACGC-A"])
    cache = tmp_path / "baselines.npz"

    fresh = MSABaselines(fasta, baselines_cache=cache)
    dca_fresh = fresh.compute_pseudo_dca()

    cached = MSABaselines(fasta, baselines_cache=cache)
    dca_cached = cached.compute_pseudo_dca()

    assert np.allclose(dca_fresh, dca_cached, rtol=1e-7, atol=1e-12)


def test_baselines_cache_mismatch_raises_from_init(tmp_path):
    """a cache file with a mismatched header must crash ValueError naming
    both cached and requested values. No silent recompute."""
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU-A", "ACGG-A", "ACGU-C", "ACGC-A"])
    cache = tmp_path / "baselines.npz"
    # Save with pseudocount=0.5 (default).
    _ = MSABaselines(fasta, baselines_cache=cache, pseudocount=0.5)

    # Re-instantiate with mismatched pseudocount — must raise naming both.
    with pytest.raises(ValueError) as excinfo:
        MSABaselines(fasta, baselines_cache=cache, pseudocount=0.7)

    msg = str(excinfo.value)
    assert "0.5" in msg, f"error must name cached value 0.5; got {msg!r}"
    assert "0.7" in msg, f"error must name requested value 0.7; got {msg!r}"


def test_baselines_cache_preserves_N_attr(tmp_path):
    """_N must round-trip through cache."""
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU-A", "ACGG-A", "ACGU-C", "ACGC-A"])
    cache = tmp_path / "baselines.npz"

    fresh = MSABaselines(fasta, baselines_cache=cache)
    cached = MSABaselines(fasta, baselines_cache=cache)  # hit

    assert hasattr(cached, "_N"), "cached instance must expose _N attribute"
    assert cached._N == fresh._N, (
        f"_N mismatch after cache round-trip: fresh={fresh._N} cached={cached._N}"
    )


def test_baselines_cache_preserves_keep_columns_bool_dtype(tmp_path):
    """_keep_columns dtype must stay bool, not int64."""
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU-A", "ACGG-A", "ACGU-C", "ACGC-A"])
    cache = tmp_path / "baselines.npz"
    _ = MSABaselines(fasta, baselines_cache=cache)
    cached = MSABaselines(fasta, baselines_cache=cache)  # hit

    assert np.issubdtype(cached._keep_columns.dtype, np.bool_), (
        f"_keep_columns must be bool after cache round-trip; "
        f"got {cached._keep_columns.dtype}"
    )


def test_baselines_cache_default_path_unchanged(tmp_path, monkeypatch):
    """Default MSABaselines(fasta) (no baselines_cache)
    MUST NOT eagerly precompute: _pair_freqs is called lazily only when compute_mi /
    compute_pseudo_dca is invoked."""
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU-A", "ACGG-A", "ACGU-C", "ACGC-A"])

    import nucleicbert.coevolution.msa_baselines as mb

    call_count = {"n": 0}
    original = mb.MSABaselines._pair_freqs

    def _spy(self):
        call_count["n"] += 1
        return original(self)

    monkeypatch.setattr(mb.MSABaselines, "_pair_freqs", _spy)

    # Construct WITHOUT the baselines_cache kwarg — should NOT eagerly
    # call _pair_freqs.
    inst = MSABaselines(fasta)  # no baselines_cache kwarg
    assert call_count["n"] == 0, (
        "Default MSABaselines path must NOT eagerly call _pair_freqs"
        "; got {} calls".format(call_count["n"])
    )

    # Lazy populate still works on demand.
    _ = inst.compute_mi()
    assert call_count["n"] >= 1, (
        "compute_mi must invoke _pair_freqs once on the default (non-cache) path"
    )
