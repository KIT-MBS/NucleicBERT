"""TDD tests for CouplingScorer."""
import numpy as np

from nucleicbert.coevolution import CouplingScorer


def test_logprob_influence_shape(tiny_bert, tiny_tokenizer, synthetic_sequence):
    """compute_logprob_influence returns float32 ndarray of shape (L, L)."""
    scorer = CouplingScorer(tiny_bert, tiny_tokenizer, device='cpu', batch_size=8)
    M = scorer.compute_logprob_influence(synthetic_sequence)
    assert isinstance(M, np.ndarray)
    assert M.dtype == np.float32
    assert M.shape == (20, 20)


def test_logprob_influence_symmetry(tiny_bert, tiny_tokenizer, synthetic_sequence):
    """compute_logprob_influence matrix is symmetric."""
    M = CouplingScorer(tiny_bert, tiny_tokenizer, batch_size=8).compute_logprob_influence(synthetic_sequence)
    assert np.allclose(M, M.T, atol=1e-6)


def test_mutation_influence_shape(tiny_bert, tiny_tokenizer, synthetic_sequence):
    """compute_mutation_influence returns float32 ndarray of shape (L, L)."""
    M = CouplingScorer(tiny_bert, tiny_tokenizer, batch_size=8).compute_mutation_influence(synthetic_sequence)
    assert isinstance(M, np.ndarray) and M.dtype == np.float32 and M.shape == (20, 20)


def test_mutation_influence_symmetry(tiny_bert, tiny_tokenizer, synthetic_sequence):
    """compute_mutation_influence matrix is symmetric."""
    M = CouplingScorer(tiny_bert, tiny_tokenizer, batch_size=8).compute_mutation_influence(synthetic_sequence)
    assert np.allclose(M, M.T, atol=1e-6)


def test_jsd_coupling_shape(tiny_bert, tiny_tokenizer, synthetic_sequence):
    """compute_jsd_coupling returns float32 ndarray of shape (L, L), symmetric."""
    M = CouplingScorer(tiny_bert, tiny_tokenizer, batch_size=8).compute_jsd_coupling(synthetic_sequence)
    assert isinstance(M, np.ndarray) and M.dtype == np.float32 and M.shape == (20, 20)
    assert np.allclose(M, M.T, atol=1e-6)


def test_jsd_coupling_nonnegative(tiny_bert, tiny_tokenizer, synthetic_sequence):
    """compute_jsd_coupling values are non-negative (JSD >= 0)."""
    M = CouplingScorer(tiny_bert, tiny_tokenizer, batch_size=8).compute_jsd_coupling(synthetic_sequence)
    assert (M >= -1e-6).all(), f"min JSD value = {M.min()}"


def test_apc_shape(tiny_bert, tiny_tokenizer):
    """apply_apc is shape-preserving and non-mutating."""
    rng = np.random.default_rng(0)
    M = rng.standard_normal((20, 20)).astype(np.float32)
    scorer = CouplingScorer(tiny_bert, tiny_tokenizer)
    M_orig = M.copy()
    C = scorer.apply_apc(M)
    assert C.shape == M.shape
    assert C.dtype == np.float32
    assert np.array_equal(M, M_orig), "apply_apc must not mutate input"


def test_apc_property(tiny_bert, tiny_tokenizer):
    """apply_apc produces a matrix whose row-means, col-means, and global-mean are ~0."""
    rng = np.random.default_rng(1)
    R = rng.standard_normal((30, 30)).astype(np.float32)
    M = (R + R.T) / 2
    C = CouplingScorer(tiny_bert, tiny_tokenizer).apply_apc(M)
    assert np.abs(C.mean(axis=1)).max() < 1e-4, f"row-means not ~0: max={np.abs(C.mean(axis=1)).max()}"
    assert np.abs(C.mean(axis=0)).max() < 1e-4, f"col-means not ~0: max={np.abs(C.mean(axis=0)).max()}"
    assert abs(C.mean()) < 1e-4, f"global-mean not ~0: {C.mean()}"


def test_epistasis_shape(tiny_bert, tiny_tokenizer, synthetic_sequence):
    """compute_epistasis returns float32 ndarray of shape (L, L)."""
    scorer = CouplingScorer(tiny_bert, tiny_tokenizer, device='cpu', batch_size=8)
    M = scorer.compute_epistasis(synthetic_sequence)
    assert isinstance(M, np.ndarray)
    assert M.dtype == np.float32
    assert M.shape == (20, 20)


def test_epistasis_symmetry(tiny_bert, tiny_tokenizer, synthetic_sequence):
    """compute_epistasis matrix is symmetric within float32 tolerance."""
    M = CouplingScorer(tiny_bert, tiny_tokenizer, batch_size=8).compute_epistasis(synthetic_sequence)
    np.testing.assert_allclose(M, M.T, atol=1e-6)


def test_epistasis_diagonal_zero(tiny_bert, tiny_tokenizer, synthetic_sequence):
    """diagonal of compute_epistasis output is exactly zero."""
    M = CouplingScorer(tiny_bert, tiny_tokenizer, batch_size=8).compute_epistasis(synthetic_sequence)
    assert (np.diag(M) == 0.0).all(), f"diagonal not zero: {np.diag(M)}"


def test_epistasis_nonnegative(tiny_bert, tiny_tokenizer, synthetic_sequence):
    """all compute_epistasis values are non-negative (RMS aggregation >= 0)."""
    M = CouplingScorer(tiny_bert, tiny_tokenizer, batch_size=8).compute_epistasis(synthetic_sequence)
    assert (M >= 0.0).all(), f"min epistasis value = {M.min()}"


def test_epistasis_dtype(tiny_bert, tiny_tokenizer, synthetic_sequence):
    """compute_epistasis output dtype is float32."""
    M = CouplingScorer(tiny_bert, tiny_tokenizer, batch_size=8).compute_epistasis(synthetic_sequence)
    assert M.dtype == np.float32


# ---------------------------------------------------------------------------
# Cache-equivalence tests — precomputed intermediates must yield identical
# results to the no-kwarg path (cross-method caching for --method all).
# ---------------------------------------------------------------------------

def test_logprob_with_cached_baseline_matches(tiny_bert, tiny_tokenizer, synthetic_sequence):
    """compute_logprob_influence with cached baseline_logits must match the no-kwarg result exactly."""
    scorer = CouplingScorer(tiny_bert, tiny_tokenizer, batch_size=8)
    ids = scorer._preprocess(synthetic_sequence)
    baseline = scorer._baseline_logits(ids)
    M_ref = scorer.compute_logprob_influence(synthetic_sequence)
    M_cached = scorer.compute_logprob_influence(synthetic_sequence, baseline_logits=baseline)
    np.testing.assert_array_equal(M_ref, M_cached)


def test_jsd_with_cached_baseline_matches(tiny_bert, tiny_tokenizer, synthetic_sequence):
    """compute_jsd_coupling with cached baseline_logits must match the no-kwarg result exactly."""
    scorer = CouplingScorer(tiny_bert, tiny_tokenizer, batch_size=8)
    ids = scorer._preprocess(synthetic_sequence)
    baseline = scorer._baseline_logits(ids)
    M_ref = scorer.compute_jsd_coupling(synthetic_sequence)
    M_cached = scorer.compute_jsd_coupling(synthetic_sequence, baseline_logits=baseline)
    np.testing.assert_array_equal(M_ref, M_cached)


def test_mutation_with_cached_intermediates_matches(tiny_bert, tiny_tokenizer, synthetic_sequence):
    """compute_mutation_influence with cached baseline + substitution_logits must match the no-kwarg result exactly."""
    scorer = CouplingScorer(tiny_bert, tiny_tokenizer, batch_size=8)
    ids = scorer._preprocess(synthetic_sequence)
    baseline = scorer._baseline_logits(ids)
    subs = scorer._substitution_logits_all(ids)
    M_ref = scorer.compute_mutation_influence(synthetic_sequence)
    M_cached = scorer.compute_mutation_influence(
        synthetic_sequence, baseline_logits=baseline, substitution_logits=subs,
    )
    np.testing.assert_array_equal(M_ref, M_cached)


def test_epistasis_with_cached_intermediates_matches(tiny_bert, tiny_tokenizer, synthetic_sequence):
    """compute_epistasis with cached baseline + substitution_logits must match the no-kwarg result exactly."""
    scorer = CouplingScorer(tiny_bert, tiny_tokenizer, batch_size=8)
    ids = scorer._preprocess(synthetic_sequence)
    baseline = scorer._baseline_logits(ids)
    subs = scorer._substitution_logits_all(ids)
    M_ref = scorer.compute_epistasis(synthetic_sequence)
    M_cached = scorer.compute_epistasis(
        synthetic_sequence, baseline_logits=baseline, substitution_logits=subs,
    )
    np.testing.assert_array_equal(M_ref, M_cached)


def test_substitution_logits_all_keys(tiny_bert, tiny_tokenizer, synthetic_sequence):
    """_substitution_logits_all must produce one entry per (pos, alt) with alt != native."""
    scorer = CouplingScorer(tiny_bert, tiny_tokenizer, batch_size=8)
    ids = scorer._preprocess(synthetic_sequence)
    L = ids.shape[0]
    cache = scorer._substitution_logits_all(ids)
    expected_keys = {
        (pos, alt)
        for pos in range(L)
        for alt in scorer._nuke_ids
        if alt != ids[pos].item()
    }
    assert set(cache.keys()) == expected_keys
    for tensor in cache.values():
        assert tensor.shape[0] == L
