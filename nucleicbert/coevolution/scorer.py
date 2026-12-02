"""CouplingScorer — MLM-derived pairwise coupling scores.

Implements log-prob influence, mutation influence,
JS-divergence coupling, and APC correction.

#! All scoring methods apply U→T substitution before tokenization,
#! matching the DNA-style alphabet the BERT model was trained on.
"""
from __future__ import annotations

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast

from nucleicbert.models.bert import BERT

# Token IDs verified against nucleicbert/tokenizers/noncoding_seqs.json.
MASK_TOKEN_ID: int = 2
NUCLEOTIDE_TOKEN_IDS: list[int] = [6, 8, 11, 19]  # a, c, g, t (post U→T substitution)


class CouplingScorer:
    """Compute MLM-derived pairwise coupling matrices for RNA sequences.

    Args:
        model: Pretrained BERT model for forward pass inference.
        tokenizer: HuggingFace tokenizer for the nucleotide alphabet.
        device: Torch device string (default 'cpu').
        batch_size: Number of masked sequences per forward-pass batch (default 32).

    Public methods:
        compute_logprob_influence: log-probability influence matrix [L, L].
        compute_mutation_influence: mutation-based influence matrix [L, L].
        compute_jsd_coupling: JS-divergence coupling matrix [L, L].
        apply_apc: Average Product Correction on any L×L matrix.
    """

    def __init__(
        self,
        model: BERT,
        tokenizer: PreTrainedTokenizerFast,
        device: str = 'cpu',
        batch_size: int = 32,
    ) -> None:
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device
        self.batch_size = int(batch_size)
        # Resolve mask id via vocab lookup — tokenizer.mask_token_id is None unless
        # PreTrainedTokenizerFast was constructed with mask_token='[MASK]'.
        self._mask_id: int = tokenizer.vocab['[MASK]']
        assert self._mask_id == MASK_TOKEN_ID, (
            f"Unexpected mask id {self._mask_id}; expected {MASK_TOKEN_ID}"
        )
        self._nuke_ids: list[int] = list(NUCLEOTIDE_TOKEN_IDS)

    def _preprocess(self, seq: str) -> torch.Tensor:
        """Apply U→T substitution and tokenize. Returns [L] long tensor of token ids."""
        #! U→T substitution required — model trained on DNA-style alphabet.
        seq_dna = seq.upper().replace('U', 'T')
        ids = self.tokenizer.encode(seq_dna, add_special_tokens=False)
        return torch.tensor(ids, dtype=torch.long, device=self.device)

    def _baseline_logits(self, ids: torch.Tensor) -> torch.Tensor:
        """Run L forward passes with position i masked, for i in 0..L-1.

        Args:
            ids: [L] long tensor of token ids on self.device.
        Returns:
            [L, L, vocab_size] logits tensor on CPU. Row i contains the logits
            produced when position i was masked in the input.
        """
        L = ids.shape[0]
        masked_batch = ids.unsqueeze(0).repeat(L, 1)                          # [L, L]
        masked_batch[torch.arange(L, device=self.device),
                     torch.arange(L, device=self.device)] = self._mask_id    # mask diagonal
        chunks: list[torch.Tensor] = []
        for start in range(0, L, self.batch_size):
            chunk = masked_batch[start:start + self.batch_size]                # [b, L]
            with torch.no_grad():
                logits = self.model(chunk)                                     # [b, L, V]
            chunks.append(logits.detach().cpu())
        return torch.cat(chunks, dim=0)                                        # [L, L, V]

    def _double_masked_forward(
        self,
        ids: torch.Tensor,
        j: int,
    ) -> torch.Tensor:
        """Run L forward passes with BOTH position i (i=0..L-1) and position j masked.

        Extracts only the row-i logits (the position whose distribution we care about).

        Args:
            ids: [L] long tensor of token ids on self.device.
            j: the fixed perturbing position (0 <= j < L).
        Returns:
            [L, vocab_size] tensor on CPU. Row i is the logit vector at position i
            when both position i and position j were masked.
        """
        L = ids.shape[0]
        perturbed = ids.unsqueeze(0).repeat(L, 1)                              # [L, L]
        perturbed[torch.arange(L, device=self.device),
                  torch.arange(L, device=self.device)] = self._mask_id         # mask diag (pos i)
        perturbed[:, j] = self._mask_id                                        # also mask pos j
        row_logits: list[torch.Tensor] = []
        for start in range(0, L, self.batch_size):
            chunk = perturbed[start:start + self.batch_size]                    # [b, L]
            with torch.no_grad():
                logits = self.model(chunk)                                      # [b, L, V]
            # Extract logits at position i for each row — row offset + start = absolute i.
            idx = torch.arange(chunk.shape[0]) + start                         # [b]
            row_logits.append(logits[torch.arange(chunk.shape[0]), idx].detach().cpu())  # [b, V]
        return torch.cat(row_logits, dim=0)                                     # [L, V]

    def _double_masked_logits_all(self, ids: torch.Tensor) -> torch.Tensor:
        """Collect ``_double_masked_forward(ids, j)`` for every j in one tensor.

        compute_logprob_influence and compute_jsd_coupling both need the identical
        double-masked forwards — calling this helper once and passing the result to
        both methods halves the GPU work attributable to double-masked forwards.

        Returns:
            [L, L, vocab_size] tensor on CPU. Entry [j, i, :] is the logit vector
            at position i when both positions i and j were masked.
        """
        L = ids.shape[0]
        return torch.stack(
            [self._double_masked_forward(ids, j=j) for j in range(L)],
            dim=0,
        )

    def _substitution_logits_all(
        self, ids: torch.Tensor,
    ) -> dict[tuple[int, int], torch.Tensor]:
        """Run ``_substitution_sweep`` for every (pos, alt) with alt != ids[pos].

        compute_mutation_influence and compute_epistasis both need the identical
        per-(pos, alt) substitution logits — calling this helper once and passing
        the result to both methods halves the substitution-sweep GPU work.

        Returns:
            Dict keyed by ``(pos, alt)`` with values ``[L, V]`` CPU logit tensors.
            Each value matches what ``_substitution_sweep(ids, j=pos, b=alt)``
            would return.
        """
        L = ids.shape[0]
        cache: dict[tuple[int, int], torch.Tensor] = {}
        for pos in range(L):
            x_pos = ids[pos].item()
            for alt in self._nuke_ids:
                if alt == x_pos:
                    continue
                cache[(pos, alt)] = self._substitution_sweep(ids, j=pos, b=alt)
        return cache

    def _substitution_sweep(self, ids: torch.Tensor, j: int, b: int) -> torch.Tensor:
        """Run L forward passes with pos j SUBSTITUTED to token b and each pos i MASKED.

        Mirrors the inner loop of `compute_mutation_influence` (which does not call this
        helper — it is kept inline there for zero-touch stability). The public method
        `compute_epistasis` calls this helper to produce
        log p(· | mask_i, j→b) for every i in a single batched sweep.

        Args:
            ids: [L] long tensor of token ids on self.device.
            j: the perturbing position where the substitution is applied (0 <= j < L).
            b: the token id to substitute at position j.
        Returns:
            [L, vocab_size] tensor on CPU. Row i is the logit vector at position i when
            position i was masked AND position j was substituted to token b.
        """
        L = ids.shape[0]
        perturbed = ids.unsqueeze(0).repeat(L, 1)                              # [L, L]
        perturbed[torch.arange(L, device=self.device),
                  torch.arange(L, device=self.device)] = self._mask_id        # mask diag (pos i)
        perturbed[:, j] = b                                                    # substitute pos j -> b
        row_logits: list[torch.Tensor] = []
        for start in range(0, L, self.batch_size):
            chunk = perturbed[start:start + self.batch_size]                   # [b_sz, L]
            with torch.no_grad():
                logits = self.model(chunk)                                     # [b_sz, L, V]
            idx = torch.arange(chunk.shape[0]) + start                         # [b_sz]
            row_logits.append(
                logits[torch.arange(chunk.shape[0]), idx].detach().cpu()       # [b_sz, V]
            )
        return torch.cat(row_logits, dim=0)                                    # [L, V]

    def apply_apc(self, matrix: np.ndarray) -> np.ndarray:
        """Apply Average Product Correction (Dunn/Marks) to any L×L coupling matrix.

        Formula: C_ij_APC = C_ij − (C_i_mean × C_j_mean) / C_total_mean
        Returns a new array; does not mutate input.

        Delegates to `nucleicbert.coevolution.apc.apply_apc` (kept in a separate module
        so MSABaselines can apply APC without importing torch). The method is preserved
        on CouplingScorer for backward compatibility — existing callers use
        `scorer.apply_apc(M)` and continue to work unchanged.

        Args:
            matrix: L×L coupling matrix, any dtype (cast to float32 internally).
        Returns:
            L×L float32 ndarray with APC applied.
        """
        from nucleicbert.coevolution.apc import apply_apc as _apply_apc
        return _apply_apc(matrix)

    @staticmethod
    def _jsd(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Jensen-Shannon divergence between two probability distributions.

        Args:
            p: [..., vocab_size] probabilities (must sum to 1 along last dim).
            q: [..., vocab_size] probabilities.
        Returns:
            [...] JSD values, always in [0, ln 2].
        """
        m = 0.5 * (p + q)
        eps = 1e-10
        kl_pm = torch.sum(p * (torch.log(p + eps) - torch.log(m + eps)), dim=-1)
        kl_qm = torch.sum(q * (torch.log(q + eps) - torch.log(m + eps)), dim=-1)
        return 0.5 * (kl_pm + kl_qm)

    def compute_logprob_influence(
        self,
        seq: str,
        double_masked_logits: torch.Tensor | None = None,
        baseline_logits: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Log-probability influence matrix.

        I_{j→i} = log p(x_i | x_{\\i}) − log p(x_i | x_{\\i, \\j})

        Computes raw[i, j], then zeros the diagonal, then symmetrizes via (raw + raw.T) / 2.

        #! U→T substitution applied by self._preprocess before tokenization.

        Args:
            seq: RNA/DNA sequence string. Case-insensitive; U is substituted to T.
            double_masked_logits: Optional [L, L, V] CPU tensor from
                ``_double_masked_logits_all(ids)`` (dim 0 = j, dim 1 = i). When
                supplied, skips the internal L × ``_double_masked_forward`` loop.
                Callers that also compute ``compute_jsd_coupling`` on the same seq
                should precompute once and pass the same tensor to both to avoid
                duplicate forwards (~20% of per-sequence GPU work).
            baseline_logits: Optional [L, L, V] CPU tensor from
                ``_baseline_logits(ids)``. When supplied, skips the internal
                ``_baseline_logits`` call. Shareable with all other compute_*
                methods on the same seq.
        Returns:
            [L, L] float32 ndarray, symmetric, diagonal zero.
        """
        ids = self._preprocess(seq)                                     # [L] long on device
        L = ids.shape[0]

        # Baseline: log p(x_i | x_{\i}) at the masked position i, for each i.
        if baseline_logits is None:
            baseline_logits = self._baseline_logits(ids)                # [L, L, V] on CPU
        baseline_logprobs = torch.log_softmax(baseline_logits, dim=-1)  # [L, L, V]
        x_ids_cpu = ids.cpu()                                           # [L]
        # baseline[i] = log p(x_i | mask_i) evaluated at token x_i
        baseline = baseline_logprobs[torch.arange(L), torch.arange(L), x_ids_cpu]  # [L]

        # Perturbed: for each j, log p(x_i | mask_i, mask_j) at token x_i, for each i.
        raw = np.zeros((L, L), dtype=np.float32)                        # [L, L]
        for j in range(L):
            if double_masked_logits is not None:
                perturbed_logits = double_masked_logits[j]             # [L, V] CPU
            else:
                perturbed_logits = self._double_masked_forward(ids, j=j)   # [L, V] on CPU
            perturbed_logprobs = torch.log_softmax(perturbed_logits, dim=-1)  # [L, V]
            perturbed = perturbed_logprobs[torch.arange(L), x_ids_cpu]  # [L]
            raw[:, j] = (baseline - perturbed).numpy()                  # I_{j→i}

        np.fill_diagonal(raw, 0.0)
        symmetric = (raw + raw.T) / 2.0                                 # symmetrize
        return symmetric.astype(np.float32)

    def compute_jsd_coupling(
        self,
        seq: str,
        double_masked_logits: torch.Tensor | None = None,
        baseline_logits: torch.Tensor | None = None,
    ) -> np.ndarray:
        """JS-divergence coupling matrix.

        C_ij = JS(q_i, q_i^{(j)}) where
          q_i     = softmax(logits at pos i | mask i)
          q_i^{j} = softmax(logits at pos i | mask i, mask j)

        Computes raw[i, j], then zeros the diagonal, then symmetrizes via (raw + raw.T) / 2.

        #! U→T substitution applied by self._preprocess before tokenization.

        Args:
            seq: RNA/DNA sequence string.
            double_masked_logits: Optional [L, L, V] CPU tensor from
                ``_double_masked_logits_all(ids)``. Shares identical inputs with
                the tensor consumed by ``compute_logprob_influence``; callers
                running both methods on the same seq should compute once and
                pass to both.
            baseline_logits: Optional [L, L, V] CPU tensor from
                ``_baseline_logits(ids)``. Shareable with all other compute_*
                methods on the same seq.
        Returns:
            [L, L] float32 ndarray, symmetric, diagonal zero, values in [0, ln 2].
        """
        ids = self._preprocess(seq)                                     # [L] long
        L = ids.shape[0]

        if baseline_logits is None:
            baseline_logits = self._baseline_logits(ids)                # [L, L, V] CPU
        # q_i = softmax at position i given position i was masked
        baseline_probs_at_i = torch.softmax(
            baseline_logits[torch.arange(L), torch.arange(L)], dim=-1,  # [L, V]
        )                                                               # [L, V]

        raw = np.zeros((L, L), dtype=np.float32)
        for j in range(L):
            if double_masked_logits is not None:
                perturbed_logits = double_masked_logits[j]             # [L, V] CPU
            else:
                perturbed_logits = self._double_masked_forward(ids, j=j)   # [L, V] CPU
            perturbed_probs = torch.softmax(perturbed_logits, dim=-1)   # [L, V]
            jsd_col = self._jsd(baseline_probs_at_i, perturbed_probs)   # [L]
            raw[:, j] = jsd_col.numpy()

        np.fill_diagonal(raw, 0.0)
        symmetric = (raw + raw.T) / 2.0
        # Clamp tiny negative values from floating-point to 0 (JSD is mathematically >= 0).
        symmetric = np.maximum(symmetric, 0.0)
        return symmetric.astype(np.float32)

    def compute_mutation_influence(
        self,
        seq: str,
        baseline_logits: torch.Tensor | None = None,
        substitution_logits: dict[tuple[int, int], torch.Tensor] | None = None,
    ) -> np.ndarray:
        """Mutation-based influence matrix.

        For each perturbing position j, the score averages the log-probability shift
        at position i (itself masked) over all alternative nucleotides b ≠ x_j:

            raw[i, j] = log p(x_i | mask_i) - mean_b log p(x_i | mask_i, pos_j = b)

        where b ranges over NUCLEOTIDE_TOKEN_IDS excluding the native x_j.
        The diagonal is zeroed; the result is symmetrized via (raw + raw.T) / 2.

        #! U→T substitution applied by self._preprocess before tokenization.

        Args:
            seq: RNA/DNA sequence string.
            baseline_logits: Optional [L, L, V] CPU tensor from
                ``_baseline_logits(ids)``. Shareable with all other compute_*
                methods on the same seq.
            substitution_logits: Optional dict {(pos, alt): [L, V]} from
                ``_substitution_logits_all(ids)``. When supplied, skips the
                internal ``_substitution_sweep`` calls. Shareable with
                ``compute_epistasis`` on the same seq.
        Returns:
            [L, L] float32 ndarray, symmetric, diagonal zero.
        """
        ids = self._preprocess(seq)                                     # [L] long on device
        L = ids.shape[0]

        # Shared baseline with the log-prob influence: log p(x_i | mask_i) evaluated at token x_i.
        if baseline_logits is None:
            baseline_logits = self._baseline_logits(ids)                # [L, L, V] CPU
        baseline_logprobs = torch.log_softmax(baseline_logits, dim=-1)  # [L, L, V]
        x_ids_cpu = ids.cpu()                                           # [L]
        baseline = baseline_logprobs[torch.arange(L), torch.arange(L), x_ids_cpu]  # [L]

        raw = np.zeros((L, L), dtype=np.float32)                        # [L, L]
        for j in range(L):
            x_j = ids[j].item()
            alts = [b for b in self._nuke_ids if b != x_j]              # typically 3 alts
            if len(alts) == 0:
                # Degenerate case: no alternatives available. Leave column j as zero.
                continue

            # For each alternative b, run L forwards with pos i masked AND pos j = b.
            # Accumulate log p(x_i | mask_i, pos_j=b) then average over alts.
            alt_logprobs_accum = torch.zeros(L, dtype=torch.float32)    # [L]
            for b in alts:
                if substitution_logits is not None:
                    perturbed_logits = substitution_logits[(j, b)]       # [L, V] CPU
                else:
                    perturbed_logits = self._substitution_sweep(ids, j=j, b=b)  # [L, V] CPU
                perturbed_logprobs = torch.log_softmax(perturbed_logits, dim=-1)  # [L, V]
                alt_logprobs_accum += perturbed_logprobs[torch.arange(L), x_ids_cpu]  # [L]

            mean_alt_logprobs = alt_logprobs_accum / float(len(alts))   # [L]
            raw[:, j] = (baseline - mean_alt_logprobs).numpy()

        np.fill_diagonal(raw, 0.0)
        symmetric = (raw + raw.T) / 2.0                                 # symmetrize
        return symmetric.astype(np.float32)

    def compute_epistasis(
        self,
        seq: str,
        baseline_logits: torch.Tensor | None = None,
        substitution_logits: dict[tuple[int, int], torch.Tensor] | None = None,
    ) -> np.ndarray:
        """Double-mutation epistasis coupling matrix (focused two-position PLL).

        For each position pair (i, j) and non-native alt pair (a, b) with
        a != x_i and b != x_j, the additive synergy is

            ε_ij(a, b) = [log p(a | mask_i, j→b) − log p(a | mask_i)]
                       + [log p(b | mask_j, i→a) − log p(b | mask_j)]

        aggregated as RMS over the 9 non-native (a, b) combinations:

            C_ij = sqrt( (1 / 9) · Σ_{a ≠ x_i} Σ_{b ≠ x_j} ε_ij(a, b)^2 )

        The diagonal is zeroed, then the matrix is symmetrized via (raw + raw.T) / 2.

        #! APC correction is NOT applied inside this method — the
        #! caller applies `scorer.apply_apc(M)` if desired.
        #! U→T substitution is applied by `self._preprocess` before tokenization.

        Args:
            seq: RNA/DNA sequence string.
            baseline_logits: Optional [L, L, V] CPU tensor from
                ``_baseline_logits(ids)``. Shareable with all other compute_*
                methods on the same seq.
            substitution_logits: Optional dict {(pos, alt): [L, V]} from
                ``_substitution_logits_all(ids)``. When supplied, skips the
                internal substitution sweeps. Shareable with
                ``compute_mutation_influence`` on the same seq.
        Returns:
            [L, L] float32 ndarray, symmetric, diagonal zero, all values >= 0.
        """
        ids = self._preprocess(seq)                                     # [L] long on device
        L = ids.shape[0]

        # Single shared baseline call — log p(· | mask_k) for every k.
        if baseline_logits is None:
            baseline_logits = self._baseline_logits(ids)                # [L, L, V] CPU
        baseline_lp = torch.log_softmax(baseline_logits, dim=-1)        # [L, L, V]
        baseline_diag = baseline_lp[torch.arange(L), torch.arange(L)]  # [L, V] — log p(· | mask_k)

        # Pre-compute and cache all substitution sweep log-probs.
        # sub_lp_cache[(pos, alt)] = [L, V] log-softmax; row k = log p(· | mask_k, pos→alt).
        sub_lp_cache: dict[tuple[int, int], torch.Tensor] = {}
        for pos in range(L):
            x_pos = ids[pos].item()
            for alt in self._nuke_ids:
                if alt == x_pos:
                    continue
                if substitution_logits is not None:
                    sub_logits = substitution_logits[(pos, alt)]         # [L, V] CPU
                else:
                    sub_logits = self._substitution_sweep(ids, j=pos, b=alt)  # [L, V] CPU
                sub_lp_cache[(pos, alt)] = torch.log_softmax(sub_logits, dim=-1)  # [L, V]

        # Accumulate ε^2 into sq_sum[i, j] over all non-native (a, b) pairs.
        sq_sum = np.zeros((L, L), dtype=np.float64)                     # float64 for stable accumulation
        for i in range(L):
            x_i = ids[i].item()
            alts_a = [a for a in self._nuke_ids if a != x_i]
            if len(alts_a) == 0:
                continue
            for j in range(L):
                if j == i:
                    continue
                x_j = ids[j].item()
                alts_b = [b for b in self._nuke_ids if b != x_j]
                if len(alts_b) == 0:
                    continue
                for a in alts_a:
                    sub_ia_lp = sub_lp_cache[(i, a)]                    # [L, V] mask i, sub i→a
                    base_i_a = float(baseline_diag[i, a].item())
                    for b in alts_b:
                        sub_jb_lp = sub_lp_cache[(j, b)]                # [L, V] mask j, sub j→b
                        base_j_b = float(baseline_diag[j, b].item())
                        # term1 = log p(a | mask_i, j→b) − log p(a | mask_i)
                        term1 = float(sub_jb_lp[i, a].item()) - base_i_a
                        # term2 = log p(b | mask_j, i→a) − log p(b | mask_j)
                        term2 = float(sub_ia_lp[j, b].item()) - base_j_b
                        eps = term1 + term2                              # additive synergy
                        sq_sum[i, j] += eps * eps

        # RMS normalization by (|A|-1)^2 = 9; clamp before sqrt.
        normalized = np.maximum(sq_sum, 0.0) / 9.0                      # [L, L] float64
        raw = np.sqrt(normalized)                                        # [L, L] float64

        # Zero diagonal, symmetrize, cast to float32.
        np.fill_diagonal(raw, 0.0)
        symmetric = (raw + raw.T) / 2.0                                 # [L, L] float64
        return symmetric.astype(np.float32)
