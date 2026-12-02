"""msa_scoring — per-sequence MSA scoring loop and averaging.

Thin orchestration layer over CouplingScorer: runs the three (optionally four)
MLM coupling methods on each sequence of an aligned MSA FASTA, scatter-backs
compact (degapped) L_deg x L_deg matrices to the full L_msa x L_msa grid with
NaN at gap positions, and aggregates via np.nanmean.

Pure-function module following the apc.py / comparison.py template:
#! score_msa (single-device) does NOT import torch — CouplingScorer is passed in.
#! score_msa_multi_gpu DOES import torch at function scope —
#   the module as a whole is not torch-free, but scripts/run_pipeline.py
#   imports it only under the analysis branch.
#! APC is NOT applied here — callers apply it to the averaged matrix.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from nucleicbert.coevolution.fasta_utils import parse_aligned_fasta

# Method keys in fixed order — mirrors CouplingScorer method names minus the
# compute_ prefix and _influence/_coupling suffix. Order matters for test stability.
_DEFAULT_METHODS: tuple[str, ...] = ("logprob", "mutation", "jsd")
_VALID_METHODS: frozenset[str] = frozenset(_DEFAULT_METHODS)


def _resolve_methods(methods: tuple[str, ...] | list[str] | None) -> tuple[str, ...]:
    """Normalise the optional ``methods`` selector to an ordered tuple.

    ``None`` keeps the legacy "compute all three methods" contract used by
    existing direct callers / tests of ``score_msa``. Any explicit selection
    is validated against the known method names; unknown entries crash loudly.
    """
    if methods is None:
        return _DEFAULT_METHODS
    selected = tuple(methods)
    if not selected:
        raise ValueError("methods must be a non-empty subset of {logprob, mutation, jsd}")
    bad = [m for m in selected if m not in _VALID_METHODS]
    if bad:
        raise ValueError(
            f"unknown MLM method(s) {bad!r}; valid choices are {sorted(_VALID_METHODS)}"
        )
    return selected


def _make_chunks(n: int, g: int) -> list[list[int]]:
    """Partition range(n) into g contiguous non-overlapping lists.

    Uses the standard floor-based formula `range(r * n // g, (r + 1) * n // g)`
    per rank r. Produces empty lists when n < g. Empty-rank workers short-circuit inside
    _score_msa_worker to avoid wasted checkpoint I/O.

    Args:
        n: Total number of items (e.g. number of MSA sequences). Non-negative.
        g: Number of shards (e.g. number of workers). Must be >= 1.

    Returns:
        List of g lists; concatenation == list(range(n)); lists are contiguous.
        Empty lists are preserved so len(result) == g always holds.

    Raises:
        ValueError: If g < 1 or n < 0.
    """
    if g < 1:
        raise ValueError(f"_make_chunks: g must be >= 1, got {g}")
    if n < 0:
        raise ValueError(f"_make_chunks: n must be >= 0, got {n}")
    return [list(range(r * n // g, (r + 1) * n // g)) for r in range(g)]


def score_msa(
    fasta_path: Any,
    scorer: Any,                   # CouplingScorer; not type-hinted to keep module torch-free
    include_epistasis: bool = False,
    methods: tuple[str, ...] | list[str] | None = None,
) -> dict[str, list[np.ndarray]]:
    """Run MLM coupling methods on every sequence in an aligned MSA FASTA.

    For each aligned sequence:
      1. Strip gap characters ('-') to produce the degapped sequence of length L_deg_i.
      2. Call scorer.compute_logprob_influence / compute_mutation_influence /
         compute_jsd_coupling (and compute_epistasis if include_epistasis=True)
         on the degapped sequence — each returns a compact [L_deg, L_deg] matrix.
      3. Scatter-back: place compact scores at non-gap aligned positions in an
         [L_msa, L_msa] array; gap rows/cols remain NaN.

    Args:
        fasta_path: Path or str to an aligned FASTA file. All sequences must
            have equal length (enforced by parse_aligned_fasta — ValueError otherwise).
        scorer: A configured CouplingScorer instance.
        include_epistasis: If True, also compute epistasis matrices
            (O(L^2 * |A|^2) per sequence — expensive). Default False.
        methods: Optional subset of ``{"logprob", "mutation", "jsd"}`` selecting
            which MLM methods to compute per sequence. ``None`` (default) keeps
            the legacy "compute all three" behaviour. Dropping ``"mutation"``
            avoids the per-sequence substitution sweep — the dominant GPU cost
            (~3·L² extra forwards) — without affecting ``"logprob"`` /
            ``"jsd"`` which share a cached ``[L, L, V]`` double-masked tensor.

    Returns:
        Dict with one key per requested method (subset of
        ``{"logprob", "mutation", "jsd"}``, plus ``"epistasis"`` if
        ``include_epistasis``). Each value is a list of N arrays of shape
        [L_msa, L_msa] dtype float32. Gap rows/cols are np.nan; non-gap cells
        carry the scorer's output.

    Raises:
        ValueError: If sequences have unequal length (from parse_aligned_fasta).
        ValueError: If any sequence is entirely gaps (degapped length 0).
        ValueError: If ``methods`` contains an unknown name.
        FileNotFoundError: If fasta_path does not exist (from parse_aligned_fasta).
    """
    seqs = parse_aligned_fasta(fasta_path)  # raises on unequal lengths / missing file
    L_msa = len(seqs[0])

    selected = _resolve_methods(methods)
    needs_double_masked = "logprob" in selected or "jsd" in selected

    result: dict[str, list[np.ndarray]] = {m: [] for m in selected}
    if include_epistasis:
        result["epistasis"] = []

    for i, seq in enumerate(seqs):
        degapped = seq.replace('-', '')
        if len(degapped) == 0:
            #! Crash loudly — all-gap rows have no signal to score.
            raise ValueError(
                f"Sequence at index {i} is entirely gaps; cannot score empty sequence"
            )
        # Dedupe the double-masked forwards shared by logprob and jsd (same as
        # _score_sequences_inline); mutation uses _substitution_sweep and cannot
        # reuse this tensor. When mutation is the only requested method, the
        # double-masked tensor is never built — ~L² forwards saved per seq.
        if needs_double_masked:
            ids_for_dm = scorer._preprocess(degapped)
            double_masked = scorer._double_masked_logits_all(ids_for_dm)
        if "logprob" in selected:
            logprob_c = scorer.compute_logprob_influence(
                degapped, double_masked_logits=double_masked,
            )                                                             # [L_deg, L_deg]
            result["logprob"].append(_scatter_back(logprob_c, seq))
        if "mutation" in selected:
            mutation_c = scorer.compute_mutation_influence(degapped)     # [L_deg, L_deg]
            result["mutation"].append(_scatter_back(mutation_c, seq))
        if "jsd" in selected:
            jsd_c = scorer.compute_jsd_coupling(
                degapped, double_masked_logits=double_masked,
            )                                                             # [L_deg, L_deg]
            result["jsd"].append(_scatter_back(jsd_c, seq))
        if include_epistasis:
            ep_c = scorer.compute_epistasis(degapped)                # [L_deg, L_deg]
            result["epistasis"].append(_scatter_back(ep_c, seq))

    return result


def average_matrices(
    matrices: dict[str, list[np.ndarray]],
) -> dict[str, np.ndarray]:
    """Element-wise MSA average (np.nanmean semantics) per method.

    Computes the same result as ``np.nanmean(np.stack(mats, axis=0), axis=0)``
    for each method, but streams through the list with running float64 sum/count
    accumulators to avoid materializing the full stacked ``[N, L_msa, L_msa]``
    tensor. Gap positions (NaN) are excluded from the mean per-cell rather than
    propagating NaN across the result.

    Args:
        matrices: Output of score_msa. Dict of method name -> list of
            [L_msa, L_msa] float32 arrays (one per MSA sequence). NaN marks gap positions.

    Returns:
        Dict with the same keys as input. Each value is a single [L_msa, L_msa]
        float32 array: the element-wise nanmean across the list.
        Methods whose list is empty are skipped with a stderr warning (not a crash —
        callers may intentionally omit epistasis).

    Notes:
        - A RuntimeWarning is emitted if all values at a cell are NaN
          (conserved gap columns), matching np.nanmean's visible behavior.
    """
    result: dict[str, np.ndarray] = {}
    for method, mats in matrices.items():
        if not mats:
            warnings.warn(
                f"average_matrices: empty list for method '{method}' — skipped",
                stacklevel=2,
            )
            continue

        first = np.asarray(mats[0])
        sum_acc = np.zeros(first.shape, dtype=np.float64)
        count_acc = np.zeros(first.shape, dtype=np.int64)

        for mat in mats:
            arr = np.asarray(mat)
            if arr.shape != first.shape:
                raise ValueError("all input arrays must have the same shape")
            valid = ~np.isnan(arr)
            np.add(sum_acc, arr, out=sum_acc, where=valid, casting="unsafe")
            count_acc += valid

        if np.any(count_acc == 0):
            warnings.warn("Mean of empty slice", RuntimeWarning, stacklevel=2)

        mean = np.full(first.shape, np.nan, dtype=np.float64)
        np.divide(sum_acc, count_acc, out=mean, where=count_acc > 0)
        result[method] = mean.astype(np.float32)
    return result


def _scatter_back(compact: np.ndarray, seq_aligned: str) -> np.ndarray:
    """Scatter a compact [L_deg, L_deg] matrix to [L_msa, L_msa] with NaN at gap positions.

    Uses np.ix_ for the 2-D outer-product indexing at the non-gap row/col positions
    of the aligned sequence.

    Args:
        compact: [L_deg, L_deg] float32 matrix from CouplingScorer (L_deg = len(degapped)).
        seq_aligned: The aligned sequence (length L_msa; may contain '-' gap characters).

    Returns:
        [L_msa, L_msa] float32 array; gap rows/cols are np.nan, non-gap cells carry `compact`.
    """
    L_msa = len(seq_aligned)
    full = np.full((L_msa, L_msa), np.nan, dtype=np.float32)         # [L_msa, L_msa]
    nongap_idx = [i for i, c in enumerate(seq_aligned) if c != '-']
    #! len(nongap_idx) must equal compact.shape[0]; if not, scorer returned wrong-shape matrix.
    assert len(nongap_idx) == compact.shape[0] == compact.shape[1], (
        f"scatter-back shape mismatch: {len(nongap_idx)} non-gap positions vs "
        f"{compact.shape} compact matrix"
    )
    if nongap_idx:
        full[np.ix_(nongap_idx, nongap_idx)] = compact.astype(np.float32, copy=False)
    return full


# -----------------------------------------------------------------------------
# Multi-GPU scoring
# -----------------------------------------------------------------------------
import os as _os
import pickle as _pickle
import tempfile as _tempfile
from pathlib import Path as _Path

_DEFAULT_TOKENIZER_PATH = str(
    _Path(__file__).resolve().parent.parent / "tokenizers" / "noncoding_seqs.json"
)


def _score_sequences_inline(
    seqs,
    scorer,
    include_epistasis=False,
    methods=None,
):
    """Run score_msa's inner loop on an in-memory sequence list (no file I/O).

    Extracted from score_msa's body so workers can call it without reparsing
    the FASTA. Bit-equivalent to score_msa(fasta_path, scorer) when seqs ==
    parse_aligned_fasta(fasta_path).

    Args:
        methods: same selector semantics as ``score_msa.methods``. ``None``
            (default) computes all three legacy methods.

    Returns:
        dict with one key per requested method (subset of
        {"logprob","mutation","jsd"}, plus "epistasis" if requested);
        each value is a list of np.ndarray aligned to the input seqs order.
        When seqs is empty, returns lists of length 0 — callers MUST handle this.
    """
    selected = _resolve_methods(methods)
    needs_double_masked = "logprob" in selected or "jsd" in selected

    result: dict[str, list] = {m: [] for m in selected}
    if include_epistasis:
        result["epistasis"] = []

    for i, seq in enumerate(seqs):
        degapped = seq.replace('-', '')
        if len(degapped) == 0:
            raise ValueError(
                f"Sequence at worker-local index {i} is entirely gaps; "
                "cannot score empty sequence"
            )
        # compute_logprob_influence and compute_jsd_coupling share the identical
        # double-masked forwards; compute them once and hand the [L, L, V] tensor
        # to both to halve the double-masked GPU work per sequence. When neither
        # is requested (mutation-only run) the tensor is never built.
        if needs_double_masked:
            ids_for_dm = scorer._preprocess(degapped)
            double_masked = scorer._double_masked_logits_all(ids_for_dm)
        if "logprob" in selected:
            logprob_c = scorer.compute_logprob_influence(
                degapped, double_masked_logits=double_masked,
            )
            result["logprob"].append(_scatter_back(logprob_c, seq))
        if "mutation" in selected:
            mutation_c = scorer.compute_mutation_influence(degapped)
            result["mutation"].append(_scatter_back(mutation_c, seq))
        if "jsd" in selected:
            jsd_c = scorer.compute_jsd_coupling(
                degapped, double_masked_logits=double_masked,
            )
            result["jsd"].append(_scatter_back(jsd_c, seq))
        if include_epistasis:
            ep_c = scorer.compute_epistasis(degapped)
            result["epistasis"].append(_scatter_back(ep_c, seq))
    return result


def _score_msa_worker(
    rank,
    devices,
    seqs,
    chunks,
    checkpoint_path,
    batch_size,
    include_epistasis,
    config_dict,          # EXPLICIT
    tokenizer_path,       # EXPLICIT
    sentinel_raise,       # EXPLICIT — test hook
    parent_num_threads,   # EXPLICIT — determinism: match parent's thread count
    shard_dir,
    tf32,                 # EXPLICIT — True enables Ampere TF32 matmul (fast, not bit-identical across counts)
    methods,              # EXPLICIT — tuple subset of {"logprob","mutation","jsd"} or None for legacy 3-method default
):
    """Module-level worker for torch.multiprocessing.spawn (must be picklable).

    Contract:
        This worker receives EVERY piece of state it needs via spawn args.
        It MUST NOT read module globals that monkeypatch can alter in the parent
        (e.g. the project-wide BERT config dict): spawn starts a fresh Python
        interpreter, so parent-side monkeypatches do NOT propagate. Tests pass
        config_dict explicitly; production callers of score_msa_multi_gpu
        resolve the default config in the parent before spawn.

    SECURITY:
        torch.load is called with weights_only=False because Lightning .ckpt
        files contain non-tensor metadata (hyper_parameters, global_step,
        callbacks) that torch.load under weights_only=True refuses to unpickle.
        This is safe ONLY for checkpoints produced by this project's own
        training runs and mounted on trusted local/HPC storage.
        NEVER pass a checkpoint from an untrusted source here — pickle can
        execute arbitrary code. After load we immediately narrow to the
        state_dict and discard the rest.

    Each worker:
      1. EMPTY-CHUNK SHORT-CIRCUIT: if chunks[rank] is empty
         (N<G case), write an empty shard and return IMMEDIATELY — no torch
         import, no checkpoint load, no scorer construction. Test observability
         via NB_EMPTY_RANK_SENTINEL_DIR is written AFTER checkpoint load so
         empty ranks never produce a sentinel file.
      2. Sets OMP_NUM_THREADS=1 in its own env BEFORE importing torch.
      3. Imports torch + transformers + BERT locally so the parent process stays lean.
      4. Configures TF32 per the tf32 flag: False → disabled for bit-identical
         fp32 matmul; True → enabled for Ampere speedup.
      5. Loads the checkpoint from disk into the device assigned by rank.
         Narrows to state_dict["state_dict"] BEFORE doing anything else.
      6. Writes a sentinel file to NB_EMPTY_RANK_SENTINEL_DIR if set (test hook).
      7. (if sentinel_raise) raises RuntimeError to prove exception propagation (test hook).
      8. Builds a CouplingScorer and runs _score_sequences_inline over seqs[i] for i in chunks[rank].
      9. Pickle-dumps the per-rank shard to shard_dir/rank_{rank}.pkl via an
         atomic .part -> final rename.

    Raises are intentionally NOT caught here — torch.multiprocessing.spawn
    re-raises them in the parent as ProcessRaisedException (crash loudly).
    """
    # Step 1: empty-chunk short-circuit — NO torch import, NO checkpoint load.
    my_indices = chunks[rank]
    if not my_indices:
        selected_methods = _resolve_methods(methods)
        empty: dict[str, list] = {m: [] for m in selected_methods}
        if include_epistasis:
            empty["epistasis"] = []
        _write_rank_shard(shard_dir, rank, empty)
        return

    # Step 2: OMP must be set BEFORE importing torch — defaults to "1"
    # for thread-oversubscription protection when each worker shares CPU cores
    # with sibling workers. Tests/single-device parity overrides via parent_num_threads.
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    # Step 3: local torch imports (spawn → fresh interpreter).
    import torch
    from transformers import PreTrainedTokenizerFast
    from nucleicbert.coevolution._checkpoint import load_state_dict_from_checkpoint
    from nucleicbert.models.bert import BERT
    from nucleicbert.coevolution.scorer import CouplingScorer

    device = devices[rank]

    # Step 4: thread count is always matched to the parent so BLAS
    # reduction order is identical. TF32 is enabled only when (a) the caller
    # asked for it AND (b) the worker's assigned device is CUDA; CPU workers
    # always use "highest" so the CPU determinism test stays bit-identical.
    if parent_num_threads and parent_num_threads > 0:
        torch.set_num_threads(int(parent_num_threads))
    _worker_on_cuda = str(devices[rank]).startswith("cuda")
    if tf32 and _worker_on_cuda:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        torch.set_float32_matmul_precision("highest")
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

    # Step 5: load checkpoint INSIDE the worker with narrow state_dict extraction.
    sd = load_state_dict_from_checkpoint(checkpoint_path, map_location=device)

    model = BERT(**config_dict)   # config_dict is EXPLICIT
    model.load_state_dict(sd)
    model.to(device).eval()

    # Step 6: test-only sentinel — empty-chunk workers never reach here.
    sentinel_dir = os.environ.get("NB_EMPTY_RANK_SENTINEL_DIR")
    if sentinel_dir:
        try:
            with open(os.path.join(sentinel_dir, f"rank_{rank}_loaded"), "w") as f:
                f.write(str(len(my_indices)))
        except OSError:
            # Sentinel is best-effort — do not crash worker if test dir is cleaned up.
            pass

    # Step 7: test-only raise — prove exceptions propagate via ProcessRaisedException.
    if sentinel_raise:
        raise RuntimeError(
            f"[rank {rank}] sentinel_raise=True — deliberate test failure"
        )

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_path))
    scorer = CouplingScorer(model, tokenizer, device=device, batch_size=batch_size)

    # Step 8: run inline scoring on this worker's slice (no nested spawn).
    my_seqs = [seqs[i] for i in my_indices]
    shard_result = _score_sequences_inline(
        my_seqs, scorer,
        include_epistasis=include_epistasis,
        methods=methods,
    )
    # Step 9: write one per-rank shard file; parent reassembles after spawn join.
    _write_rank_shard(shard_dir, rank, shard_result)


def _rank_shard_path(shard_dir, rank):
    return _Path(shard_dir) / f"rank_{rank}.pkl"


def _write_rank_shard(shard_dir, rank, shard_result):
    """Write a worker shard atomically so the parent never sees a partial file."""
    part_path = _Path(shard_dir) / f"rank_{rank}.pkl.part"
    final_path = _rank_shard_path(shard_dir, rank)
    try:
        with open(part_path, "wb") as f:
            _pickle.dump(shard_result, f, protocol=_pickle.HIGHEST_PROTOCOL)
        _os.replace(part_path, final_path)
    except BaseException:
        try:
            part_path.unlink()
        except FileNotFoundError:
            pass
        raise


def _load_rank_shard(shard_dir, rank):
    """Load one worker shard after spawn join and validate its container type."""
    shard_path = _rank_shard_path(shard_dir, rank)
    with open(shard_path, "rb") as f:
        shard = _pickle.load(f)
    if not isinstance(shard, dict):
        raise RuntimeError(
            f"score_msa_multi_gpu: shard {shard_path} has type {type(shard)}, expected dict"
        )
    return shard


def score_msa_multi_gpu(
    fasta_path,
    checkpoint_path,
    devices,
    batch_size=32,
    include_epistasis=False,
    config_dict=None,
    tokenizer_path=None,
    sentinel_raise=False,
    tf32=True,
    methods: tuple[str, ...] | list[str] | None = None,
):
    """Parallel variant of score_msa — one worker per entry in `devices`.

    Uses torch.multiprocessing.spawn with static contiguous chunks
    and a TemporaryDirectory-backed per-rank shard transport to collect
    per-worker results without relying on multiprocessing.Manager sockets.

    EXPLICIT spawn contract:
        - config_dict defaults to NB_CONFIG resolved in the PARENT (imported
          here, not inside the worker). Tests override with a tiny config.
        - tokenizer_path defaults to _DEFAULT_TOKENIZER_PATH resolved in the
          PARENT and validated with os.path.isfile BEFORE spawn. Tests
          override to point at the repo's packaged tokenizer.

    Args:
        fasta_path: Path or str to aligned MSA FASTA (same format as score_msa).
        checkpoint_path: Path or str to a Lightning .ckpt OR plain state-dict
            (each worker loads this independently).
        devices: List of device strings, e.g. ["cuda:0","cuda:1"] or ["cpu","cpu"]
            (CPU mock is used for unit tests).
        batch_size: Forwarded to CouplingScorer inside each worker.
        include_epistasis: Same semantics as score_msa.
        config_dict: Optional BERT config dict; defaults to NB_CONFIG. Tests
            override with a tiny config (must match the checkpoint's shapes).
        tokenizer_path: Optional path to tokenizer JSON; defaults to the
            packaged tokenizer. Parent validates existence before spawn.
        sentinel_raise: If True, workers raise RuntimeError after checkpoint
            load — test hook ONLY. Production callers leave False.
        tf32: When True (default), workers enable Ampere TF32 matmul for a
            ~5-8× speedup on A100/H100 fp32. Output is numerically close to
            fp32 but NOT bit-identical to a TF32-disabled single-device
            reference (drops the bit-identity guarantee). Pass ``tf32=False`` to restore
            the strict bit-identical path used by determinism tests.
        methods: Optional subset of {"logprob","mutation","jsd"}. ``None``
            (default) keeps the legacy 3-method behaviour. Validated once in
            the parent and shipped through spawn args; workers re-validate.

    Returns:
        Same dict shape as score_msa: one key per requested method (subset
        of {"logprob","mutation","jsd"}, plus "epistasis" when requested).
        Reassembled by rank so the list order matches score_msa(fasta_path, ...).

    Raises:
        ValueError: devices is empty, or tokenizer_path does not point to a file.
        RuntimeError: If any devices entry starts with "cuda" AND
            torch.cuda.device_count() is less than the number of CUDA devices
            requested. Error message names both counts.
        RuntimeError: If fewer than len(devices) shard files exist
            after spawn join completes. Error message
            names the missing rank(s).
        Exception: Re-raises whatever a worker raised (torch.multiprocessing
            wraps it as ProcessRaisedException). Never silent.
    """
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")  # parent also needs it.
    import torch
    import torch.multiprocessing as mp
    from nucleicbert.models.bert import NB_CONFIG as _DEFAULT_NB_CONFIG

    if not devices:
        raise ValueError("score_msa_multi_gpu: devices list must be non-empty")

    # Validate the methods selector once in the parent so a malformed value
    # crashes here instead of inside every spawned worker. ``methods_resolved``
    # is what gets shipped through spawn args (workers re-validate via
    # ``_resolve_methods`` to keep the contract symmetric).
    methods_resolved = _resolve_methods(methods)

    # Resolve defaults in the PARENT.
    if config_dict is None:
        config_dict = dict(_DEFAULT_NB_CONFIG)
    if tokenizer_path is None:
        tokenizer_path = _DEFAULT_TOKENIZER_PATH
    tokenizer_path = str(tokenizer_path)
    # Validate tokenizer path once in parent — crash loudly without worker overhead.
    if not os.path.isfile(tokenizer_path):
        raise ValueError(
            f"score_msa_multi_gpu: tokenizer_path {tokenizer_path!r} does not "
            "exist or is not a file (validated in parent before spawn)"
        )

    # Crash loudly if requested CUDA devices > available.
    cuda_devs = [d for d in devices if str(d).startswith("cuda")]
    if cuda_devs:
        available = torch.cuda.device_count()
        if available < len(cuda_devs):
            raise RuntimeError(
                f"score_msa_multi_gpu: requested {len(cuda_devs)} CUDA devices "
                f"({cuda_devs}) but only {available} are available "
                f"(torch.cuda.device_count()=={available})"
            )

    # Parse fasta ONCE in parent; pass the sequence list to workers as spawn args.
    seqs = parse_aligned_fasta(fasta_path)
    n, g = len(seqs), len(devices)
    chunks = _make_chunks(n, g)

    # Capture parent's torch thread count so workers can match it for
    # bit-identical reduction order. The single-device reference path runs
    # in the parent's process with parent's BLAS thread count; workers (fresh
    # interpreters) default to OMP_NUM_THREADS=1 unless we tell them otherwise.
    parent_num_threads = int(torch.get_num_threads())

    with _tempfile.TemporaryDirectory(prefix="nb_msa_scoring_") as shard_dir:
        # spawn join=True re-raises ProcessRaisedException on worker crash.
        mp.spawn(
            fn=_score_msa_worker,
            args=(
                devices, seqs, chunks, str(checkpoint_path),
                int(batch_size), bool(include_epistasis),
                config_dict, tokenizer_path, bool(sentinel_raise),
                parent_num_threads,
                shard_dir,
                bool(tf32),
                methods_resolved,
            ),
            nprocs=g,
            join=True,
        )

        # Load one shard per expected rank after workers exit successfully.
        missing = [
            rank for rank in range(g)
            if not _rank_shard_path(shard_dir, rank).is_file()
        ]
        if missing:
            raise RuntimeError(
                f"score_msa_multi_gpu: missing rank(s) {missing} after spawn join "
                f"(expected shard files for ranks 0..{g - 1})"
            )
        shards = {rank: _load_rank_shard(shard_dir, rank) for rank in range(g)}

    # Reassemble: for each method, concatenate shards in rank order.
    # Use the first non-empty shard to determine method keys (empty shards have
    # the same keys but zero entries, so shards[0] always works).
    methods = list(shards[0].keys())
    result: dict = {m: [] for m in methods}
    for rank in range(g):
        for m in methods:
            result[m].extend(shards[rank][m])

    return result
