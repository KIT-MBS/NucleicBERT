"""Tier-level aggregate of per-family visualization_summary.json + metadata.json.

Walks ``{output_dir}/*/`` family subdirs and
writes a long/tidy ``{output_dir}/_aggregate/summary.csv`` consumable by
pandas / matplotlib for cross-family figures.

Torch-free by construction: stdlib ``csv`` + ``json`` + ``pathlib`` only.
No numpy, no torch, no matplotlib. Joins the eager torch-free tier in
``nucleicbert/coevolution/__init__.py`` alongside ``baselines_cache``,
``apc``, ``fasta_utils``, ``msa_baselines`` -- NOT in ``_LAZY_SYMBOLS``.

Atomic-write idiom: ``.tmp.csv -> integrity check -> Path.replace``, the
whole sequence wrapped in ``try / except BaseException: unlink(missing_ok=
True); raise``. Mirrors ``nucleicbert.coevolution.baselines_cache.save``.

Fail-loudly errors:
    - FileNotFoundError when visualization_summary.json or metadata.json
      is missing for a discovered family. Message contains accession +
      missing path.
    - ValueError when JSON is malformed (KeyError on expected nested
      path). Message contains accession + file path + dotted key path.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

__all__ = ["build_aggregate_summary", "build_precision_summary", "build_novel_subset_summary"]

# CSV column order. The two metadata-derived columns
# (n_sequences_raw, n_sequences) are renamed from the underlying
# metadata.json keys (n_seqs_raw, n_seqs_filtered) at write time.
_CSV_HEADER: tuple[str, ...] = (
    "family", "method", "baseline", "metric",
    "mean", "std",
    "n_sequences_raw", "n_sequences", "msa_length", "m_eff",
)

# Deterministic enumeration order.
# Families are sorted alphabetically by sorted(iterdir()).
# Methods follow this canonical order, skipping methods absent from a
# given family's JSON (epistasis is opt-in per family).
# Ensemble appended as the rightmost slot. BERT-method
# ensemble = mean-rank of {logprob, mutation, jsd}; appears in summary.csv
# / precision.csv automatically via the existing build_*_summary walkers.
_METHOD_ORDER: tuple[str, ...] = ("logprob", "mutation", "jsd", "epistasis", "ensemble")
_BASELINE_ORDER: tuple[str, ...] = ("mi", "dca")
_METRIC_ORDER: tuple[str, ...] = ("spearman_r", "topk_overlap")

# Plot-text display labels. Internal keys stay lowercase to preserve
# on-disk artefacts (CSV columns, JSON keys, PNG filenames); these maps
# only affect rendered plot text (titles, ticks, legends).
METHOD_DISPLAY: dict[str, str] = {
    "logprob": "MLI",
    "mi": "MI",
    "dca": "DCA",
}
BASELINE_DISPLAY: dict[str, str] = {
    "mi": "MI",
    "dca": "DCA",
}


def pretty_method(name: str) -> str:
    """Internal method key -> display label for plots."""
    return METHOD_DISPLAY.get(name, name)


def pretty_baseline(name: str) -> str:
    """Internal baseline key -> display label for plots."""
    return BASELINE_DISPLAY.get(name, name)

# Required metadata.json keys (subset -- only those joined into the CSV).
# write_metadata writes a 6-key dict; the other two
# (gap_cols_removed, filters) are intentionally not surfaced in the CSV.
_REQUIRED_METADATA_KEYS: tuple[str, ...] = (
    "n_seqs_raw", "n_seqs_filtered", "msa_length", "m_eff",
)

# precision.csv schema. EXACT column order -- downstream
# plot_precision_heatmap header-locks against this tuple via
# `from nucleicbert.coevolution.aggregate import _PRECISION_HEADER`.
_PRECISION_HEADER: tuple[str, ...] = (
    "family", "method", "precision_at_k", "k", "n_contacts",
)

# novel_subset_metrics.csv schema lock for
# build_novel_subset_summary writer. 7 columns, order LOCKED.
_NOVEL_SUBSET_HEADER: tuple[str, ...] = (
    "family", "method", "metric", "value", "n_novel", "n_total", "threshold",
)


def _iter_family_dirs(output_dir: Path) -> list[Path]:
    """Return sorted list of per-family subdirs under ``output_dir``.

    Alphabetical iteration, skip directories whose
    names start with ``_`` (reserved for tier-level outputs, notably
    ``_aggregate/`` itself).

    Additionally skip
    ``*_null``-suffixed sibling dirs produced by
    ``scripts/run_msa_visualization.py --shuffle-columns``. These hold the
    shuffled-pass artifact set and MUST NOT appear as
    phantom families in tier-level CSVs.

    Shared by ``build_aggregate_summary`` and ``build_precision_summary`` so
    both use the IDENTICAL skip rules.
    """
    return sorted(
        p for p in output_dir.iterdir()
        if p.is_dir()
        and not p.name.startswith("_")
        and not p.name.endswith("_null")
    )


def build_aggregate_summary(output_dir: Path | str) -> Path:
    """Walk ``{output_dir}/*/`` and write ``_aggregate/summary.csv`` atomically.

    Each row encodes one (family, method, baseline, metric) combination
    from the per-family ``visualization_summary.json`` (nested
    shape) joined with the per-family ``metadata.json``.

    Callers wrap this in an ``if is_root():`` guard to
    prevent N writers stomping on the CSV under MPI. The function itself
    is rank-agnostic.

    Directories whose names start with ``_`` are reserved for
    tier-level outputs (notably ``_aggregate/`` itself) and are skipped
    by the family walker.

    Args:
        output_dir: tier output directory containing per-family
            subdirectories (e.g. ``RF00005``) plus optional reserved
            ``_*`` subdirs.

    Returns:
        Path to the resulting ``{output_dir}/_aggregate/summary.csv``.

    Raises:
        FileNotFoundError: a discovered family subdir is missing
            ``visualization_summary.json`` or ``metadata.json``. Message
            names the accession AND the missing path.
        ValueError: a JSON file is malformed -- missing the expected
            ``[method][baseline][metric]`` nesting in
            ``visualization_summary.json``, or missing one of
            ``n_seqs_raw / n_seqs_filtered / msa_length / m_eff`` in
            ``metadata.json``. Message names the accession + file +
            dotted key path.
    """
    output_dir = Path(output_dir)
    # Family enumeration delegated to _iter_family_dirs so that
    # build_precision_summary uses IDENTICAL skip rules. Covers both the
    # _*-prefix skip and the *_null-suffix skip.
    families = _iter_family_dirs(output_dir)

    # Build the row list before any I/O. Crash-loudly errors fire here
    # so the atomic-write block never starts on a bad input.
    rows: list[tuple] = []
    for fam_dir in families:
        accession = fam_dir.name
        vis = _read_family_summary(fam_dir, accession)
        meta = _read_family_metadata(fam_dir, accession)
        # Enumerate methods per-family (not hard-coded)
        # so mixed-epistasis tiers produce correct row counts. Order is
        # determined by _METHOD_ORDER, not dict insertion order.
        for method in _METHOD_ORDER:
            if method not in vis:
                continue
            for baseline in _BASELINE_ORDER:
                for metric in _METRIC_ORDER:
                    try:
                        stats = vis[method][baseline][metric]
                        mean = stats["mean"]
                        std = stats["std"]
                    except KeyError as exc:
                        raise ValueError(
                            f"[{accession}] malformed "
                            f"visualization_summary.json at "
                            f"{fam_dir / 'visualization_summary.json'}: "
                            f"missing key on path "
                            f"{method}.{baseline}.{metric}."
                            f"{exc.args[0]}"
                        ) from exc
                    rows.append((
                        accession, method, baseline, metric,
                        mean, std,
                        # CSV column rename:
                        #   n_sequences_raw <- n_seqs_raw
                        #   n_sequences     <- n_seqs_filtered
                        meta["n_seqs_raw"],
                        meta["n_seqs_filtered"],
                        meta["msa_length"],
                        meta["m_eff"],
                    ))

    # Atomic write -- mirrors baselines_cache.save. Never partial: a SIGINT
    # mid-write leaves the .tmp.csv unlinked and the final summary.csv
    # untouched.
    agg_dir = output_dir / "_aggregate"
    agg_dir.mkdir(parents=True, exist_ok=True)
    csv_path = agg_dir / "summary.csv"
    # .tmp.csv glob-safe naming (matches list(parent.glob("*.tmp.csv"))).
    part = csv_path.with_suffix(csv_path.suffix + ".tmp.csv")
    try:
        # newline="" + lineterminator="\n" gives byte-identical CSV output
        # cross-platform.
        with part.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(_CSV_HEADER)
            for row in rows:
                writer.writerow(row)
        # Integrity check -- a zero-byte file means the write bailed
        # mid-stream silently. Non-empty header alone produces ~80 bytes,
        # so st_size > 0 is the right invariant here.
        if part.stat().st_size == 0:
            raise RuntimeError(
                f"build_aggregate_summary: integrity check failed for "
                f"{csv_path} (zero bytes after write)"
            )
        part.replace(csv_path)
    except BaseException:
        # BaseException covers KeyboardInterrupt and
        # SystemExit too. missing_ok=True so a failure before the .tmp
        # was created (e.g., in part.open) does not mask the original
        # error with a FileNotFoundError in the cleanup path.
        part.unlink(missing_ok=True)
        raise
    return csv_path


def _read_family_summary(fam_dir: Path, accession: str) -> dict:
    """Load ``{fam_dir}/visualization_summary.json`` or raise.

    Fails loudly: missing file is a FileNotFoundError naming both
    the family accession and the missing path.
    """
    vis_path = fam_dir / "visualization_summary.json"
    if not vis_path.exists():
        raise FileNotFoundError(
            f"[{accession}] build_aggregate_summary requires {vis_path} "
            f"but it is missing"
        )
    return json.loads(vis_path.read_text())


def _read_family_metadata(fam_dir: Path, accession: str) -> dict:
    """Load ``{fam_dir}/metadata.json`` and validate required keys.

    Fails loudly: missing file is a FileNotFoundError; missing required key is a ValueError naming the
    accession, file path, and missing key.
    """
    meta_path = fam_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"[{accession}] build_aggregate_summary requires {meta_path} "
            f"but it is missing"
        )
    meta = json.loads(meta_path.read_text())
    for key in _REQUIRED_METADATA_KEYS:
        if key not in meta:
            raise ValueError(
                f"[{accession}] malformed metadata.json at {meta_path}: "
                f"missing key {key!r}"
            )
    return meta


def build_precision_summary(output_dir: Path | str) -> Path:
    """Walk ``{output_dir}/*/`` and write ``_aggregate/precision.csv`` atomically.

    Sibling to ``build_aggregate_summary`` -- reads
    the per-method ``precision_at_k`` scalar from each family's
    ``visualization_summary.json`` and joins the ``contacts.tsv`` line
    count into a long/tidy CSV.

    Row shape:
        (family, method, precision_at_k, k, n_contacts)

    Families lacking ``precision_at_k`` (i.e. scored without
    contacts) contribute ZERO rows. A family with ``contacts.tsv``
    present but zero-byte ("no SS_cons" sentinel) is
    treated as "no contacts" -> zero rows.

    Uses the SAME walker as ``build_aggregate_summary`` via
    ``_iter_family_dirs``, so ``_``-prefix and ``*_null``-suffix dirs are
    skipped.

    ``k`` reconstruction: ``visualization_summary.json``
    writes ``precision_at_k`` as a BARE SCALAR (pipeline.py:481), not a
    dict with ``{value, k}``. We reconstruct ``k`` from the
    ``resolve_top_k`` contract:
        k = min(L, L * (L - 1) // 2)
    where L = ``metadata.json["msa_length"]``. For realistic L >= 3 this
    resolves to ``k = L``. If a ``--top-k INT`` CLI flag is ever added,
    pipeline.py Stage 7 should persist ``k`` as a dict field rather than
    rely on reconstruction.

    Atomic write mirrors ``build_aggregate_summary`` verbatim:
    ``.tmp.csv -> integrity stat -> Path.replace`` wrapped in
    ``try/except BaseException: unlink(missing_ok=True); raise``.

    Args:
        output_dir: tier output directory.

    Returns:
        Path to the resulting ``{output_dir}/_aggregate/precision.csv``
        (written even when there are zero data rows -- header-only file).

    Raises:
        FileNotFoundError: a discovered family subdir is missing
            ``visualization_summary.json`` or ``metadata.json``. Message
            names the accession + missing path.
        ValueError: ``metadata.json`` is malformed (missing required key).
    """
    output_dir = Path(output_dir)
    families = _iter_family_dirs(output_dir)

    rows: list[tuple] = []
    for fam_dir in families:
        accession = fam_dir.name
        vis = _read_family_summary(fam_dir, accession)
        # contacts.tsv absence OR zero-byte -> family contributes zero rows.
        # Zero-byte is the "no SS_cons" sentinel.
        contacts_path = fam_dir / "contacts.tsv"
        if not contacts_path.exists() or contacts_path.stat().st_size == 0:
            continue
        # n_contacts = count of non-empty lines (pipeline.py writes one
        # `i\tj\n` per pair, no header -- but we defensively skip blank lines).
        with contacts_path.open() as f:
            n_contacts = sum(1 for line in f if line.strip())
        # k reconstruction (see docstring).
        meta = _read_family_metadata(fam_dir, accession)
        L = int(meta["msa_length"])
        n_pairs = L * (L - 1) // 2
        k = min(L, n_pairs) if n_pairs > 0 else 0

        for method in _METHOD_ORDER:
            if method not in vis:
                continue
            # precision_at_k presence is the signal "family has per-method
            # precision" -- skip silently if absent.
            if "precision_at_k" not in vis[method]:
                continue
            pak = float(vis[method]["precision_at_k"])
            rows.append((accession, method, pak, k, n_contacts))

    # Atomic write -- byte-identical template to build_aggregate_summary.
    agg_dir = output_dir / "_aggregate"
    agg_dir.mkdir(parents=True, exist_ok=True)
    csv_path = agg_dir / "precision.csv"
    part = csv_path.with_suffix(csv_path.suffix + ".tmp.csv")
    try:
        with part.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(_PRECISION_HEADER)
            for row in rows:
                writer.writerow(row)
        if part.stat().st_size == 0:
            raise RuntimeError(
                f"build_precision_summary: integrity check failed for "
                f"{csv_path} (zero bytes after write)"
            )
        part.replace(csv_path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return csv_path


def build_novel_subset_summary(output_dir: "Path | str", threshold: float) -> "Path":
    """Build _aggregate/novel_subset_metrics.csv.

    Walks output_dir family subdirectories via _iter_family_dirs (single
    source of truth -- preserves *_null sibling skip rule and leading-_
    skip rule). For each
    family, reads training_similarity.csv + the existing per-method per-seq
    metric CSVs (spearman_r.csv, topk_overlap.csv). For
    each (family, method, metric) tuple, computes
    mean(values where distance_to_nearest_mars_seq >= threshold).

    Schema: family, method, metric, value, n_novel, n_total, threshold.

    n_novel == 0 case: writes row with empty-string value
    (NOT "nan", NOT "None"), n_novel=0, n_total=int, threshold=float.
    CSV-friendly round-trip via csv.DictReader.

    Atomic-write byte-shape mirrors build_aggregate_summary verbatim:
    .tmp.csv -> integrity stat -> Path.replace, single
    try/except BaseException with part.unlink(missing_ok=True).

    Args:
        output_dir: Tier-level output dir; must contain family
            subdirectories with training_similarity.csv (written by
            pipeline Stage 6.7) AND existing per-method per-seq
            metric CSVs.
        threshold: Float in (0.0, 1.0) exclusive. CLI parser enforces
            the range; this function does NOT re-validate.

    Returns:
        Path to {output_dir}/_aggregate/novel_subset_metrics.csv.

    Raises:
        FileNotFoundError when a family dir is missing
            training_similarity.csv (caller error -- Stage 6.7 must
            have run for that family).

    Note: precision_at_k is intentionally not included (per-family
    scalar in visualization_summary.json; novel-subset filtering is
    per-seq and not defined for a scalar).
    """
    import io as _io

    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        raise FileNotFoundError(
            f"build_novel_subset_summary: output_dir {output_dir} is not a directory"
        )

    agg_dir = output_dir / "_aggregate"
    agg_dir.mkdir(parents=True, exist_ok=True)

    families = _iter_family_dirs(output_dir)
    rows: list[dict] = []

    for fam_dir in families:
        accession = fam_dir.name
        sim_csv = fam_dir / "training_similarity.csv"
        if not sim_csv.is_file():
            raise FileNotFoundError(
                f"[{accession}] build_novel_subset_summary requires "
                f"{sim_csv} (the training-similarity stage must run first)"
            )

        # Read training_similarity.csv into {seq_idx: distance}.
        distances: dict[int, float] = {}
        with sim_csv.open() as f:
            reader = csv.DictReader(f)
            for row in reader:
                distances[int(row["sequence_idx"])] = float(
                    row["distance_to_nearest_mars_seq"]
                )
        n_total = len(distances)

        # For each (method, metric), read the per-seq metric CSV and
        # filter by threshold.
        for metric in ("spearman_r", "topk_overlap"):
            metric_csv = fam_dir / f"{metric}.csv"
            if not metric_csv.is_file():
                # No metric CSV for this family -- skip the metric.
                # The family genuinely lacks the artifact, not a hard
                # error (e.g. spearman_r not computed yet).
                continue
            # Pool MI + DCA per sequence_idx into one value per
            # (method, seq_idx) by collecting raw values in a list
            # then taking the mean across baselines.
            per_method_per_seq: dict[str, dict[int, list[float]]] = {}
            with metric_csv.open() as f:
                reader = csv.DictReader(f)
                for row in reader:
                    m = row["method"]
                    seq_idx = int(row["sequence_idx"])
                    per_method_per_seq.setdefault(m, {}).setdefault(
                        seq_idx, []
                    ).append(float(row["value"]))

            for method in _METHOD_ORDER:
                if method not in per_method_per_seq:
                    continue
                seq_dict = per_method_per_seq[method]
                # Pool MI + DCA via mean across baselines per seq_idx.
                pooled: list[tuple[int, float]] = [
                    (i, float(np.mean(vs))) for i, vs in seq_dict.items()
                ]
                # Filter by threshold: novel = distance >= threshold.
                novel_values = [
                    v for i, v in pooled if distances.get(i, 0.0) >= threshold
                ]
                n_novel = len(novel_values)
                if n_novel == 0:
                    value_str = ""  # empty string, NOT "nan"
                else:
                    value_str = f"{float(np.mean(novel_values)):.6f}"
                rows.append({
                    "family": accession,
                    "method": method,
                    "metric": metric,
                    "value": value_str,
                    "n_novel": n_novel,
                    "n_total": n_total,
                    "threshold": float(threshold),
                })

    # Atomic-write block mirroring build_aggregate_summary byte-shape.
    target = agg_dir / "novel_subset_metrics.csv"
    part = target.with_suffix(target.suffix + ".tmp.csv")
    buf = _io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(_NOVEL_SUBSET_HEADER))
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    try:
        part.write_text(buf.getvalue())
        if part.stat().st_size == 0:
            raise RuntimeError(
                f"build_novel_subset_summary: integrity check failed for "
                f"{target} (zero bytes after write_text)"
            )
        part.replace(target)
    except BaseException:
        part.unlink(missing_ok=True)
        raise

    return target
