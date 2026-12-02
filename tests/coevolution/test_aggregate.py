"""Tests for nucleicbert.coevolution.aggregate.

Atomic-write tests mirror tests/coevolution/test_baselines_cache.py
(BaseException cleanup shape).
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest


# ----- Fixture helpers -----

_METHODS_DEFAULT = ("logprob", "mutation", "jsd")
_METHODS_WITH_EPISTASIS = ("logprob", "mutation", "jsd", "epistasis")
_BASELINES = ("mi", "dca")
_METRICS = ("spearman_r", "topk_overlap")


def _make_vis_json(methods=_METHODS_DEFAULT, *, with_precision_at_k=False) -> dict:
    """Build a per-family visualization_summary.json shape.

    Layout: vis[method][baseline][metric] = {mean, std}.
    precision_at_k stays top-level-per-method (not per-baseline).
    """
    vis = {}
    for method in methods:
        vis[method] = {}
        for baseline in _BASELINES:
            vis[method][baseline] = {}
            for metric in _METRICS:
                vis[method][baseline][metric] = {"mean": 0.1, "std": 0.05}
        if with_precision_at_k:
            vis[method]["precision_at_k"] = 0.42
    return vis


def _make_metadata_json(
    *, n_seqs_raw=100, n_seqs_filtered=50, msa_length=70, m_eff=42.5,
) -> dict:
    """Build a 6-key metadata.json shape matching prepare.write_metadata."""
    return {
        "n_seqs_raw": n_seqs_raw,
        "n_seqs_filtered": n_seqs_filtered,
        "msa_length": msa_length,
        "gap_cols_removed": 5,
        "m_eff": m_eff,
        "filters": {"min_seqs": 10, "max_gap_frac": 0.5, "max_sequences": 500},
    }


def _write_family(
    output_dir: Path, accession: str, *,
    vis: dict | None = None, meta: dict | None = None,
) -> Path:
    """Create {output_dir}/{accession}/ with optional visualization_summary.json
    and metadata.json. Returns the family dir path."""
    fam = output_dir / accession
    fam.mkdir(parents=True, exist_ok=True)
    if vis is not None:
        (fam / "visualization_summary.json").write_text(json.dumps(vis))
    if meta is not None:
        (fam / "metadata.json").write_text(json.dumps(meta))
    return fam


# ----- Tests -----

def test_build_aggregate_returns_path(tmp_path):
    from nucleicbert.coevolution import build_aggregate_summary
    _write_family(tmp_path, "RF00005", vis=_make_vis_json(), meta=_make_metadata_json())
    result = build_aggregate_summary(tmp_path)
    assert isinstance(result, Path)
    assert result == tmp_path / "_aggregate" / "summary.csv"
    assert result.exists()


def test_csv_header_order(tmp_path):
    from nucleicbert.coevolution import build_aggregate_summary
    _write_family(tmp_path, "RF00005", vis=_make_vis_json(), meta=_make_metadata_json())
    csv_path = build_aggregate_summary(tmp_path)
    first_line = csv_path.read_bytes().split(b"\n", 1)[0]
    assert first_line == (
        b"family,method,baseline,metric,mean,std,"
        b"n_sequences_raw,n_sequences,msa_length,m_eff"
    )


def test_row_count_no_epistasis(tmp_path):
    from nucleicbert.coevolution import build_aggregate_summary
    _write_family(tmp_path, "RF00001", vis=_make_vis_json(), meta=_make_metadata_json())
    _write_family(tmp_path, "RF00005", vis=_make_vis_json(), meta=_make_metadata_json())
    csv_path = build_aggregate_summary(tmp_path)
    rows = csv_path.read_text().strip().split("\n")
    # Header + 2 families x 3 methods x 2 baselines x 2 metrics = 1 + 24
    assert len(rows) == 25
    assert len(rows) - 1 == 2 * 3 * 2 * 2


def test_row_count_with_epistasis(tmp_path):
    from nucleicbert.coevolution import build_aggregate_summary
    _write_family(
        tmp_path, "RF00005",
        vis=_make_vis_json(methods=_METHODS_WITH_EPISTASIS),
        meta=_make_metadata_json(),
    )
    csv_path = build_aggregate_summary(tmp_path)
    rows = csv_path.read_text().strip().split("\n")
    # Header + 1 family x 4 methods x 2 baselines x 2 metrics = 1 + 16
    assert len(rows) == 17
    assert len(rows) - 1 == 1 * 4 * 2 * 2


def test_row_count_mixed_epistasis(tmp_path):
    from nucleicbert.coevolution import build_aggregate_summary
    _write_family(
        tmp_path, "RF00001",
        vis=_make_vis_json(methods=_METHODS_WITH_EPISTASIS),
        meta=_make_metadata_json(),
    )
    _write_family(
        tmp_path, "RF00005",
        vis=_make_vis_json(),  # no epistasis
        meta=_make_metadata_json(),
    )
    csv_path = build_aggregate_summary(tmp_path)
    rows = csv_path.read_text().strip().split("\n")
    # Header + (4 + 3) methods x 2 x 2 = 1 + 28 (epistasis pitfall 3)
    assert len(rows) == 29
    assert len(rows) - 1 == (4 + 3) * 2 * 2


def test_deterministic_row_order(tmp_path):
    from nucleicbert.coevolution import build_aggregate_summary
    # Write in reverse-alphabetical order on disk (creation order != glob order
    # on some filesystems, but sorted() guarantees lexicographic).
    _write_family(tmp_path, "RF00005", vis=_make_vis_json(), meta=_make_metadata_json())
    _write_family(tmp_path, "RF00001", vis=_make_vis_json(), meta=_make_metadata_json())
    csv_path = build_aggregate_summary(tmp_path)
    lines = csv_path.read_text().strip().split("\n")
    data_rows = [line.split(",") for line in lines[1:]]
    # First 12 rows must be RF00001, next 12 must be RF00005
    assert all(row[0] == "RF00001" for row in data_rows[:12])
    assert all(row[0] == "RF00005" for row in data_rows[12:])
    # Inside RF00001, methods must appear in [logprob, mutation, jsd] order
    method_seq = [row[1] for row in data_rows[:12]]
    # Each method appears 4 times (2 baselines x 2 metrics)
    assert method_seq[:4] == ["logprob"] * 4
    assert method_seq[4:8] == ["mutation"] * 4
    assert method_seq[8:12] == ["jsd"] * 4
    # Inside one method, baselines appear in [mi, dca] order
    baseline_seq = [row[2] for row in data_rows[:4]]
    assert baseline_seq == ["mi", "mi", "dca", "dca"]
    # Inside one (method, baseline), metrics appear in [spearman_r, topk_overlap]
    metric_seq = [row[3] for row in data_rows[:2]]
    assert metric_seq == ["spearman_r", "topk_overlap"]


def test_byte_identical_rerun(tmp_path):
    from nucleicbert.coevolution import build_aggregate_summary
    _write_family(tmp_path, "RF00001", vis=_make_vis_json(), meta=_make_metadata_json())
    _write_family(tmp_path, "RF00005", vis=_make_vis_json(), meta=_make_metadata_json())
    csv_path1 = build_aggregate_summary(tmp_path)
    bytes1 = csv_path1.read_bytes()
    csv_path2 = build_aggregate_summary(tmp_path)
    bytes2 = csv_path2.read_bytes()
    assert bytes1 == bytes2


def test_tmp_cleaned_on_write_failure(tmp_path, monkeypatch):
    """Atomic-write contract -- BaseException template from baselines_cache."""
    from nucleicbert.coevolution import aggregate as agg_mod
    from nucleicbert.coevolution import build_aggregate_summary
    _write_family(tmp_path, "RF00005", vis=_make_vis_json(), meta=_make_metadata_json())

    # Monkeypatch csv.writer.writerow inside the aggregate module to raise mid-loop.
    import csv as _csv_module
    real_writer = _csv_module.writer

    class _BoomWriter:
        def __init__(self, *a, **k):
            self._real = real_writer(*a, **k)
            self._n = 0
        def writerow(self, row):
            self._n += 1
            if self._n > 2:
                raise RuntimeError("simulated mid-write failure")
            self._real.writerow(row)

    monkeypatch.setattr(agg_mod.csv, "writer", _BoomWriter)
    with pytest.raises(RuntimeError, match="simulated mid-write failure"):
        build_aggregate_summary(tmp_path)
    assert not (tmp_path / "_aggregate" / "summary.csv").exists()
    assert list((tmp_path / "_aggregate").glob("*.tmp.csv")) == []


def test_tmp_cleaned_on_replace_failure(tmp_path, monkeypatch):
    from nucleicbert.coevolution import build_aggregate_summary
    _write_family(tmp_path, "RF00005", vis=_make_vis_json(), meta=_make_metadata_json())

    real_replace = Path.replace
    def _boom_replace(self, target):
        raise OSError("simulated rename failure")
    monkeypatch.setattr(Path, "replace", _boom_replace)
    with pytest.raises(OSError, match="simulated rename failure"):
        build_aggregate_summary(tmp_path)
    assert not (tmp_path / "_aggregate" / "summary.csv").exists()
    assert list((tmp_path / "_aggregate").glob("*.tmp.csv")) == []


def test_tmp_cleaned_on_keyboard_interrupt(tmp_path, monkeypatch):
    """Proves BaseException catch (not Exception)."""
    from nucleicbert.coevolution import build_aggregate_summary
    _write_family(tmp_path, "RF00005", vis=_make_vis_json(), meta=_make_metadata_json())

    def _boom_replace(self, target):
        raise KeyboardInterrupt()
    monkeypatch.setattr(Path, "replace", _boom_replace)
    with pytest.raises(KeyboardInterrupt):
        build_aggregate_summary(tmp_path)
    assert not (tmp_path / "_aggregate" / "summary.csv").exists()
    assert list((tmp_path / "_aggregate").glob("*.tmp.csv")) == []


def test_raises_on_missing_vis_json(tmp_path):
    """Fail loudly: family dir without visualization_summary.json."""
    from nucleicbert.coevolution import build_aggregate_summary
    _write_family(tmp_path, "RF00005", meta=_make_metadata_json())  # no vis
    with pytest.raises(FileNotFoundError) as exc_info:
        build_aggregate_summary(tmp_path)
    msg = str(exc_info.value)
    assert "RF00005" in msg
    assert "visualization_summary.json" in msg


def test_raises_on_missing_metadata(tmp_path):
    """Fail loudly: family dir without metadata.json."""
    from nucleicbert.coevolution import build_aggregate_summary
    _write_family(tmp_path, "RF00005", vis=_make_vis_json())  # no meta
    with pytest.raises(FileNotFoundError) as exc_info:
        build_aggregate_summary(tmp_path)
    msg = str(exc_info.value)
    assert "RF00005" in msg
    assert "metadata.json" in msg


def test_raises_on_malformed_json(tmp_path):
    """Fail loudly: missing dca key under logprob."""
    from nucleicbert.coevolution import build_aggregate_summary
    bad_vis = _make_vis_json()
    del bad_vis["logprob"]["dca"]  # induce KeyError on logprob.dca path
    _write_family(tmp_path, "RF00005", vis=bad_vis, meta=_make_metadata_json())
    with pytest.raises(ValueError) as exc_info:
        build_aggregate_summary(tmp_path)
    msg = str(exc_info.value)
    assert "RF00005" in msg
    assert "visualization_summary.json" in msg
    assert "logprob.dca" in msg


def test_raises_on_malformed_metadata(tmp_path):
    """Fail loudly: metadata.json missing n_seqs_raw key."""
    from nucleicbert.coevolution import build_aggregate_summary
    bad_meta = _make_metadata_json()
    del bad_meta["n_seqs_raw"]
    _write_family(tmp_path, "RF00005", vis=_make_vis_json(), meta=bad_meta)
    with pytest.raises(ValueError) as exc_info:
        build_aggregate_summary(tmp_path)
    msg = str(exc_info.value)
    assert "RF00005" in msg
    assert "metadata.json" in msg
    assert "n_seqs_raw" in msg


def test_skips_underscore_prefixed_dirs(tmp_path):
    """Directories with names starting with `_` are reserved for tier output."""
    from nucleicbert.coevolution import build_aggregate_summary
    # Pre-existing scratch + aggregate dirs (no JSON files inside)
    (tmp_path / "_aggregate").mkdir()
    (tmp_path / "_scratch").mkdir()
    _write_family(tmp_path, "RF00005", vis=_make_vis_json(), meta=_make_metadata_json())
    csv_path = build_aggregate_summary(tmp_path)
    rows = csv_path.read_text().strip().split("\n")[1:]  # skip header
    # Only RF00005 contributes -- 12 rows
    assert len(rows) == 12
    assert all(row.split(",")[0] == "RF00005" for row in rows)


def test_is_public_api():
    """Contract: build_aggregate_summary in nucleicbert.coevolution.__all__."""
    import nucleicbert.coevolution as ncv
    assert hasattr(ncv, "build_aggregate_summary")
    assert callable(ncv.build_aggregate_summary)
    assert "build_aggregate_summary" in ncv.__all__


def test_aggregate_module_is_torch_free(tmp_path):
    """Importing aggregate.py must not pull torch into sys.modules."""
    code = (
        "import sys\n"
        "import nucleicbert.coevolution.aggregate  # noqa: F401\n"
        "assert 'torch' not in sys.modules, "
        "  f'aggregate.py pulled torch: {[m for m in sys.modules if \"torch\" in m]}'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, (
        f"aggregate.py is not torch-free.\nstderr={result.stderr}"
    )


def test_metadata_columns_use_renamed_csv_names(tmp_path):
    """CSV uses n_sequences_raw / n_sequences,
    metadata.json uses n_seqs_raw / n_seqs_filtered. Rename map verified."""
    from nucleicbert.coevolution import build_aggregate_summary
    _write_family(
        tmp_path, "RF00005",
        vis=_make_vis_json(),
        meta=_make_metadata_json(n_seqs_raw=999, n_seqs_filtered=222, msa_length=77, m_eff=33.5),
    )
    csv_path = build_aggregate_summary(tmp_path)
    rows = csv_path.read_text().strip().split("\n")[1:]
    for row in rows:
        cols = row.split(",")
        # Header: family,method,baseline,metric,mean,std,n_sequences_raw,n_sequences,msa_length,m_eff
        assert cols[6] == "999", f"n_sequences_raw column should map to n_seqs_raw=999, got {cols[6]}"
        assert cols[7] == "222", f"n_sequences column should map to n_seqs_filtered=222, got {cols[7]}"
        assert cols[8] == "77"
        assert cols[9] == "33.5"


# =============================================================================
# Aggregate walker skips *_null-suffixed sibling dirs
# =============================================================================
# The shuffled (null) pass writes its artifacts to `{accession}_null/` sibling
# directories. The tier-level aggregate walker MUST skip these so null-pass
# metrics don't pollute the cross-family summary.csv. Underscore-prefixed
# directories are skipped as well; this test locks the suffix-based skip.

def test_aggregate_skips_null_sibling_dirs(tmp_path):
    """`*_null`-suffixed family dirs are skipped by build_aggregate_summary."""
    from nucleicbert.coevolution import build_aggregate_summary
    # Real family (contributes rows)
    _write_family(tmp_path, "RF00005", vis=_make_vis_json(), meta=_make_metadata_json())
    # Null sibling (must NOT contribute rows)
    _write_family(tmp_path, "RF00005_null", vis=_make_vis_json(), meta=_make_metadata_json())
    csv_path = build_aggregate_summary(tmp_path)
    rows = csv_path.read_text().strip().split("\n")[1:]
    families_in_csv = {row.split(",")[0] for row in rows}
    assert "RF00005" in families_in_csv, (
        "real family RF00005 must appear in aggregate"
    )
    assert "RF00005_null" not in families_in_csv, (
        "shuffled-pass sibling RF00005_null must be skipped by aggregate walker"
    )
    # And the row count matches a single-real-family run (12 rows).
    assert len(rows) == 12, (
        f"expected 12 rows (1 real family × 3 methods × 2 baselines × 2 metrics); "
        f"got {len(rows)}"
    )


# =============================================================================
# build_precision_summary
# =============================================================================
# Helpers `_make_vis_json`, `_make_metadata_json`, `_write_family` are defined
# above and REUSED here verbatim.

def _write_contacts_tsv(fam_dir: Path, pairs: list[tuple[int, int]]) -> Path:
    """Write a contacts.tsv with one ``i\\tj\\n`` line per pair, no header.

    Matches the format written by pipeline._write_contacts_tsv and read by
    _parse_contacts. Zero-byte file is the "no contacts" sentinel.
    """
    path = fam_dir / "contacts.tsv"
    if pairs:
        path.write_text("".join(f"{i}\t{j}\n" for i, j in pairs))
    else:
        path.touch()  # zero-byte -> "no contacts" sentinel
    return path


def test_build_precision_summary_basic(tmp_path):
    """precision.csv schema + row count + k reconstruction."""
    from nucleicbert.coevolution import build_precision_summary
    fam = _write_family(
        tmp_path, "RF00005",
        vis=_make_vis_json(with_precision_at_k=True),
        meta=_make_metadata_json(msa_length=70),
    )
    _write_contacts_tsv(fam, [(0, 5), (1, 7), (2, 8), (3, 9), (4, 10)])
    result = build_precision_summary(tmp_path)
    # Returned path + file existence.
    assert result == tmp_path / "_aggregate" / "precision.csv"
    assert result.is_file()
    # Schema lock: first-line bytes = precision.csv schema.
    first_line = result.read_bytes().split(b"\n", 1)[0]
    assert first_line == b"family,method,precision_at_k,k,n_contacts", (
        f"schema mismatch: {first_line!r}"
    )
    # Row count = one per method in _METHODS_DEFAULT (logprob, mutation, jsd).
    with result.open("r", newline="") as f:
        reader = csv.DictReader(f)
        data_rows = list(reader)
    assert len(data_rows) == 3, (
        f"expected 1 family × 3 methods = 3 rows, got {len(data_rows)}"
    )
    # k = min(msa_length, msa_length*(msa_length-1)//2).
    # msa_length=70 → min(70, 2415) = 70.
    for row in data_rows:
        assert row["family"] == "RF00005"
        assert row["method"] in _METHODS_DEFAULT
        assert row["precision_at_k"] == "0.42", (
            f"precision_at_k must come from vis JSON (0.42), got {row['precision_at_k']!r}"
        )
        assert row["n_contacts"] == "5", (
            f"n_contacts must equal contacts.tsv line count = 5, got {row['n_contacts']!r}"
        )
        assert row["k"] == "70", (
            f"k = min(msa_length=70, 70*69/2)=70, got {row['k']!r}"
        )
    # No .tmp.csv orphan after successful write.
    assert list((tmp_path / "_aggregate").glob("*.tmp.csv")) == []


def test_build_precision_summary_skips_null_siblings(tmp_path):
    """Walker skips *_null-suffixed sibling dirs."""
    from nucleicbert.coevolution import build_precision_summary
    # Real family (contributes rows)
    real = _write_family(
        tmp_path, "RF00005",
        vis=_make_vis_json(with_precision_at_k=True),
        meta=_make_metadata_json(msa_length=70),
    )
    _write_contacts_tsv(real, [(0, 5), (1, 7), (2, 8)])
    # Null sibling (must NOT contribute rows)
    null = _write_family(
        tmp_path, "RF00005_null",
        vis=_make_vis_json(with_precision_at_k=True),
        meta=_make_metadata_json(msa_length=70),
    )
    _write_contacts_tsv(null, [(0, 5), (1, 7), (2, 8)])
    csv_path = build_precision_summary(tmp_path)
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    families_in_csv = {row["family"] for row in rows}
    assert "RF00005" in families_in_csv, (
        "real family RF00005 must appear in precision.csv"
    )
    assert "RF00005_null" not in families_in_csv, (
        "shuffled-pass sibling RF00005_null must be skipped"
    )
    assert len(rows) == 3, (
        f"expected 3 rows (1 real family × 3 methods), got {len(rows)}"
    )


def test_build_precision_summary_missing_contacts_zero_rows(tmp_path):
    """Family without precision_at_k contributes ZERO rows (header-only CSV)."""
    from nucleicbert.coevolution import build_precision_summary
    # Family has no precision_at_k in vis JSON (pipeline omits key when contacts is None)
    # AND no contacts.tsv (or zero-byte contacts.tsv).
    fam = _write_family(
        tmp_path, "RF00005",
        vis=_make_vis_json(with_precision_at_k=False),
        meta=_make_metadata_json(msa_length=70),
    )
    # Zero-byte contacts.tsv (no contacts sentinel).
    _write_contacts_tsv(fam, [])
    csv_path = build_precision_summary(tmp_path)
    assert csv_path.is_file()
    content = csv_path.read_text()
    lines = content.strip().split("\n")
    # Header-only file (1 line).
    assert len(lines) == 1, (
        f"family without precision_at_k must contribute ZERO rows; got {len(lines)} lines"
    )
    assert lines[0] == "family,method,precision_at_k,k,n_contacts", (
        f"header-only precision.csv must still carry the precision schema, got {lines[0]!r}"
    )


def test_build_precision_summary_schema_column_order(tmp_path):
    """precision.csv first-line bytes match EXACT schema; _PRECISION_HEADER exported."""
    from nucleicbert.coevolution import build_precision_summary
    from nucleicbert.coevolution.aggregate import _PRECISION_HEADER
    fam = _write_family(
        tmp_path, "RF00005",
        vis=_make_vis_json(with_precision_at_k=True),
        meta=_make_metadata_json(msa_length=70),
    )
    _write_contacts_tsv(fam, [(0, 5), (1, 7), (2, 8)])
    csv_path = build_precision_summary(tmp_path)
    first_line = csv_path.read_bytes().split(b"\n", 1)[0]
    assert first_line == b"family,method,precision_at_k,k,n_contacts", (
        f"schema lock: {first_line!r}"
    )
    # _PRECISION_HEADER constant must be exported for aggregate_plots to import.
    assert _PRECISION_HEADER == (
        "family", "method", "precision_at_k", "k", "n_contacts",
    ), (
        f"_PRECISION_HEADER byte-order drift detected, got {_PRECISION_HEADER!r}"
    )


# =============================================================================
# _METHOD_ORDER 5-tuple + ensemble rows in tier-level CSVs
# =============================================================================


def _make_vis_json_with_ensemble(*, with_precision_at_k=False) -> dict:
    """Build a per-family vis JSON with the 5-method canonical set including ensemble.

    Mirrors `_make_vis_json` but adds the ensemble entry alongside logprob /
    mutation / jsd. Locks the schema-invariant ensemble ordering.
    """
    methods = ("logprob", "mutation", "jsd", "ensemble")
    vis = {}
    for method in methods:
        vis[method] = {}
        for baseline in _BASELINES:
            vis[method][baseline] = {}
            for metric in _METRICS:
                vis[method][baseline][metric] = {"mean": 0.1, "std": 0.05}
        if with_precision_at_k:
            vis[method]["precision_at_k"] = 0.42
    return vis


def test_method_order_includes_ensemble():
    """_METHOD_ORDER is the 5-tuple ending in 'ensemble'."""
    from nucleicbert.coevolution.aggregate import _METHOD_ORDER

    assert _METHOD_ORDER == (
        "logprob", "mutation", "jsd", "epistasis", "ensemble",
    ), (
        f"_METHOD_ORDER must be the 5-tuple "
        f"('logprob', 'mutation', 'jsd', 'epistasis', 'ensemble'); "
        f"got {_METHOD_ORDER!r}"
    )
    assert len(_METHOD_ORDER) == 5
    assert _METHOD_ORDER[-1] == "ensemble", (
        "'ensemble' must occupy the rightmost slot for downstream consumers"
    )


def test_aggregate_includes_ensemble_row(tmp_path):
    """build_aggregate_summary emits ensemble rows in summary.csv."""
    from nucleicbert.coevolution import build_aggregate_summary

    _write_family(
        tmp_path, "RF00005",
        vis=_make_vis_json_with_ensemble(),
        meta=_make_metadata_json(),
    )
    csv_path = build_aggregate_summary(tmp_path)
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    methods_seen = {row["method"] for row in rows}
    assert "ensemble" in methods_seen, (
        f"ensemble rows must appear in summary.csv; got methods={methods_seen}"
    )
    # Ensemble rows come AFTER logprob/mutation/jsd
    # for the same family — verify the rightmost-slot ordering invariant.
    method_seq = [row["method"] for row in rows if row["family"] == "RF00005"]
    if "ensemble" in method_seq and "logprob" in method_seq:
        assert method_seq.index("ensemble") > method_seq.index("logprob"), (
            f"ensemble rows must come AFTER logprob within a family; "
            f"got order={method_seq}"
        )


def test_precision_includes_ensemble_row(tmp_path):
    """build_precision_summary emits ensemble row when contacts present."""
    from nucleicbert.coevolution import build_precision_summary

    fam = _write_family(
        tmp_path, "RF00005",
        vis=_make_vis_json_with_ensemble(with_precision_at_k=True),
        meta=_make_metadata_json(msa_length=70),
    )
    _write_contacts_tsv(fam, [(0, 5), (1, 7), (2, 8)])
    csv_path = build_precision_summary(tmp_path)
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    methods_seen = {row["method"] for row in rows}
    assert "ensemble" in methods_seen, (
        f"ensemble row must appear in precision.csv; got methods={methods_seen}"
    )
    # The ensemble precision value comes verbatim from the vis JSON (0.42).
    ensemble_rows = [row for row in rows if row["method"] == "ensemble"]
    assert len(ensemble_rows) == 1, (
        f"expected exactly 1 ensemble row; got {len(ensemble_rows)}"
    )
    assert ensemble_rows[0]["precision_at_k"] == "0.42", (
        f"precision_at_k must come from vis JSON (0.42); "
        f"got {ensemble_rows[0]['precision_at_k']!r}"
    )


# =============================================================================
# build_novel_subset_summary
# =============================================================================

def _make_family_dir(parent: Path, name: str, distances: list[float]) -> Path:
    """Create a minimal family dir with training_similarity.csv and per-seq metric CSVs.

    Writes the files needed by build_novel_subset_summary:
    - training_similarity.csv: sequence_idx, distance_to_nearest_mars_seq
    - spearman_r.csv: long/tidy (sequence_idx, method, baseline, value) -- 3 methods x 2 baselines
    - topk_overlap.csv: same shape
    - metadata.json: n_seqs_filtered etc.
    - visualization_summary.json: per-baseline nested schema
    """
    fam = parent / name
    fam.mkdir(parents=True, exist_ok=True)
    n = len(distances)

    # training_similarity.csv
    rows = [{"sequence_idx": i, "distance_to_nearest_mars_seq": d} for i, d in enumerate(distances)]
    _write_csv(fam / "training_similarity.csv", ["sequence_idx", "distance_to_nearest_mars_seq"], rows)

    # per-seq metric CSVs: long/tidy (sequence_idx, method, baseline, value)
    for metric in ("spearman_r", "topk_overlap"):
        metric_rows = []
        for method in ("logprob", "mutation", "jsd"):
            for baseline in ("mi", "dca"):
                for i in range(n):
                    metric_rows.append({
                        "sequence_idx": i, "method": method,
                        "baseline": baseline, "value": 0.5,
                    })
        _write_csv(
            fam / f"{metric}.csv",
            ["sequence_idx", "method", "baseline", "value"],
            metric_rows,
        )

    # metadata.json
    (fam / "metadata.json").write_text(json.dumps({
        "n_seqs_raw": n, "n_seqs_filtered": n, "msa_length": 70,
        "gap_cols_removed": 0, "m_eff": float(n),
        "filters": {"min_seqs": 1, "max_gap_frac": 1.0, "max_sequences": 500},
    }))

    # visualization_summary.json (per-baseline nested)
    vis = {}
    for method in ("logprob", "mutation", "jsd"):
        vis[method] = {}
        for baseline in ("mi", "dca"):
            vis[method][baseline] = {
                "spearman_r": {"mean": 0.5, "std": 0.1},
                "topk_overlap": {"mean": 0.3, "std": 0.05},
            }
    (fam / "visualization_summary.json").write_text(json.dumps(vis))

    return fam


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    """Write a CSV file with given fieldnames and rows."""
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_build_novel_subset_summary_walker(tmp_path):
    """build_novel_subset_summary skips *_null and _aggregate dirs, walks real families."""
    from nucleicbert.coevolution.aggregate import build_novel_subset_summary

    # RF00001 and RF00005: real family dirs
    _make_family_dir(tmp_path, "RF00001", [0.1, 0.4, 0.8])  # mixed distances
    _make_family_dir(tmp_path, "RF00005", [0.2, 0.5, 0.7])  # mixed distances
    # RF00005_null: must be skipped (*_null skip rule)
    _make_family_dir(tmp_path, "RF00005_null", [0.1, 0.2])
    # _aggregate: must be skipped (leading underscore)
    agg_dir = tmp_path / "_aggregate"
    agg_dir.mkdir()

    build_novel_subset_summary(tmp_path, threshold=0.3)

    novel_csv = tmp_path / "_aggregate" / "novel_subset_metrics.csv"
    assert novel_csv.exists(), (
        "_aggregate/novel_subset_metrics.csv must be written by build_novel_subset_summary"
    )

    with novel_csv.open() as f:
        rows = list(csv.DictReader(f))

    families_seen = {row["family"] for row in rows}
    assert families_seen == {"RF00001", "RF00005"}, (
        f"Only real families must appear; RF00005_null and _aggregate must be skipped. "
        f"Got: {families_seen}"
    )


def test_novel_subset_summary_schema(tmp_path):
    """novel_subset_metrics.csv has the exact 7-column schema."""
    from nucleicbert.coevolution.aggregate import build_novel_subset_summary

    _make_family_dir(tmp_path, "RF00001", [0.1, 0.4, 0.8])
    _make_family_dir(tmp_path, "RF00005", [0.2, 0.5, 0.7])

    build_novel_subset_summary(tmp_path, threshold=0.3)

    novel_csv = tmp_path / "_aggregate" / "novel_subset_metrics.csv"
    assert novel_csv.exists(), "_aggregate/novel_subset_metrics.csv must be written"
    with novel_csv.open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames

    # Schema lock
    assert fieldnames == [
        "family", "method", "metric", "value", "n_novel", "n_total", "threshold",
    ], (
        f"Schema lock: fieldnames must be exactly "
        f"['family', 'method', 'metric', 'value', 'n_novel', 'n_total', 'threshold'], "
        f"got {fieldnames}"
    )

    from nucleicbert.coevolution.aggregate import _METHOD_ORDER  # must exist
    valid_methods = set(_METHOD_ORDER)

    for row in rows:
        assert int(row["n_novel"]) >= 0, f"n_novel must be >= 0, got {row['n_novel']!r}"
        assert int(row["n_total"]) >= 1, f"n_total must be >= 1, got {row['n_total']!r}"
        assert float(row["threshold"]) == pytest.approx(0.3), (
            f"threshold must be 0.3, got {row['threshold']!r}"
        )
    methods_in_csv = {row["method"] for row in rows}
    assert methods_in_csv.issubset(valid_methods), (
        f"Methods must be a subset of _METHOD_ORDER; got extra: {methods_in_csv - valid_methods}"
    )


def test_novel_subset_summary_zero_novel_empty_value(tmp_path):
    """Families with n_novel==0 write empty-string value (NOT 'nan', NOT dropped).

    n_novel==0 must NOT crash and must NOT silently drop the family.
    """
    from nucleicbert.coevolution.aggregate import build_novel_subset_summary

    # RF00001: all distances < 0.3, so n_novel==0 at threshold=0.3
    _make_family_dir(tmp_path, "RF00001", [0.1, 0.15, 0.2])
    # RF00005: mixed distances, n_novel > 0
    _make_family_dir(tmp_path, "RF00005", [0.1, 0.5, 0.8])

    build_novel_subset_summary(tmp_path, threshold=0.3)

    novel_csv = tmp_path / "_aggregate" / "novel_subset_metrics.csv"
    assert novel_csv.exists(), "_aggregate/novel_subset_metrics.csv must be written"
    with novel_csv.open() as f:
        rows = list(csv.DictReader(f))

    rf00001_rows = [r for r in rows if r["family"] == "RF00001"]
    assert len(rf00001_rows) > 0, (
        "RF00001 rows must NOT be silently dropped when n_novel==0"
    )
    for row in rf00001_rows:
        assert row["value"] == "", (
            f"n_novel==0 must produce empty-string value (NOT 'nan', NOT 'None'); "
            f"got {row['value']!r}"
        )
        assert int(row["n_novel"]) == 0, (
            f"n_novel must be 0 for RF00001; got {row['n_novel']!r}"
        )
        assert int(row["n_total"]) == 3, (
            f"n_total must be 3 for RF00001; got {row['n_total']!r}"
        )

    # At least one RF00005 row must have non-empty value (n_novel > 0)
    rf00005_rows = [r for r in rows if r["family"] == "RF00005"]
    assert len(rf00005_rows) > 0, "RF00005 rows must be present"
    non_empty_rf00005 = [r for r in rf00005_rows if r["value"] != ""]
    assert len(non_empty_rf00005) > 0, (
        "At least one RF00005 row must have non-empty value when n_novel > 0"
    )
