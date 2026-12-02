"""Smoke test for scripts/build_mars_index.py."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_build_mars_index_smoke(tmp_path):
    """build_mars_index.py smoke test on 5-seq tmp corpus.

    Writes 5 RNA sequences across 2 .txt files in tmp_path / 'mars_corpus',
    runs scripts/build_mars_index.py, then loads the output NPZ and verifies
    the schema_version and n_seqs fields.
    """
    # Build a 5-seq corpus in 2 files (3 seqs + 2 seqs)
    corpus_dir = tmp_path / "mars_corpus"
    corpus_dir.mkdir()
    file1 = corpus_dir / "batch_00.txt"
    file1.write_text(
        "ACGUACGUACGUACGUACGU\n"
        "GGGGAAAACCCCUUUUACGU\n"
        "UUUUACGUACGUACGUACGU\n"
    )
    file2 = corpus_dir / "batch_01.txt"
    file2.write_text(
        "CCCCGGGGAAAACCCCUUUU\n"
        "AAAACCCCGGGGAAAACCCC\n"
    )

    output_npz = tmp_path / "mars_index.npz"
    script_path = _REPO_ROOT / "scripts" / "build_mars_index.py"

    result = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--mars-corpus", str(corpus_dir),
            "--output", str(output_npz),
            "--k", "15",
        ],
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, (
        f"build_mars_index.py failed with returncode {result.returncode}.\n"
        f"stdout={result.stdout.decode()!r}\n"
        f"stderr={result.stderr.decode()!r}"
    )

    assert output_npz.exists(), f"Output NPZ {output_npz} was not created"

    from nucleicbert.coevolution.mars_index import load
    loaded = load(output_npz)
    meta_raw = loaded["_meta"]
    # load() returns _meta as a parsed dict; handle both formats for robustness
    if isinstance(meta_raw, dict):
        meta = meta_raw
    else:
        meta_str = meta_raw.item() if hasattr(meta_raw, "item") else str(meta_raw)
        meta = json.loads(meta_str)

    assert meta["schema_version"] == "mars-index/1.1", (
        f"Expected schema_version 'mars-index/1.1', got {meta['schema_version']!r}"
    )
    assert meta["n_seqs"] == 5, (
        f"Expected n_seqs == 5, got {meta['n_seqs']}"
    )
