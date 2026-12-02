#!/usr/bin/env python3
"""Re-render paper figure 3 panels (b) and (c) with matched canvas geometry.

Both PDFs are written with identical figsize and identical axes positioning
so LaTeX's per-PDF scaling factor is the same. No MLI/MI/DCA computation;
loads pre-aggregated CSVs from --src-dir.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_cross_family_metrics import (  # noqa: E402
    _per_seq_mars_scatter,
    _violin,
)

# Methods to include in the paper figure. ``jsd`` is intentionally excluded
# (decision: paper reports only logprob-based MLI vs. MSA baselines).
PAPER_METHODS = ("random", "logprob", "mi", "dca")

# Geometry shared by both panels. AXES_RECT is generous at the bottom so the
# 30°-rotated x-tick labels in the violin (panel c) are not clipped; panel b
# uses the same rect for byte-for-byte canvas + axes alignment in LaTeX.
FIGSIZE = (7.0, 5.0)
AXES_RECT = (0.105, 0.205, 0.875, 0.770)

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "paper" / "figs"


def _make_fig() -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_axes(AXES_RECT)
    return fig, ax


def _set_ylabel_with_arrow(ax: plt.Axes, metric: str) -> None:
    # One single y-label combining metric name and "higher is better" arrow,
    # pinned to a fixed axes-fraction position so widening tick labels in (c)
    # don't shift its on-page x coordinate relative to (b).
    ax.set_ylabel(
        f"{metric}    " + r"$\longrightarrow$ higher is better",
        fontsize=9,
    )
    ax.yaxis.set_label_coords(-0.075, 0.5)


def render_violin_ef(df_full: pd.DataFrame, out_dir: Path) -> Path:
    methods = [m for m in PAPER_METHODS if m in df_full.method.unique()]
    fig, ax = _make_fig()
    _violin(ax, df_full, "EF", methods)
    _set_ylabel_with_arrow(ax, "EF")
    out_path = out_dir / "violin_EF.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def render_per_seq_topl(
    df_full: pd.DataFrame, df_ps_full: pd.DataFrame, out_dir: Path,
) -> Path:
    methods = [
        m for m in PAPER_METHODS
        if m in df_ps_full.method.unique() or m in df_full.method.unique()
    ]
    fig, ax = _make_fig()
    handles, labels = _per_seq_mars_scatter(
        ax, df_ps_full, df_full, "TopL", methods,
    )
    ax.legend(handles, labels, loc="best", fontsize=7, frameon=True, ncol=2)
    ax.set_xlabel("Jaccard index to nearest training sequence")
    _set_ylabel_with_arrow(ax, "TopL")
    out_path = out_dir / "metric_vs_mars_TopL_per_seq.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    fam_csv = args.src_dir / "per_family_metrics.csv"
    ps_csv = args.src_dir / "per_seq_metrics.csv"
    if not fam_csv.exists() or not ps_csv.exists():
        print(f"Missing inputs under {args.src_dir}", file=sys.stderr)
        return 2

    df = pd.read_csv(fam_csv)
    df_ps = pd.read_csv(ps_csv)
    df_full = df[df.meff_cap.isna()]
    df_ps_full = df_ps[df_ps.meff_cap.isna()]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_b = render_per_seq_topl(df_full, df_ps_full, args.out_dir)
    out_c = render_violin_ef(df_full, args.out_dir)

    print(f"Wrote {out_b}")
    print(f"Wrote {out_c}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
