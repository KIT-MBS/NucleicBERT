"""Atomic write helper for matplotlib figures.

Mirrors the .tmp -> Path.replace + BaseException cleanup pattern used in
aggregate.py and baselines_cache.save. Provides a single
helper ``atomic_save_figure`` that visualization_extras.py calls instead
of ``fig.savefig(path)`` directly -- guarantees a SIGINT mid-write leaves no partial
PNG on disk.

Note: ``Path.with_suffix(".tmp")`` REPLACES the extension (.png ->
.tmp). Use ``path.with_suffix(path.suffix + ".tmp.png")`` to PRESERVE the extension
(.png -> .png.tmp.png) so glob patterns like ``*.tmp.png`` discover orphans for
cleanup.

The module is torch-free AND matplotlib-free at import time (only imports
pathlib + __future__). The ``fig`` argument is duck-typed -- the helper stays
matplotlib-agnostic so it joins the eager torch-free tier in
nucleicbert/coevolution/__init__.py without dragging matplotlib onto the
login-node runtime.
"""
from __future__ import annotations

from pathlib import Path


__all__ = ["atomic_save_figure"]


def atomic_save_figure(fig, png_path: Path | str, dpi: int = 300, **savefig_kwargs) -> Path:
    """Save ``fig`` to ``png_path`` atomically and write a sibling ``.pdf`` too.

    Args:
        fig: matplotlib Figure object (``plt.figure()`` return).
        png_path: Final destination path for the PNG. Parent directory must exist
            (matches visualization.py caller convention -- mkdir is caller's job).
            A vector PDF is written alongside at ``png_path.with_suffix(".pdf")``.
        dpi: Resolution passed to fig.savefig (PNG only -- PDFs are vector).
            Default 300 matches visualization.py.
        **savefig_kwargs: Additional kwargs forwarded to fig.savefig (e.g.
            ``bbox_inches="tight"``).

    Returns:
        The final ``Path(png_path)`` on success.

    Raises:
        BaseException: re-raises any exception from fig.savefig / stat / replace.
            The ``.tmp.png`` / ``.tmp.pdf`` intermediates are unlinked before the
            re-raise so no orphan partial files remain on disk.
        RuntimeError: if the post-savefig integrity check finds a zero-byte file.
    """
    png_path = Path(png_path)
    pdf_path = png_path.with_suffix(".pdf")
    # Preserve the .png/.pdf extension so glob discovery
    # for orphan .tmp files works (visualization.py dirs may contain many
    # plot PNGs/PDFs, .csv, and .json files -- cleanup globs must be specific).
    png_part = png_path.with_suffix(png_path.suffix + ".tmp.png")
    pdf_part = pdf_path.with_suffix(pdf_path.suffix + ".tmp.pdf")
    try:
        fig.savefig(png_part, dpi=dpi, **savefig_kwargs)
        if png_part.stat().st_size == 0:
            raise RuntimeError(
                f"atomic_save_figure: integrity check failed for {png_path} "
                f"(zero bytes after savefig)"
            )
        fig.savefig(pdf_part, **savefig_kwargs)
        if pdf_part.stat().st_size == 0:
            raise RuntimeError(
                f"atomic_save_figure: integrity check failed for {pdf_path} "
                f"(zero bytes after savefig)"
            )
        png_part.replace(png_path)
        pdf_part.replace(pdf_path)
    except BaseException:
        # BaseException covers KeyboardInterrupt + SystemExit. missing_ok=True
        # so a failure BEFORE the part file was created does not mask the
        # original error with FileNotFoundError.
        png_part.unlink(missing_ok=True)
        pdf_part.unlink(missing_ok=True)
        raise
    return png_path
