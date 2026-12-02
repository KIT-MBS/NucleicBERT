"""Shared CLI helpers for coevolution scripts.

This module hosts small argparse helpers that are reused by multiple
scripts under ``scripts/`` (currently ``run_pipeline.py`` and
``run_msa_visualization.py``). It is deliberately torch-free and stdlib-only
so importing it does NOT compromise the
login-node-safe, torch-free import surface of ``scripts/run_pipeline.py``.

Do NOT add torch / numpy / matplotlib imports here.
"""
from __future__ import annotations

import argparse


class _ExplicitDeviceAction(argparse.Action):
    """Sets ``namespace._device_explicit=True`` ONLY when ``--device`` is passed on the CLI.

    Rationale: ``--device`` has default
    ``"cpu"`` for backward compatibility. The mutex with
    ``--num-gpus`` must fire only when the user EXPLICITLY passed
    ``--device`` — omitting ``--device`` must not clash with ``--num-gpus``,
    even though argparse still fills in ``"cpu"`` as the default.
    String-comparison-based mutexes (``"cpu"`` vs explicit ``"cpu"``) cannot
    distinguish the two cases; only a sentinel set inside the ``Action``'s
    ``__call__`` can.

    Reused verbatim by ``scripts/run_pipeline.py`` and
    ``scripts/run_msa_visualization.py`` via
    ``from nucleicbert.coevolution._cli import _ExplicitDeviceAction``
    so the sentinel contract is single-sourced across both scripts.
    """

    def __call__(self, parser, namespace, values, option_string=None):  # noqa: ARG002
        setattr(namespace, self.dest, values)
        setattr(namespace, "_device_explicit", True)


class _ExplicitNullSeedAction(argparse.Action):
    """Sets ``namespace._null_seed_explicit=True`` ONLY when ``--null-seed`` is passed on the CLI.

    Rationale: ``--null-seed`` has default ``0`` for
    ergonomic reasons (so every --shuffle-columns invocation gets a
    deterministic seed without the user having to type one). The mutex
    with ``--shuffle-columns`` must fire only when the user EXPLICITLY passed
    ``--null-seed`` — if argparse filled in ``0`` as the default, the flag
    was NOT on the CLI and should NOT trigger the mutex. Value-based checks
    (0 vs explicit 0) cannot distinguish the two cases; only a sentinel set
    inside the Action's ``__call__`` can. Mirrors ``_ExplicitDeviceAction``.

    Reused by ``scripts/run_msa_visualization.py`` and
    ``scripts/run_pipeline.py`` via
    ``from nucleicbert.coevolution._cli import _ExplicitNullSeedAction``.
    """

    def __call__(self, parser, namespace, values, option_string=None):  # noqa: ARG002
        setattr(namespace, self.dest, values)
        setattr(namespace, "_null_seed_explicit", True)


class _ExplicitAttentionSampleSizeAction(argparse.Action):
    """Sets ``namespace._attention_sample_size_explicit=True`` ONLY when ``--attention-sample-size`` is passed on the CLI.

    Rationale: ``--attention-sample-size`` has default ``32``
    matching ``CouplingScorer.batch_size`` so a bare ``--attention-analysis``
    flag gives "one sweep = one batch on a single GPU" semantics without
    requiring the user to type the size explicitly. The mutex with
    ``--attention-analysis`` must fire only when the user EXPLICITLY passed
    ``--attention-sample-size`` — argparse filling in 32 as the default must
    NOT trigger the mutex. Value-based checks (32 vs explicit 32) cannot
    distinguish the two cases; only a sentinel set inside the Action's
    ``__call__`` can. Mirrors ``_ExplicitDeviceAction`` and
    ``_ExplicitNullSeedAction`` byte-shape verbatim.

    Used by ``scripts/run_msa_visualization.py`` only (CLI surface limited
    to this single script); ``scripts/run_pipeline.py`` does not expose it.
    """

    def __call__(self, parser, namespace, values, option_string=None):  # noqa: ARG002
        setattr(namespace, self.dest, values)
        setattr(namespace, "_attention_sample_size_explicit", True)


class _ExplicitNovelThresholdAction(argparse.Action):
    """Sets ``namespace._novel_threshold_explicit=True`` ONLY when ``--novel-threshold`` is passed on the CLI.

    Rationale: ``--novel-threshold`` has default ``0.3`` for
    ergonomic reasons (so every ``--mars-index`` invocation gets a
    deterministic threshold without the user having to type one). The
    mutex with ``--mars-index`` must fire only when the user EXPLICITLY
    passed ``--novel-threshold`` — if argparse filled in ``0.3`` as the
    default, the flag was NOT on the CLI and should NOT trigger the
    mutex. Value-based checks (0.3 vs explicit 0.3) cannot distinguish
    the two cases; only a sentinel set inside the Action's ``__call__``
    can. Mirrors ``_ExplicitNullSeedAction`` byte-shape verbatim.

    Reused by ``scripts/run_msa_visualization.py`` and
    ``scripts/run_pipeline.py`` via
    ``from nucleicbert.coevolution._cli import _ExplicitNovelThresholdAction``.
    """

    def __call__(self, parser, namespace, values, option_string=None):  # noqa: ARG002
        setattr(namespace, self.dest, values)
        setattr(namespace, "_novel_threshold_explicit", True)


class _ExplicitViolinColorMarsAction(argparse.Action):
    """Sets ``namespace._violin_color_mars_explicit=True`` ONLY when ``--violin-color-mars`` is passed on the CLI.

    Rationale: ``--violin-color-mars`` is a boolean
    store-true flag with default ``False``. The mutex with
    ``--mars-index`` must fire only when the user EXPLICITLY passed
    ``--violin-color-mars`` — Default ``False`` does NOT trigger the
    mutex. ``nargs=0`` makes this a flag-only Action (no value).
    Used by ``scripts/run_msa_visualization.py`` only (the
    pipeline-level script does NOT have ``--violin-color-mars``).
    """

    def __init__(self, option_strings, dest, nargs=0, default=False, **kwargs):
        super().__init__(option_strings, dest, nargs=0, default=default, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):  # noqa: ARG002
        setattr(namespace, self.dest, True)
        setattr(namespace, "_violin_color_mars_explicit", True)


__all__ = [
    "_ExplicitDeviceAction",
    "_ExplicitNullSeedAction",
    "_ExplicitAttentionSampleSizeAction",
    "_ExplicitNovelThresholdAction",
    "_ExplicitViolinColorMarsAction",
]
