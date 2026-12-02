"""fasta_utils — public aligned-FASTA parser shared by coevolution modules.

Pure stdlib, no torch/numpy.
"""
from __future__ import annotations


def parse_aligned_fasta(fasta_path) -> list[str]:
    """Parse aligned FASTA. Returns list of uppercase sequences.

    Args:
        fasta_path: Path or str to a FASTA file.
    Returns:
        List of uppercase sequence strings.
    Raises:
        ValueError: if sequences have differing lengths.
        FileNotFoundError: if `fasta_path` does not exist (raised by `open`).
    """
    sequences: list[str] = []
    current: list[str] = []
    with open(fasta_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if current:
                    sequences.append(''.join(current))
                current = []
            else:
                current.append(line.upper())
    if current:
        sequences.append(''.join(current))
    lengths = {len(s) for s in sequences}
    if len(lengths) > 1:
        raise ValueError(
            f"Sequences have different lengths: {sorted(lengths)}"
        )
    if not sequences:
        raise ValueError(f"FASTA file {fasta_path} contained no sequences")
    return sequences


__all__ = ["parse_aligned_fasta"]
