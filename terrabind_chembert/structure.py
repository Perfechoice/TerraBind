from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

AMINO_ACID_CODES = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "SEC": "U",
    "PYL": "O",
    "MSE": "M",
}

WATER_NAMES = {"HOH", "WAT", "H2O", "DOD"}


@dataclass
class ChainMatch:
    chain_name: str
    chain_sequence: str
    matched_sequence: str
    target_start: int
    target_end: int
    chain_start: int
    chain_end: int
    aligned_length: int
    matches: int
    identity: float


@dataclass
class LigandSelection:
    residue_name: str
    atom_names: list[str]
    atom_positions: np.ndarray


@dataclass
class StructureExample:
    pdb_id: str
    structure_path: str
    chain_name: str
    matched_sequence: str
    identity: float
    residue_numbers: np.ndarray
    residue_names: list[str]
    residue_positions: np.ndarray
    ligand: LigandSelection
    distance_matrix: np.ndarray


def _load_gemmi():
    try:
        import gemmi
    except ImportError as exc:  # pragma: no cover
        raise ImportError("gemmi is required for structure preprocessing") from exc
    return gemmi


def residue_to_one_letter(residue_name: str) -> str:
    return AMINO_ACID_CODES.get(residue_name.upper(), "X")


def best_subsequence_match(target_sequence: str, chain_sequence: str) -> ChainMatch | None:
    target = target_sequence.strip().upper()
    chain = chain_sequence.strip().upper()
    if not target or not chain:
        return None

    match_score = 2
    mismatch_score = -1
    gap_score = -2
    rows = len(target) + 1
    cols = len(chain) + 1
    scores = [[0] * cols for _ in range(rows)]
    traceback = [[0] * cols for _ in range(rows)]

    best_score = 0
    best_pos = (0, 0)
    for i in range(1, rows):
        target_char = target[i - 1]
        for j in range(1, cols):
            chain_char = chain[j - 1]
            diag = scores[i - 1][j - 1] + (match_score if target_char == chain_char else mismatch_score)
            up = scores[i - 1][j] + gap_score
            left = scores[i][j - 1] + gap_score
            cell = max(0, diag, up, left)
            scores[i][j] = cell
            if cell == 0:
                traceback[i][j] = 0
            elif cell == diag:
                traceback[i][j] = 1
            elif cell == up:
                traceback[i][j] = 2
            else:
                traceback[i][j] = 3
            if cell > best_score:
                best_score = cell
                best_pos = (i, j)

    if best_score == 0:
        return None

    i, j = best_pos
    target_end = i
    chain_end = j
    aligned_target: list[str] = []
    aligned_chain: list[str] = []
    matches = 0
    aligned_length = 0
    while i > 0 and j > 0 and scores[i][j] > 0:
        direction = traceback[i][j]
        if direction == 1:
            target_char = target[i - 1]
            chain_char = chain[j - 1]
            aligned_target.append(target_char)
            aligned_chain.append(chain_char)
            if target_char == chain_char:
                matches += 1
            aligned_length += 1
            i -= 1
            j -= 1
        elif direction == 2:
            aligned_target.append(target[i - 1])
            aligned_chain.append("-")
            aligned_length += 1
            i -= 1
        elif direction == 3:
            aligned_target.append("-")
            aligned_chain.append(chain[j - 1])
            aligned_length += 1
            j -= 1
        else:
            break

    target_start = i
    chain_start = j
    matched_sequence_chars = [
        target_char
        for target_char, chain_char in zip(reversed(aligned_target), reversed(aligned_chain))
        if target_char != "-" and chain_char != "-"
    ]
    identity = matches / max(aligned_length, 1)
    return ChainMatch(
        chain_name="",
        chain_sequence=chain,
        matched_sequence="".join(matched_sequence_chars),
        target_start=target_start,
        target_end=target_end,
        chain_start=chain_start,
        chain_end=chain_end,
        aligned_length=aligned_length,
        matches=matches,
        identity=identity,
    )


def _iter_polymer_residues(chain) -> Iterable:
    for residue in chain:
        if residue.name.upper() in AMINO_ACID_CODES:
            yield residue


def _residue_position(residue) -> np.ndarray | None:
    ca_atom = residue.find_atom("CA", "\0")
    if ca_atom is not None:
        pos = ca_atom.pos
        return np.array([pos.x, pos.y, pos.z], dtype=np.float32)

    heavy_atoms = []
    for atom in residue:
        if atom.element.name != "H":
            pos = atom.pos
            heavy_atoms.append([pos.x, pos.y, pos.z])
    if not heavy_atoms:
        return None
    return np.asarray(heavy_atoms, dtype=np.float32).mean(axis=0)


def _select_ligand_residue(model, ligand_het_id: str | None):
    chosen = None
    best_size = -1
    ligand_name = (ligand_het_id or "").strip().upper()
    for chain in model:
        for residue in chain:
            residue_name = residue.name.upper()
            if residue_name in WATER_NAMES or residue_name in AMINO_ACID_CODES:
                continue
            heavy_atoms = [atom for atom in residue if atom.element.name != "H"]
            if not heavy_atoms:
                continue
            if ligand_name and residue_name != ligand_name:
                continue
            if len(heavy_atoms) > best_size:
                chosen = residue
                best_size = len(heavy_atoms)
    if chosen is None and ligand_name:
        return _select_ligand_residue(model, ligand_het_id=None)
    return chosen


def _ligand_selection(residue) -> LigandSelection:
    atom_names: list[str] = []
    atom_positions: list[list[float]] = []
    for atom in residue:
        if atom.element.name == "H":
            continue
        pos = atom.pos
        atom_names.append(atom.name.strip())
        atom_positions.append([pos.x, pos.y, pos.z])
    return LigandSelection(
        residue_name=residue.name.upper(),
        atom_names=atom_names,
        atom_positions=np.asarray(atom_positions, dtype=np.float32),
    )


def load_structure_example(
    structure_path: str | Path,
    target_sequence: str,
    ligand_het_id: str | None = None,
    min_identity: float = 0.8,
) -> StructureExample:
    gemmi = _load_gemmi()
    structure_path = Path(structure_path)
    structure = gemmi.read_structure(str(structure_path))
    model = structure[0]

    best_chain_match: ChainMatch | None = None
    best_chain = None
    best_residues = None
    for chain in model:
        residues = list(_iter_polymer_residues(chain))
        if not residues:
            continue
        chain_sequence = "".join(residue_to_one_letter(res.name) for res in residues)
        match = best_subsequence_match(target_sequence, chain_sequence)
        if match is None:
            continue
        match.chain_name = chain.name
        if best_chain_match is None or match.identity > best_chain_match.identity:
            best_chain_match = match
            best_chain = chain
            best_residues = residues

    if best_chain_match is None or best_chain is None or best_residues is None:
        raise ValueError(f"No polymer chain matched target sequence in {structure_path}")
    if best_chain_match.identity < min_identity:
        raise ValueError(
            f"Best chain match identity {best_chain_match.identity:.3f} is below threshold {min_identity:.3f}"
        )

    residue_slice = best_residues[best_chain_match.chain_start : best_chain_match.chain_end]
    residue_numbers: list[int] = []
    residue_names: list[str] = []
    residue_positions: list[np.ndarray] = []
    matched_sequence_chars: list[str] = []
    for residue in residue_slice:
        position = _residue_position(residue)
        if position is None:
            continue
        residue_numbers.append(int(residue.seqid.num))
        residue_names.append(residue.name.upper())
        residue_positions.append(position)
        matched_sequence_chars.append(residue_to_one_letter(residue.name))

    if not residue_positions:
        raise ValueError(f"No residue coordinates found in matched chain of {structure_path}")

    ligand_residue = _select_ligand_residue(model, ligand_het_id=ligand_het_id)
    if ligand_residue is None:
        raise ValueError(f"No ligand residue found in {structure_path}")

    ligand = _ligand_selection(ligand_residue)
    if ligand.atom_positions.size == 0:
        raise ValueError(f"No heavy ligand atoms found in {structure_path}")

    residue_array = np.stack(residue_positions, axis=0)
    deltas = residue_array[:, None, :] - ligand.atom_positions[None, :, :]
    distance_matrix = np.linalg.norm(deltas, axis=-1).astype(np.float32)

    return StructureExample(
        pdb_id=structure_path.stem.upper(),
        structure_path=str(structure_path),
        chain_name=best_chain.name,
        matched_sequence="".join(matched_sequence_chars),
        identity=best_chain_match.identity,
        residue_numbers=np.asarray(residue_numbers, dtype=np.int32),
        residue_names=residue_names,
        residue_positions=residue_array,
        ligand=ligand,
        distance_matrix=distance_matrix,
    )


def distance_to_bins(distance_matrix: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    clipped = np.clip(distance_matrix, bin_edges[0], bin_edges[-1] - 1e-6)
    return np.digitize(clipped, bin_edges[1:-1], right=False).astype(np.int64)
