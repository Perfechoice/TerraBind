from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


AFFINITY_COLUMNS = {
    "Ki": "Ki (nM)",
    "IC50": "IC50 (nM)",
    "Kd": "Kd (nM)",
    "EC50": "EC50 (nM)",
}

DEFAULT_AFFINITY_PRIORITY = ("Ki", "Kd", "IC50", "EC50")


@dataclass
class BindingDBRecord:
    sample_id: str
    ligand_smiles: str
    target_name: str
    target_sequence: str
    uniprot_id: str
    affinity_type: str
    affinity_value_nm: float
    affinity_value_m: float
    p_affinity: float
    pdb_complex_ids: str
    ligand_het_id: str
    source_row_index: int


def parse_numeric_value(raw_value: str) -> float | None:
    text = raw_value.strip()
    if not text:
        return None

    for token in ("<", ">", "~", "="):
        text = text.replace(token, "")
    text = text.replace(",", "").strip()

    try:
        value = float(text)
    except ValueError:
        return None
    if value <= 0:
        return None
    return value


def choose_affinity(
    row: dict[str, str],
    priority: Iterable[str] = DEFAULT_AFFINITY_PRIORITY,
) -> tuple[str, float] | None:
    for affinity_type in priority:
        column = AFFINITY_COLUMNS[affinity_type]
        value = parse_numeric_value(row.get(column, ""))
        if value is not None:
            return affinity_type, value
    return None


def normalize_sequence(sequence: str) -> str:
    return "".join(sequence.split()).upper()


def extract_bindingdb_record(
    row: dict[str, str],
    row_index: int,
    priority: Iterable[str] = DEFAULT_AFFINITY_PRIORITY,
) -> BindingDBRecord | None:
    ligand_smiles = row.get("Ligand SMILES", "").strip()
    target_sequence = normalize_sequence(row.get("BindingDB Target Chain Sequence 1", ""))
    if not ligand_smiles or not target_sequence:
        return None

    affinity = choose_affinity(row, priority=priority)
    if affinity is None:
        return None

    affinity_type, affinity_value_nm = affinity
    affinity_value_m = affinity_value_nm * 1e-9
    p_affinity = -math.log10(affinity_value_m)

    return BindingDBRecord(
        sample_id=row.get("BindingDB Reactant_set_id", "").strip() or str(row_index),
        ligand_smiles=ligand_smiles,
        target_name=row.get("Target Name", "").strip(),
        target_sequence=target_sequence,
        uniprot_id=row.get("UniProt (SwissProt) Primary ID of Target Chain 1", "").strip(),
        affinity_type=affinity_type,
        affinity_value_nm=affinity_value_nm,
        affinity_value_m=affinity_value_m,
        p_affinity=p_affinity,
        pdb_complex_ids=row.get("PDB ID(s) for Ligand-Target Complex", "").strip(),
        ligand_het_id=row.get("Ligand HET ID in PDB", "").strip(),
        source_row_index=row_index,
    )


def iter_bindingdb_records(
    input_path: str | Path,
    priority: Iterable[str] = DEFAULT_AFFINITY_PRIORITY,
) -> Iterable[BindingDBRecord]:
    with Path(input_path).open(newline="", encoding="utf-8", errors="replace") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row_index, row in enumerate(reader):
            record = extract_bindingdb_record(row, row_index=row_index, priority=priority)
            if record is not None:
                yield record
