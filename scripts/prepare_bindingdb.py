from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from terrabind_chembert.bindingdb import DEFAULT_AFFINITY_PRIORITY, iter_bindingdb_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare BindingDB records for TerraBind-style training.")
    parser.add_argument("--input", required=True, help="Path to BindingDB_All.tsv")
    parser.add_argument("--output", required=True, help="Path to the cleaned CSV output")
    parser.add_argument(
        "--affinity-priority",
        nargs="+",
        default=list(DEFAULT_AFFINITY_PRIORITY),
        choices=list(DEFAULT_AFFINITY_PRIORITY),
        help="Preferred label order when multiple affinity columns are present.",
    )
    parser.add_argument(
        "--max-target-length",
        type=int,
        default=2048,
        help="Drop targets longer than this sequence length.",
    )
    parser.add_argument(
        "--require-uniprot",
        action="store_true",
        help="Keep only rows with a SwissProt UniProt ID for the first target chain.",
    )
    parser.add_argument(
        "--dedupe",
        action="store_true",
        help="Deduplicate by (ligand_smiles, target_sequence, affinity_type, affinity_value_nm).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sample_id",
        "ligand_smiles",
        "target_name",
        "target_sequence",
        "target_length",
        "uniprot_id",
        "affinity_type",
        "affinity_value_nm",
        "affinity_value_m",
        "p_affinity",
        "pdb_complex_ids",
        "ligand_het_id",
        "source_row_index",
    ]

    kept = 0
    skipped_long = 0
    skipped_uniprot = 0
    deduped = 0
    seen: set[tuple[str, str, str, float]] = set()

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for record in iter_bindingdb_records(args.input, priority=args.affinity_priority):
            target_length = len(record.target_sequence)
            if target_length > args.max_target_length:
                skipped_long += 1
                continue
            if args.require_uniprot and not record.uniprot_id:
                skipped_uniprot += 1
                continue
            if args.dedupe:
                dedupe_key = (
                    record.ligand_smiles,
                    record.target_sequence,
                    record.affinity_type,
                    record.affinity_value_nm,
                )
                if dedupe_key in seen:
                    deduped += 1
                    continue
                seen.add(dedupe_key)

            writer.writerow(
                {
                    "sample_id": record.sample_id,
                    "ligand_smiles": record.ligand_smiles,
                    "target_name": record.target_name,
                    "target_sequence": record.target_sequence,
                    "target_length": target_length,
                    "uniprot_id": record.uniprot_id,
                    "affinity_type": record.affinity_type,
                    "affinity_value_nm": f"{record.affinity_value_nm:.8g}",
                    "affinity_value_m": f"{record.affinity_value_m:.8g}",
                    "p_affinity": f"{record.p_affinity:.8g}",
                    "pdb_complex_ids": record.pdb_complex_ids,
                    "ligand_het_id": record.ligand_het_id,
                    "source_row_index": record.source_row_index,
                }
            )
            kept += 1

    print(f"wrote={output_path}")
    print(f"kept={kept}")
    print(f"skipped_long={skipped_long}")
    print(f"skipped_uniprot={skipped_uniprot}")
    print(f"deduped={deduped}")


if __name__ == "__main__":
    main()
