from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from terrabind_chembert import TerraBindChemBERTConfig
from terrabind_chembert.structure import distance_to_bins, load_structure_example


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare structure supervision files for TerraBind BindingDB samples.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--min-identity", type=float, default=0.4)
    parser.add_argument("--min-distance", type=float, default=None)
    parser.add_argument("--max-distance", type=float, default=None)
    parser.add_argument("--distogram-bins", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_bins(args: argparse.Namespace) -> np.ndarray:
    config = TerraBindChemBERTConfig()
    min_distance = config.min_distance if args.min_distance is None else args.min_distance
    max_distance = config.max_distance if args.max_distance is None else args.max_distance
    bins = config.distogram_bins if args.distogram_bins is None else args.distogram_bins
    return np.linspace(min_distance, max_distance, bins + 1, dtype=np.float32)


def save_example(npz_path: Path, metadata_path: Path, row: dict[str, str], bin_edges: np.ndarray, min_identity: float) -> dict:
    structure = load_structure_example(
        structure_path=row["resolved_structure_path"],
        target_sequence=row["target_sequence"],
        ligand_het_id=row["ligand_het_id"],
        min_identity=min_identity,
    )
    distogram_bins = distance_to_bins(structure.distance_matrix, bin_edges)
    np.savez_compressed(
        npz_path,
        distance_matrix=structure.distance_matrix,
        distogram_bins=distogram_bins,
        residue_numbers=structure.residue_numbers,
        residue_positions=structure.residue_positions,
        ligand_atom_positions=structure.ligand.atom_positions,
        bin_edges=bin_edges,
    )
    metadata = {
        "sample_id": row["sample_id"],
        "resolved_pdb_id": structure.pdb_id,
        "resolved_structure_path": structure.structure_path,
        "chain_name": structure.chain_name,
        "chain_identity": structure.identity,
        "matched_sequence_length": len(structure.matched_sequence),
        "ligand_residue_name": structure.ligand.residue_name,
        "ligand_atom_names": structure.ligand.atom_names,
        "residue_names": structure.residue_names,
        "npz_path": str(npz_path),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=True, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    npz_dir = output_dir / "npz"
    meta_dir = output_dir / "metadata"
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"
    failures_path = output_dir / "failures.jsonl"
    bin_edges = resolve_bins(args)

    processed = 0
    failures = 0
    with (
        Path(args.input_csv).open(newline="", encoding="utf-8") as src,
        manifest_path.open("w", encoding="utf-8") as manifest_handle,
        failures_path.open("w", encoding="utf-8") as failures_handle,
    ):
        reader = csv.DictReader(src)
        for row_index, row in enumerate(reader):
            if args.max_examples is not None and processed >= args.max_examples:
                break
            sample_id = row["sample_id"].strip()
            shard = sample_id[:2].zfill(2)
            sample_dir = npz_dir / shard
            sample_dir.mkdir(parents=True, exist_ok=True)
            meta_shard_dir = meta_dir / shard
            meta_shard_dir.mkdir(parents=True, exist_ok=True)
            npz_path = sample_dir / f"{sample_id}.npz"
            metadata_path = meta_shard_dir / f"{sample_id}.json"
            if not args.overwrite and npz_path.exists() and metadata_path.exists():
                processed += 1
                continue
            try:
                metadata = save_example(npz_path, metadata_path, row, bin_edges, min_identity=args.min_identity)
                manifest_handle.write(json.dumps(metadata, ensure_ascii=True) + "\n")
                processed += 1
                if processed % 100 == 0:
                    print(f"processed={processed}")
            except Exception as exc:  # pragma: no cover
                failures += 1
                failures_handle.write(
                    json.dumps(
                        {
                            "sample_id": sample_id,
                            "row_index": row_index,
                            "resolved_pdb_id": row.get("resolved_pdb_id", ""),
                            "resolved_structure_path": row.get("resolved_structure_path", ""),
                            "error": repr(exc),
                        },
                        ensure_ascii=True,
                    )
                    + "\n"
                )
    print(f"processed={processed}")
    print(f"failures={failures}")
    print(f"manifest={manifest_path}")
    print(f"failures_path={failures_path}")


if __name__ == "__main__":
    main()
