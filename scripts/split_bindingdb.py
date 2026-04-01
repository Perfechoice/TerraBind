from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create deterministic train/val/test splits for cleaned BindingDB CSV.")
    parser.add_argument("--input", required=True, help="Path to cleaned BindingDB CSV.")
    parser.add_argument("--output-dir", required=True, help="Directory for train/val/test CSV files.")
    parser.add_argument(
        "--split-key",
        choices=("sample_id", "uniprot_id", "target_sequence", "ligand_smiles", "pair"),
        default="uniprot_id",
        help="Grouping key used for deterministic split assignment.",
    )
    parser.add_argument("--train-frac", type=float, default=0.8, help="Training fraction.")
    parser.add_argument("--val-frac", type=float, default=0.1, help="Validation fraction.")
    parser.add_argument("--test-frac", type=float, default=0.1, help="Test fraction.")
    return parser.parse_args()


def resolve_group_key(row: dict[str, str], split_key: str) -> str:
    if split_key == "pair":
        return f"{row['ligand_smiles']}||{row['target_sequence']}"
    value = row.get(split_key, "").strip()
    if value:
        return value
    if split_key == "uniprot_id":
        return row.get("target_sequence", "").strip()
    return row.get("sample_id", "").strip()


def assign_split(group_key: str, train_frac: float, val_frac: float) -> str:
    digest = hashlib.sha1(group_key.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    if bucket < train_frac:
        return "train"
    if bucket < train_frac + val_frac:
        return "val"
    return "test"


def main() -> None:
    args = parse_args()
    if abs((args.train_frac + args.val_frac + args.test_frac) - 1.0) > 1e-9:
        raise ValueError("train/val/test fractions must sum to 1.0")

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with input_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Input CSV is missing a header")
        fieldnames = list(reader.fieldnames) + ["split_group_key"]

        paths = {
            split: output_dir / f"bindingdb_{split}.csv"
            for split in ("train", "val", "test")
        }
        counts = {split: 0 for split in paths}

        with (
            paths["train"].open("w", newline="", encoding="utf-8") as train_handle,
            paths["val"].open("w", newline="", encoding="utf-8") as val_handle,
            paths["test"].open("w", newline="", encoding="utf-8") as test_handle,
        ):
            writers = {
                "train": csv.DictWriter(train_handle, fieldnames=fieldnames),
                "val": csv.DictWriter(val_handle, fieldnames=fieldnames),
                "test": csv.DictWriter(test_handle, fieldnames=fieldnames),
            }
            for writer in writers.values():
                writer.writeheader()

            for row in reader:
                group_key = resolve_group_key(row, args.split_key)
                split = assign_split(group_key, train_frac=args.train_frac, val_frac=args.val_frac)
                row["split_group_key"] = group_key
                writers[split].writerow(row)
                counts[split] += 1

    print(f"input={input_path}")
    print(f"output_dir={output_dir}")
    print(f"split_key={args.split_key}")
    for split in ("train", "val", "test"):
        print(f"{split}={counts[split]}")


if __name__ == "__main__":
    main()
