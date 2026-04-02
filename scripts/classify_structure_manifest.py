from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify structure-supervision samples by chain-match identity.")
    parser.add_argument("--input-csv", required=True, help="Original BindingDB CSV with resolved structure columns.")
    parser.add_argument("--manifest", required=True, help="Structure preprocessing manifest.jsonl path.")
    parser.add_argument("--failures", default=None, help="Optional failures.jsonl path from structure preprocessing.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--high-threshold", type=float, default=0.9)
    parser.add_argument("--medium-threshold", type=float, default=0.7)
    parser.add_argument("--low-threshold", type=float, default=0.4)
    return parser.parse_args()


def load_rows_by_sample_id(csv_path: Path) -> dict[str, dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return {row["sample_id"].strip(): row for row in reader}


def classify_bucket(identity: float, high: float, medium: float, low: float) -> str:
    if identity >= high:
        return "high"
    if identity >= medium:
        return "medium"
    if identity >= low:
        return "low"
    return "below_low"


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows_by_sample_id = load_rows_by_sample_id(Path(args.input_csv))
    bucket_records: list[dict[str, str | float]] = []
    grouped_rows: dict[str, list[dict[str, str]]] = {"high": [], "medium": [], "low": []}
    summary = {
        "thresholds": {
            "high": args.high_threshold,
            "medium": args.medium_threshold,
            "low": args.low_threshold,
        },
        "counts": {
            "manifest_rows": 0,
            "high": 0,
            "medium": 0,
            "low": 0,
            "failures": 0,
            "rerun_candidates": 0,
        },
    }

    manifest_path = Path(args.manifest)
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        sample_id = record["sample_id"]
        identity = float(record["chain_identity"])
        bucket = classify_bucket(identity, args.high_threshold, args.medium_threshold, args.low_threshold)
        summary["counts"]["manifest_rows"] += 1
        if bucket in grouped_rows:
            source_row = dict(rows_by_sample_id[sample_id])
            source_row["chain_identity"] = f"{identity:.6f}"
            source_row["chain_name"] = record["chain_name"]
            source_row["resolved_structure_source"] = record["resolved_structure_path"]
            source_row["structure_npz_path"] = record["npz_path"]
            grouped_rows[bucket].append(source_row)
            summary["counts"][bucket] += 1
        bucket_records.append(
            {
                "sample_id": sample_id,
                "resolved_pdb_id": record["resolved_pdb_id"],
                "chain_name": record["chain_name"],
                "chain_identity": identity,
                "bucket": bucket,
                "npz_path": record["npz_path"],
            }
        )

    rerun_candidates: list[dict[str, str]] = []
    if args.failures:
        failures_path = Path(args.failures)
        if failures_path.exists():
            for line in failures_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                sample_id = record["sample_id"]
                source_row = dict(rows_by_sample_id.get(sample_id, {}))
                source_row["sample_id"] = sample_id
                source_row["resolved_pdb_id"] = record.get("resolved_pdb_id", "")
                source_row["resolved_structure_path"] = record.get("resolved_structure_path", "")
                source_row["failure_error"] = record.get("error", "")
                source_row["num_candidate_pdb_ids"] = str(
                    len([x for x in source_row.get("pdb_complex_ids", "").replace(";", ",").split(",") if x.strip()])
                )
                rerun_candidates.append(source_row)
            summary["counts"]["failures"] = len(rerun_candidates)
            summary["counts"]["rerun_candidates"] = len(rerun_candidates)

    bucket_path = output_dir / "structure_identity_buckets.csv"
    with bucket_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "resolved_pdb_id", "chain_name", "chain_identity", "bucket", "npz_path"],
        )
        writer.writeheader()
        writer.writerows(bucket_records)

    for bucket, rows in grouped_rows.items():
        output_path = output_dir / f"bindingdb_structure_{bucket}.csv"
        if not rows:
            output_path.write_text("", encoding="utf-8")
            continue
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    rerun_path = output_dir / "structure_rerun_candidates.csv"
    if rerun_candidates:
        with rerun_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rerun_candidates[0].keys()))
            writer.writeheader()
            writer.writerows(rerun_candidates)
    else:
        rerun_path.write_text("", encoding="utf-8")

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")

    print(f"bucket_path={bucket_path}")
    print(f"summary_path={summary_path}")
    print(f"high_rows={summary['counts']['high']}")
    print(f"medium_rows={summary['counts']['medium']}")
    print(f"low_rows={summary['counts']['low']}")
    print(f"rerun_candidates={summary['counts']['rerun_candidates']}")


if __name__ == "__main__":
    main()
