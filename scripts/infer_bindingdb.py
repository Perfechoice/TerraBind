from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from terrabind_chembert import TerraBindChemBERTConfig, TerraBindChemBERTModel
from terrabind_chembert.datasets import BindingDBCollator, BindingDBExample


def load_tokenizer(model_name: str):
    return AutoTokenizer.from_pretrained(model_name, local_files_only=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TerraBind-ChemBERT affinity inference.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="predictions.json")
    parser.add_argument("--protein-seq", default=None)
    parser.add_argument("--smiles", default=None)
    parser.add_argument("--csv", default=None, help="CSV with columns ligand_smiles,target_sequence[,sample_id]")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-protein-length", type=int, default=1024)
    parser.add_argument("--max-ligand-length", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--protein-model-name", default=None)
    parser.add_argument("--ligand-model-name", default=None)
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def build_model(
    checkpoint_path: str,
    device: torch.device,
    protein_model_name: str | None = None,
    ligand_model_name: str | None = None,
) -> tuple[TerraBindChemBERTModel, TerraBindChemBERTConfig]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint.get("config", TerraBindChemBERTConfig())
    if protein_model_name:
        config.protein_model_name = protein_model_name
    if ligand_model_name:
        config.ligand_model_name = ligand_model_name
    model = TerraBindChemBERTModel(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, config


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return moved


@torch.no_grad()
def predict_batch(model: TerraBindChemBERTModel, batch: dict, device: torch.device) -> list[dict]:
    batch = move_batch_to_device(batch, device)
    outputs = model(
        protein_input_ids=batch["protein_input_ids"],
        protein_attention_mask=batch["protein_attention_mask"],
        ligand_input_ids=batch["ligand_input_ids"],
        ligand_attention_mask=batch["ligand_attention_mask"],
        ligand_atom_token_index=batch["ligand_atom_token_index"],
        ligand_atom_mask=batch["ligand_atom_mask"],
    )
    affinity = outputs["affinity"].detach().cpu().tolist()
    return [
        {
            "sample_id": batch["sample_ids"][index],
            "ligand_smiles": batch["ligand_smiles"][index],
            "target_sequence": batch["target_sequences"][index],
            "uniprot_id": batch["uniprot_ids"][index],
            "affinity_type": batch["affinity_types"][index],
            "predicted_p_affinity": affinity[index],
        }
        for index in range(len(affinity))
    ]


def iter_csv_examples(csv_path: str) -> list[BindingDBExample]:
    rows: list[BindingDBExample] = []
    with Path(csv_path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader):
            rows.append(
                BindingDBExample(
                    sample_id=row.get("sample_id", "").strip() or str(index),
                    ligand_smiles=row["ligand_smiles"].strip(),
                    target_sequence=row["target_sequence"].strip(),
                    affinity_type=row.get("affinity_type", "unknown").strip() or "unknown",
                    affinity_value_nm=0.0,
                    p_affinity=0.0,
                    uniprot_id=row.get("uniprot_id", "").strip(),
                )
            )
    return rows


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model, config = build_model(
        args.checkpoint,
        device=device,
        protein_model_name=args.protein_model_name,
        ligand_model_name=args.ligand_model_name,
    )

    protein_tokenizer = load_tokenizer(config.protein_model_name)
    ligand_tokenizer = load_tokenizer(config.ligand_model_name)
    collator = BindingDBCollator(
        protein_tokenizer=protein_tokenizer,
        ligand_tokenizer=ligand_tokenizer,
        max_protein_length=args.max_protein_length,
        max_ligand_length=args.max_ligand_length,
    )

    predictions: list[dict]
    if args.csv:
        examples = iter_csv_examples(args.csv)
        predictions = []
        for start in range(0, len(examples), args.batch_size):
            batch_examples = examples[start : start + args.batch_size]
            predictions.extend(predict_batch(model, collator(batch_examples), device=device))
    else:
        if not args.protein_seq or not args.smiles:
            raise ValueError("Either --csv or both --protein-seq and --smiles must be provided.")
        example = BindingDBExample(
            sample_id="single",
            ligand_smiles=args.smiles,
            target_sequence=args.protein_seq,
            affinity_type="unknown",
            affinity_value_nm=0.0,
            p_affinity=0.0,
            uniprot_id="",
        )
        predictions = predict_batch(model, collator([example]), device=device)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".csv":
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(predictions[0].keys()))
            writer.writeheader()
            writer.writerows(predictions)
    else:
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(predictions, handle, indent=2)
    print(f"saved={output_path}")


if __name__ == "__main__":
    main()
