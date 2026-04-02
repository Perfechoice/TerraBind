from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from .structure import residue_to_one_letter


@dataclass
class BindingDBExample:
    sample_id: str
    ligand_smiles: str
    target_sequence: str
    affinity_type: str
    affinity_value_nm: float
    p_affinity: float
    uniprot_id: str


@dataclass
class BindingDBStructureExample(BindingDBExample):
    structure_npz_path: str
    matched_sequence: str
    chain_identity: float


class BindingDBAffinityDataset(Dataset[BindingDBExample]):
    def __init__(
        self,
        csv_path: str | Path,
        max_examples: int | None = None,
        affinity_types: set[str] | None = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.examples = self._load_examples(
            csv_path=self.csv_path,
            max_examples=max_examples,
            affinity_types=affinity_types,
        )
        if not self.examples:
            raise ValueError(f"No usable examples found in {self.csv_path}")

    @staticmethod
    def _load_examples(
        csv_path: Path,
        max_examples: int | None,
        affinity_types: set[str] | None,
    ) -> list[BindingDBExample]:
        examples: list[BindingDBExample] = []
        with csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                affinity_type = row["affinity_type"].strip()
                if affinity_types is not None and affinity_type not in affinity_types:
                    continue
                examples.append(
                    BindingDBExample(
                        sample_id=row["sample_id"].strip(),
                        ligand_smiles=row["ligand_smiles"].strip(),
                        target_sequence=row["target_sequence"].strip(),
                        affinity_type=affinity_type,
                        affinity_value_nm=float(row["affinity_value_nm"]),
                        p_affinity=float(row["p_affinity"]),
                        uniprot_id=row["uniprot_id"].strip(),
                    )
                )
                if max_examples is not None and len(examples) >= max_examples:
                    break
        return examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> BindingDBExample:
        return self.examples[index]


class BindingDBStructureDataset(Dataset[BindingDBStructureExample]):
    def __init__(
        self,
        csv_path: str | Path,
        max_examples: int | None = None,
        affinity_types: set[str] | None = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.examples = self._load_examples(
            csv_path=self.csv_path,
            max_examples=max_examples,
            affinity_types=affinity_types,
        )
        if not self.examples:
            raise ValueError(f"No usable structure examples found in {self.csv_path}")

    @staticmethod
    def _metadata_path_from_npz(npz_path: str) -> Path:
        path = Path(npz_path)
        return Path(str(path).replace("/npz/", "/metadata/")).with_suffix(".json")

    @classmethod
    def _load_examples(
        cls,
        csv_path: Path,
        max_examples: int | None,
        affinity_types: set[str] | None,
    ) -> list[BindingDBStructureExample]:
        examples: list[BindingDBStructureExample] = []
        with csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                affinity_type = row["affinity_type"].strip()
                if affinity_types is not None and affinity_type not in affinity_types:
                    continue
                npz_path = row["structure_npz_path"].strip()
                metadata_path = cls._metadata_path_from_npz(npz_path)
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                matched_sequence = "".join(residue_to_one_letter(name) for name in metadata["residue_names"])
                examples.append(
                    BindingDBStructureExample(
                        sample_id=row["sample_id"].strip(),
                        ligand_smiles=row["ligand_smiles"].strip(),
                        target_sequence=row["target_sequence"].strip(),
                        affinity_type=affinity_type,
                        affinity_value_nm=float(row["affinity_value_nm"]),
                        p_affinity=float(row["p_affinity"]),
                        uniprot_id=row["uniprot_id"].strip(),
                        structure_npz_path=npz_path,
                        matched_sequence=matched_sequence,
                        chain_identity=float(row["chain_identity"]),
                    )
                )
                if max_examples is not None and len(examples) >= max_examples:
                    break
        return examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> BindingDBStructureExample:
        return self.examples[index]


def _build_atom_token_features(attention_mask):
    import torch

    batch_size = attention_mask.size(0)
    valid_counts = attention_mask.sum(dim=1).tolist()
    atom_counts = [max(1, int(count) - 2) for count in valid_counts]
    max_atoms = max(atom_counts)

    atom_index = torch.zeros(batch_size, max_atoms, dtype=torch.long)
    atom_mask = torch.zeros(batch_size, max_atoms, dtype=torch.long)
    for row_index, atom_count in enumerate(atom_counts):
        start = 1
        stop = start + atom_count
        atom_index[row_index, :atom_count] = torch.arange(start, stop, dtype=torch.long)
        atom_mask[row_index, :atom_count] = 1
    return atom_index, atom_mask


class BindingDBCollator:
    def __init__(
        self,
        protein_tokenizer,
        ligand_tokenizer,
        max_protein_length: int = 1024,
        max_ligand_length: int = 256,
    ) -> None:
        self.protein_tokenizer = protein_tokenizer
        self.ligand_tokenizer = ligand_tokenizer
        self.max_protein_length = max_protein_length
        self.max_ligand_length = max_ligand_length

    def __call__(self, batch: list[BindingDBExample]):
        import torch

        protein_batch = self.protein_tokenizer(
            [example.target_sequence for example in batch],
            padding=True,
            truncation=True,
            max_length=self.max_protein_length,
            return_tensors="pt",
        )
        ligand_batch = self.ligand_tokenizer(
            [example.ligand_smiles for example in batch],
            padding=True,
            truncation=True,
            max_length=self.max_ligand_length,
            return_tensors="pt",
        )

        ligand_atom_token_index, ligand_atom_mask = _build_atom_token_features(ligand_batch["attention_mask"])

        return {
            "sample_ids": [example.sample_id for example in batch],
            "ligand_smiles": [example.ligand_smiles for example in batch],
            "target_sequences": [example.target_sequence for example in batch],
            "uniprot_ids": [example.uniprot_id for example in batch],
            "affinity_types": [example.affinity_type for example in batch],
            "protein_input_ids": protein_batch["input_ids"],
            "protein_attention_mask": protein_batch["attention_mask"],
            "ligand_input_ids": ligand_batch["input_ids"],
            "ligand_attention_mask": ligand_batch["attention_mask"],
            "ligand_atom_token_index": ligand_atom_token_index,
            "ligand_atom_mask": ligand_atom_mask,
            "affinity_target": torch.tensor([example.p_affinity for example in batch], dtype=torch.float32),
        }


class BindingDBStructureCollator(BindingDBCollator):
    def __call__(self, batch: list[BindingDBStructureExample]):
        import torch

        protein_batch = self.protein_tokenizer(
            [example.matched_sequence for example in batch],
            padding=True,
            truncation=True,
            max_length=self.max_protein_length,
            return_tensors="pt",
        )
        ligand_batch = self.ligand_tokenizer(
            [example.ligand_smiles for example in batch],
            padding=True,
            truncation=True,
            max_length=self.max_ligand_length,
            return_tensors="pt",
        )

        ligand_atom_token_index, ligand_atom_mask = _build_atom_token_features(ligand_batch["attention_mask"])
        max_residues = protein_batch["input_ids"].size(1)
        max_atoms = ligand_atom_token_index.size(1)
        distogram_bins = torch.zeros(len(batch), max_residues, max_atoms, dtype=torch.long)
        distogram_mask = torch.zeros(len(batch), max_residues, max_atoms, dtype=torch.bool)
        chain_identity = torch.tensor([example.chain_identity for example in batch], dtype=torch.float32)

        for batch_index, example in enumerate(batch):
            arrays = np.load(example.structure_npz_path)
            bins = torch.from_numpy(arrays["distogram_bins"]).long()
            rows = min(max_residues, bins.size(0))
            cols = min(max_atoms, bins.size(1))
            distogram_bins[batch_index, :rows, :cols] = bins[:rows, :cols]
            distogram_mask[batch_index, :rows, :cols] = True

        return {
            "sample_ids": [example.sample_id for example in batch],
            "ligand_smiles": [example.ligand_smiles for example in batch],
            "target_sequences": [example.target_sequence for example in batch],
            "matched_sequences": [example.matched_sequence for example in batch],
            "uniprot_ids": [example.uniprot_id for example in batch],
            "affinity_types": [example.affinity_type for example in batch],
            "protein_input_ids": protein_batch["input_ids"],
            "protein_attention_mask": protein_batch["attention_mask"],
            "ligand_input_ids": ligand_batch["input_ids"],
            "ligand_attention_mask": ligand_batch["attention_mask"],
            "ligand_atom_token_index": ligand_atom_token_index,
            "ligand_atom_mask": ligand_atom_mask,
            "affinity_target": torch.tensor([example.p_affinity for example in batch], dtype=torch.float32),
            "distogram_target": distogram_bins,
            "distogram_target_mask": distogram_mask,
            "chain_identity": chain_identity,
        }
