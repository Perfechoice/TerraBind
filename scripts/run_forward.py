import torch

from terrabind_chembert import TerraBindChemBERTConfig, TerraBindChemBERTModel


def main() -> None:
    config = TerraBindChemBERTConfig()
    model = TerraBindChemBERTModel(config)

    batch = 2
    residues = 32
    ligand_atoms = 24
    ligand_tokens = 32

    outputs = model(
        protein_input_ids=torch.ones(batch, residues, dtype=torch.long),
        protein_attention_mask=torch.ones(batch, residues, dtype=torch.long),
        ligand_input_ids=torch.ones(batch, ligand_tokens, dtype=torch.long),
        ligand_attention_mask=torch.ones(batch, ligand_tokens, dtype=torch.long),
        ligand_atom_token_index=torch.arange(ligand_atoms).unsqueeze(0).repeat(batch, 1),
        ligand_atom_mask=torch.ones(batch, ligand_atoms, dtype=torch.long),
    )

    for key, value in outputs.items():
        shape = tuple(value.shape) if hasattr(value, "shape") else value
        print(f"{key}: {shape}")


if __name__ == "__main__":
    main()
