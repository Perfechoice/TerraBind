import torch
from torch import optim

from terrabind_chembert import TerraBindChemBERTConfig, TerraBindChemBERTModel
from terrabind_chembert.losses import affinity_mse_loss, masked_distogram_loss


def main() -> None:
    config = TerraBindChemBERTConfig(pairformer_layers=2)
    model = TerraBindChemBERTModel(config)
    optimizer = optim.AdamW([param for param in model.parameters() if param.requires_grad], lr=1e-4)

    batch = 1
    residues = 16
    ligand_atoms = 10
    ligand_tokens = 16

    outputs = model(
        protein_input_ids=torch.ones(batch, residues, dtype=torch.long),
        protein_attention_mask=torch.ones(batch, residues, dtype=torch.long),
        ligand_input_ids=torch.ones(batch, ligand_tokens, dtype=torch.long),
        ligand_attention_mask=torch.ones(batch, ligand_tokens, dtype=torch.long),
        ligand_atom_token_index=torch.arange(ligand_atoms).unsqueeze(0),
        ligand_atom_mask=torch.ones(batch, ligand_atoms, dtype=torch.long),
    )

    distogram_target = torch.zeros(batch, residues, ligand_atoms, dtype=torch.long)
    affinity_target = torch.zeros(batch)

    distogram_loss = masked_distogram_loss(
        outputs["distogram_logits"],
        distogram_target,
        outputs["pair_mask"],
    )
    affinity_loss = affinity_mse_loss(outputs["affinity"], affinity_target)
    loss = distogram_loss + affinity_loss

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f"loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
