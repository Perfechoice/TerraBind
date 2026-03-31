from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from .config import TerraBindChemBERTConfig
from .encoders import FrozenLigandEncoder, FrozenSequenceEncoder
from .modules import DistogramOutput, MLP, Pairformer


class PairRepresentationBuilder(nn.Module):
    def __init__(self, hidden_size: int, pair_dim: int, dropout: float) -> None:
        super().__init__()
        self.protein_proj = nn.Linear(hidden_size, pair_dim)
        self.ligand_proj = nn.Linear(hidden_size, pair_dim)
        self.combine = MLP(pair_dim * 3, pair_dim * 2, pair_dim, dropout)

    def forward(self, protein_states: Tensor, ligand_states: Tensor) -> Tensor:
        protein_pair = self.protein_proj(protein_states)
        ligand_pair = self.ligand_proj(ligand_states)
        protein_grid = protein_pair.unsqueeze(2).expand(-1, -1, ligand_pair.size(1), -1)
        ligand_grid = ligand_pair.unsqueeze(1).expand(-1, protein_pair.size(1), -1, -1)
        interaction = protein_grid * ligand_grid
        return self.combine(torch.cat([protein_grid, ligand_grid, interaction], dim=-1))


class DistogramHead(nn.Module):
    def __init__(self, pair_dim: int, num_bins: int, min_distance: float, max_distance: float) -> None:
        super().__init__()
        self.proj = nn.Linear(pair_dim, num_bins)
        self.register_buffer("bin_edges", torch.linspace(min_distance, max_distance, num_bins + 1), persistent=False)

    def forward(self, pair_latents: Tensor) -> DistogramOutput:
        return DistogramOutput(logits=self.proj(pair_latents), bin_edges=self.bin_edges)


class AffinityHead(nn.Module):
    def __init__(self, pair_dim: int, hidden_layers: int, dropout: float) -> None:
        super().__init__()
        layers = []
        dim = pair_dim
        for _ in range(hidden_layers):
            layers.append(nn.Linear(dim, pair_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            dim = pair_dim
        layers.append(nn.Linear(pair_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, pair_latents: Tensor, pair_mask: Optional[Tensor] = None) -> Tensor:
        if pair_mask is None:
            pooled = pair_latents.mean(dim=(1, 2))
        else:
            weights = pair_mask.unsqueeze(-1).float()
            pooled = (pair_latents * weights).sum(dim=(1, 2)) / weights.sum(dim=(1, 2)).clamp_min(1.0)
        return self.net(pooled).squeeze(-1)


class TerraBindChemBERTModel(nn.Module):
    def __init__(self, config: TerraBindChemBERTConfig) -> None:
        super().__init__()
        self.config = config
        self.protein_encoder = FrozenSequenceEncoder(
            model_name=config.protein_model_name,
            output_dim=config.hidden_size,
            freeze=config.freeze_encoders,
        )
        self.ligand_encoder = FrozenLigandEncoder(
            model_name=config.ligand_model_name,
            output_dim=config.hidden_size,
            freeze=config.freeze_encoders,
        )
        self.pair_builder = PairRepresentationBuilder(
            hidden_size=config.hidden_size,
            pair_dim=config.pair_dim,
            dropout=config.dropout,
        )
        self.pairformer = Pairformer(
            dim=config.pair_dim,
            layers=config.pairformer_layers,
            heads=config.pairformer_heads,
            transition_multiplier=config.pair_transition_multiplier,
            dropout=config.dropout,
        )
        self.distogram_head = DistogramHead(
            pair_dim=config.pair_dim,
            num_bins=config.distogram_bins,
            min_distance=config.min_distance,
            max_distance=config.max_distance,
        )
        self.affinity_head = AffinityHead(
            pair_dim=config.pair_dim,
            hidden_layers=config.affinity_head_layers,
            dropout=config.dropout,
        )

    def forward(
        self,
        protein_input_ids: Tensor,
        protein_attention_mask: Tensor,
        ligand_input_ids: Tensor,
        ligand_attention_mask: Tensor,
        ligand_atom_token_index: Optional[Tensor] = None,
        ligand_atom_mask: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        protein_states = self.protein_encoder(protein_input_ids, protein_attention_mask)
        ligand_states = self.ligand_encoder(
            ligand_input_ids,
            ligand_attention_mask,
            atom_token_index=ligand_atom_token_index,
            atom_mask=ligand_atom_mask,
        )
        protein_mask = protein_attention_mask.bool()
        ligand_mask = ligand_attention_mask.bool() if ligand_atom_mask is None else ligand_atom_mask.bool()
        pair_latents = self.pair_builder(protein_states, ligand_states)
        pair_latents = self.pairformer(pair_latents, row_mask=protein_mask, col_mask=ligand_mask)
        pair_mask = protein_mask.unsqueeze(2) & ligand_mask.unsqueeze(1)
        distogram = self.distogram_head(pair_latents)
        affinity = self.affinity_head(pair_latents, pair_mask=pair_mask)
        return {
            "pair_latents": pair_latents,
            "distogram_logits": distogram.logits,
            "distogram_bin_edges": distogram.bin_edges,
            "affinity": affinity,
            "pair_mask": pair_mask,
        }
