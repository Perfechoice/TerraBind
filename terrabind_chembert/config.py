from dataclasses import dataclass


@dataclass
class TerraBindChemBERTConfig:
    protein_model_name: str = "facebook/esm2_t6_8M_UR50D"
    ligand_model_name: str = "seyonec/ChemBERTa-zinc-base-v1"
    hidden_size: int = 256
    pair_dim: int = 128
    pairformer_layers: int = 8
    pairformer_heads: int = 4
    pair_transition_multiplier: int = 4
    distogram_bins: int = 64
    min_distance: float = 2.0
    max_distance: float = 22.0
    affinity_head_layers: int = 2
    dropout: float = 0.1
    freeze_encoders: bool = True
