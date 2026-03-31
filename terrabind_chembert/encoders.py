from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

try:
    from transformers import AutoModel
except ImportError as exc:  # pragma: no cover
    AutoModel = None
    _TRANSFORMERS_IMPORT_ERROR = exc
else:
    _TRANSFORMERS_IMPORT_ERROR = None


def _freeze(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad = False


class FrozenSequenceEncoder(nn.Module):
    def __init__(self, model_name: str, output_dim: int, freeze: bool = True) -> None:
        super().__init__()
        if AutoModel is None:
            raise ImportError("transformers is required to instantiate FrozenSequenceEncoder") from _TRANSFORMERS_IMPORT_ERROR
        self.backbone = AutoModel.from_pretrained(model_name)
        self.proj = nn.Linear(self.backbone.config.hidden_size, output_dim)
        if freeze:
            _freeze(self.backbone)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return self.proj(outputs.last_hidden_state)


class FrozenLigandEncoder(nn.Module):
    def __init__(self, model_name: str, output_dim: int, freeze: bool = True) -> None:
        super().__init__()
        if AutoModel is None:
            raise ImportError("transformers is required to instantiate FrozenLigandEncoder") from _TRANSFORMERS_IMPORT_ERROR
        self.backbone = AutoModel.from_pretrained(model_name)
        self.proj = nn.Linear(self.backbone.config.hidden_size, output_dim)
        if freeze:
            _freeze(self.backbone)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        atom_token_index: Optional[Tensor] = None,
        atom_mask: Optional[Tensor] = None,
    ) -> Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        token_states = self.proj(outputs.last_hidden_state)
        if atom_token_index is None:
            return token_states
        gather_index = atom_token_index.unsqueeze(-1).expand(-1, -1, token_states.size(-1))
        atom_states = torch.gather(token_states, dim=1, index=gather_index)
        if atom_mask is not None:
            atom_states = atom_states * atom_mask.unsqueeze(-1)
        return atom_states
