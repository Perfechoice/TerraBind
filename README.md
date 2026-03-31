# TerraBind-ChemBERT

This repository contains a TerraBind-inspired research scaffold that replaces the original COATI ligand encoder with a ChemBERT-style SMILES encoder.

## What is implemented

- Frozen protein sequence encoder wrapper
- Frozen ligand SMILES encoder wrapper
- Pair representation builder for protein-ligand residue/atom pairs
- TerraBind-style pairformer trunk
- Distogram prediction head
- Affinity prediction head scaffold
- Minimal forward-pass and toy training scripts

## Proposed architecture

1. Encode protein residues with a frozen protein language model.
2. Encode ligand tokens with a frozen ChemBERT model and pool token states to atom-level slots.
3. Build pairwise protein-ligand representations.
4. Run a pairformer trunk over the pair grid.
5. Predict a protein-ligand distogram and optional affinity score.

## Quick start

```bash
pip install -e .
python scripts/run_forward.py
python scripts/train_toy.py
```

## Notes

- This is a public-data-friendly scaffold, not a full reproduction of the TerraBind paper.
- The default model names in the config are placeholders and should be updated to match the checkpoints you want to use.
- Atom mapping from SMILES tokens to molecular graph atoms is left as a pluggable preprocessing step.
