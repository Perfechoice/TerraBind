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

Prepare BindingDB for TerraBind-style affinity training:

```bash
python scripts/prepare_bindingdb.py \
  --input /mnt/disk/zqe/ai2bmd-data/bindingDB/BindingDB_All.tsv \
  --output data/bindingdb_terrabind.csv \
  --dedupe \
  --require-uniprot
```

The output CSV includes:

- `ligand_smiles`
- `target_sequence`
- `affinity_type`
- `affinity_value_nm`
- `p_affinity`
- `uniprot_id`
- optional structure hints such as `pdb_complex_ids`

Create deterministic train/val/test splits from the cleaned CSV:

```bash
python scripts/split_bindingdb.py \
  --input data/bindingdb_terrabind.csv \
  --output-dir data/splits \
  --split-key uniprot_id
```

Train on the cleaned BindingDB split files:

```bash
python scripts/train_bindingdb.py \
  --train-csv /mnt/disk/xlz/terrabind/splits/bindingdb_train.csv \
  --val-csv /mnt/disk/xlz/terrabind/splits/bindingdb_val.csv \
  --output-dir checkpoints/bindingdb \
  --batch-size 2 \
  --epochs 1
```

Background training on the server:

```bash
/Users/xlz/Desktop/FD/terrabind-server nohup bindingdb_train \
  python scripts/train_bindingdb.py \
  --train-csv /mnt/disk/xlz/terrabind/splits/bindingdb_train.csv \
  --val-csv /mnt/disk/xlz/terrabind/splits/bindingdb_val.csv \
  --output-dir checkpoints/bindingdb \
  --batch-size 2 \
  --epochs 1 \
  --device auto
```

Recommended server helper commands for the 5090 environment:

```bash
/Users/xlz/Desktop/FD/terrabind-server train-bindingdb
/Users/xlz/Desktop/FD/terrabind-server tail-log
/Users/xlz/Desktop/FD/terrabind-server status
```

Resume training from a saved checkpoint:

```bash
python scripts/train_bindingdb.py \
  --train-csv /mnt/disk/xlz/terrabind/splits/bindingdb_train.csv \
  --val-csv /mnt/disk/xlz/terrabind/splits/bindingdb_val.csv \
  --output-dir checkpoints/bindingdb \
  --resume checkpoints/bindingdb/last.pt
```

Run single-example inference:

```bash
python scripts/infer_bindingdb.py \
  --checkpoint checkpoints/bindingdb/last.pt \
  --protein-seq "MKT..." \
  --smiles "CCO" \
  --output predictions.json
```

## Server setup

This workspace is paired with the server `192.168.7.202` and uses the same helper-script pattern as `sac-single-agent`.

Local helper:

```bash
../terrabind-server status
../terrabind-server shell
../terrabind-server run python scripts/run_forward.py
```

Remote layout:

- project root: `/home/xlz/TerraBind/terrabind_chembert`
- remote agent: `/home/xlz/TerraBind/agent/terrabind_agent.sh`
- conda env: `terrabind`
- GPU training env: `terrabind-5090`
- model root: `/home/xlz/models`

First-time setup on the server:

```bash
mkdir -p /home/xlz/TerraBind/agent
rsync -av --delete --exclude '.git/' --exclude '__pycache__/' ./ 192.168.7.202:/home/xlz/TerraBind/terrabind_chembert/
rsync -av ./agent/terrabind_agent.sh 192.168.7.202:/home/xlz/TerraBind/agent/terrabind_agent.sh
ssh 192.168.7.202 'chmod +x /home/xlz/TerraBind/agent/terrabind_agent.sh && bash /home/xlz/TerraBind/agent/terrabind_agent.sh setup'
```

## Notes

- This is a public-data-friendly scaffold, not a full reproduction of the TerraBind paper.
- The default model names in the config are placeholders and should be updated to match the checkpoints you want to use.
- Atom mapping from SMILES tokens to molecular graph atoms is left as a pluggable preprocessing step.
