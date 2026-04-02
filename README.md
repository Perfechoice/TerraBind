# TerraBind-ChemBERT

This repository contains a TerraBind-inspired research scaffold that replaces the original COATI ligand encoder with a ChemBERT-style SMILES encoder.

For the full BindingDB cleaning, structure-supervision, and saved-path inventory, see `DATA_PROCESSING.md`.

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

The cleaned BindingDB CSV contains these columns:

- `sample_id`
- `ligand_smiles`
- `target_name`
- `target_sequence`
- `target_length`
- `uniprot_id`
- `affinity_type`
- `affinity_value_nm`
- `affinity_value_m`
- `p_affinity`
- `pdb_complex_ids`
- `ligand_het_id`
- `source_row_index`

The server-side cleaned copies currently live under `/mnt/disk/xlz/terrabind`:

- `/mnt/disk/xlz/terrabind/bindingdb_terrabind.csv`
- `/mnt/disk/xlz/terrabind/splits/bindingdb_train.csv`
- `/mnt/disk/xlz/terrabind/splits/bindingdb_val.csv`
- `/mnt/disk/xlz/terrabind/splits/bindingdb_test.csv`

Prepare the structure-aware BindingDB subset:

```bash
python scripts/prepare_bindingdb_structure.py \
  --input-csv /mnt/disk/xlz/terrabind/bindingdb_terrabind_with_structure.csv \
  --output-dir /mnt/disk/xlz/terrabind/structure_supervision_v1 \
  --min-identity 0.4
```

This step:

- reads the resolved structure paths from `bindingdb_terrabind_with_structure.csv`
- parses mmCIF files
- performs local sequence-to-chain matching instead of naive left alignment
- extracts residue-level protein coordinates and heavy-atom ligand coordinates
- writes residue-atom distance matrices and distogram bins as `.npz`
- records match metadata such as `chain_identity`, `chain_start`, and `chain_end`

The structure-supervision outputs are organized as:

- `/mnt/disk/xlz/terrabind/structure_supervision_v1/manifest.jsonl`
- `/mnt/disk/xlz/terrabind/structure_supervision_v1/failures.jsonl`
- `/mnt/disk/xlz/terrabind/structure_supervision_v1/npz/`
- `/mnt/disk/xlz/terrabind/structure_supervision_v1/metadata/`

Classify generated structure samples by match quality:

```bash
python scripts/classify_structure_manifest.py \
  --input-csv /mnt/disk/xlz/terrabind/bindingdb_terrabind_with_structure.csv \
  --manifest /mnt/disk/xlz/terrabind/structure_supervision_v1/manifest.jsonl \
  --failures /mnt/disk/xlz/terrabind/structure_supervision_v1/failures.jsonl \
  --output-dir /mnt/disk/xlz/terrabind/structure_supervision_v1_classified
```

The classifier exports:

- `bindingdb_structure_high.csv` for `identity >= 0.9`
- `bindingdb_structure_medium.csv` for `0.7 <= identity < 0.9`
- `bindingdb_structure_low.csv` for `0.4 <= identity < 0.7`
- `structure_rerun_candidates.csv` for samples that still need re-mapping

The current structure source files on the server are:

- original BindingDB TSV: `/mnt/disk/zqe/ai2bmd-data/bindingDB/BindingDB_All.tsv`
- structure-aware CSV: `/mnt/disk/xlz/terrabind/bindingdb_terrabind_with_structure.csv`
- downloaded missing mmCIFs: `/mnt/disk/xlz/terrabind/pdb_mmcif`
- structure source manifest: `/mnt/disk/xlz/terrabind/pdb_structure_sources.csv`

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
