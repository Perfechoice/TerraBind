# Data Processing

This document summarizes the TerraBind BindingDB data pipeline that is currently in use on the server.

## Overview

The pipeline has four stages:

1. Read the original BindingDB TSV.
2. Clean it into a TerraBind-friendly affinity CSV.
3. Build a structure-aware subset with resolved mmCIF paths.
4. Generate residue-atom distance supervision and classify structure quality.

## Stage 0: Raw Inputs

Original BindingDB source:

- `/mnt/disk/zqe/ai2bmd-data/bindingDB/BindingDB_All.tsv`
- `/mnt/disk/zqe/ai2bmd-data/bindingDB/columns.txt`

Existing server-side structure libraries:

- `/mnt/disk/zqe/alphafold-data/alphafold3-databases/mmcif_files`
- `/mnt/disk/zqe/alphafold-data/alphafold2-databases/pdb_mmcif/mmcif_files`

Downloaded missing mmCIF files:

- `/mnt/disk/xlz/terrabind/pdb_mmcif`

## Stage 1: Clean BindingDB

Script:

- `/home/xlz/TerraBind/terrabind_chembert/scripts/prepare_bindingdb.py`

Output:

- `/mnt/disk/xlz/terrabind/bindingdb_terrabind.csv`

Columns:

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

Current size:

- `2,623,552` rows

## Stage 2: Train/Val/Test Splits

Script:

- `/home/xlz/TerraBind/terrabind_chembert/scripts/split_bindingdb.py`

Outputs:

- `/mnt/disk/xlz/terrabind/splits/bindingdb_train.csv`
- `/mnt/disk/xlz/terrabind/splits/bindingdb_val.csv`
- `/mnt/disk/xlz/terrabind/splits/bindingdb_test.csv`

Split policy:

- deterministic split by `uniprot_id`

## Stage 3: Structure-Aware CSV

Inputs:

- `/mnt/disk/xlz/terrabind/bindingdb_terrabind.csv`
- `/mnt/disk/zqe/alphafold-data/alphafold3-databases/mmcif_files`
- `/mnt/disk/zqe/alphafold-data/alphafold2-databases/pdb_mmcif/mmcif_files`
- `/mnt/disk/xlz/terrabind/pdb_mmcif`

Outputs:

- `/mnt/disk/xlz/terrabind/bindingdb_terrabind_with_structure.csv`
- `/mnt/disk/xlz/terrabind/pdb_ids_with_structure.txt`
- `/mnt/disk/xlz/terrabind/pdb_structure_sources.csv`

Meaning:

- `bindingdb_terrabind_with_structure.csv` is the affinity CSV augmented with resolved structure information.
- `pdb_ids_with_structure.txt` lists available PDB IDs.
- `pdb_structure_sources.csv` records where each structure file was found.

Current structure availability:

- `108,601` rows with structure
- `12,946` unique resolved PDB IDs

## Stage 4: Structure Supervision

Script:

- `/home/xlz/TerraBind/terrabind_chembert/scripts/prepare_bindingdb_structure.py`

Library:

- `/home/xlz/TerraBind/terrabind_chembert/terrabind_chembert/structure.py`

Main output directory:

- `/mnt/disk/xlz/terrabind/structure_supervision_v1`

Main outputs:

- `/mnt/disk/xlz/terrabind/structure_supervision_v1/manifest.jsonl`
- `/mnt/disk/xlz/terrabind/structure_supervision_v1/failures.jsonl`
- `/mnt/disk/xlz/terrabind/structure_supervision_v1/npz/`
- `/mnt/disk/xlz/terrabind/structure_supervision_v1/metadata/`

What each successful sample contains:

- matched protein chain name
- local alignment boundaries between `target_sequence` and PDB chain
- chain-match identity
- residue numbers and residue positions
- ligand heavy-atom positions
- residue-atom distance matrix
- distogram bin labels

Implementation note:

- Chain matching now uses local sequence alignment instead of naive left alignment or simple window matching.

Current final counts:

- `108,242` successful structure samples
- `359` failed samples

## Stage 5: Structure Quality Classification

Script:

- `/home/xlz/TerraBind/terrabind_chembert/scripts/classify_structure_manifest.py`

Final classification output directory:

- `/mnt/disk/xlz/terrabind/structure_supervision_v1_classified_final`

Outputs:

- `/mnt/disk/xlz/terrabind/structure_supervision_v1_classified_final/bindingdb_structure_high.csv`
- `/mnt/disk/xlz/terrabind/structure_supervision_v1_classified_final/bindingdb_structure_medium.csv`
- `/mnt/disk/xlz/terrabind/structure_supervision_v1_classified_final/bindingdb_structure_low.csv`
- `/mnt/disk/xlz/terrabind/structure_supervision_v1_classified_final/structure_identity_buckets.csv`
- `/mnt/disk/xlz/terrabind/structure_supervision_v1_classified_final/structure_rerun_candidates.csv`
- `/mnt/disk/xlz/terrabind/structure_supervision_v1_classified_final/summary.json`

Thresholds:

- `high`: `identity >= 0.9`
- `medium`: `0.7 <= identity < 0.9`
- `low`: `0.4 <= identity < 0.7`

Current counts:

- `high`: `36,411`
- `medium`: `28,793`
- `low`: `43,038`
- `rerun_candidates`: `359`

## Training Data Recommendations

For affinity-only training:

- use `/mnt/disk/xlz/terrabind/splits/bindingdb_train.csv`
- use `/mnt/disk/xlz/terrabind/splits/bindingdb_val.csv`

For structure-supervised training:

- start with `/mnt/disk/xlz/terrabind/structure_supervision_v1_classified_final/bindingdb_structure_high.csv`
- optionally add `bindingdb_structure_medium.csv` later as weaker supervision
- keep `bindingdb_structure_low.csv` and `structure_rerun_candidates.csv` out of the first joint-training run
