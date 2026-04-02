from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import torch
import numpy as np
from torch import nn, optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from terrabind_chembert import TerraBindChemBERTConfig, TerraBindChemBERTModel
from terrabind_chembert.datasets import (
    BindingDBAffinityDataset,
    BindingDBCollator,
    BindingDBStructureCollator,
    BindingDBStructureDataset,
)
from terrabind_chembert.losses import affinity_huber_relative_loss, masked_distogram_loss


def load_tokenizer(model_name: str):
    return AutoTokenizer.from_pretrained(model_name, local_files_only=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TerraBind-ChemBERT on cleaned BindingDB CSV.")
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", default=None)
    parser.add_argument("--output-dir", default="checkpoints/bindingdb")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-val-examples", type=int, default=None)
    parser.add_argument("--max-protein-length", type=int, default=1024)
    parser.add_argument("--max-ligand-length", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--structure-batch-size", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--huber-delta", type=float, default=1.0)
    parser.add_argument("--relative-loss-weight", type=float, default=1.0)
    parser.add_argument("--distogram-loss-weight", type=float, default=0.0)
    parser.add_argument("--save-full-model", action="store_true")
    parser.add_argument("--protein-model-name", default=None)
    parser.add_argument("--ligand-model-name", default=None)
    parser.add_argument("--structure-train-csv", default=None)
    parser.add_argument("--structure-val-csv", default=None)
    parser.add_argument(
        "--affinity-types",
        nargs="+",
        default=["Ki", "Kd", "IC50", "EC50"],
        choices=["Ki", "Kd", "IC50", "EC50"],
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def distributed_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def distributed_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def is_distributed() -> bool:
    return distributed_world_size() > 1


def is_main_process() -> bool:
    return distributed_rank() == 0


def setup_distributed(device_arg: str) -> torch.device:
    if not is_distributed():
        return resolve_device(device_arg)
    if not torch.cuda.is_available():
        raise RuntimeError("Distributed training requires CUDA in this setup.")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group(backend="nccl")
    return torch.device("cuda", local_rank)


def cleanup_distributed() -> None:
    if is_distributed() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def set_seed(seed: int) -> None:
    rank = distributed_rank()
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + rank)


def checkpoint_model_state(model: TerraBindChemBERTModel, save_full_model: bool) -> dict[str, torch.Tensor]:
    state = model.state_dict()
    if save_full_model:
        return state
    excluded_prefixes = (
        "protein_encoder.backbone.",
        "ligand_encoder.backbone.",
    )
    return {key: value for key, value in state.items() if not key.startswith(excluded_prefixes)}


def save_checkpoint(
    path: Path,
    model: TerraBindChemBERTModel,
    optimizer: optim.Optimizer,
    config: TerraBindChemBERTConfig,
    args: argparse.Namespace,
    step: int,
    epoch: int,
    best_val_loss: float,
) -> None:
    if not is_main_process():
        return
    torch.save(
        {
            "model": checkpoint_model_state(model, save_full_model=args.save_full_model),
            "optimizer": optimizer.state_dict(),
            "config": config,
            "step": step,
            "epoch": epoch,
            "args": vars(args),
            "best_val_loss": best_val_loss,
            "save_full_model": args.save_full_model,
        },
        path,
    )
    print(f"saved={path}")


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return moved


def reduce_scalar(value: float) -> float:
    if not is_distributed():
        return value
    tensor = torch.tensor([value], device=torch.device("cuda", int(os.environ["LOCAL_RANK"])), dtype=torch.float64)
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
    return tensor.item()


@torch.no_grad()
def evaluate(
    model: TerraBindChemBERTModel | DistributedDataParallel,
    dataloader: DataLoader,
    device: torch.device,
    huber_delta: float,
    relative_loss_weight: float,
    distogram_loss_weight: float,
) -> tuple[float, float, float, float]:
    model.eval()
    total_loss = 0.0
    total_huber = 0.0
    total_relative = 0.0
    total_distogram = 0.0
    total_examples = 0
    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        outputs = model(
            protein_input_ids=batch["protein_input_ids"],
            protein_attention_mask=batch["protein_attention_mask"],
            ligand_input_ids=batch["ligand_input_ids"],
            ligand_attention_mask=batch["ligand_attention_mask"],
            ligand_atom_token_index=batch["ligand_atom_token_index"],
            ligand_atom_mask=batch["ligand_atom_mask"],
        )
        loss, metrics = affinity_huber_relative_loss(
            outputs["affinity"],
            batch["affinity_target"],
            delta=huber_delta,
            relative_weight=relative_loss_weight,
        )
        distogram = outputs["affinity"].new_zeros(())
        if distogram_loss_weight > 0 and "distogram_target" in batch:
            distogram = masked_distogram_loss(
                outputs["distogram_logits"],
                batch["distogram_target"],
                batch["distogram_target_mask"],
            )
            loss = loss + distogram_loss_weight * distogram
        batch_size = batch["affinity_target"].size(0)
        total_loss += loss.item() * batch_size
        total_huber += metrics["huber"].item() * batch_size
        total_relative += metrics["relative"].item() * batch_size
        total_distogram += distogram.item() * batch_size
        total_examples += batch_size
    total_loss = reduce_scalar(total_loss)
    total_huber = reduce_scalar(total_huber)
    total_relative = reduce_scalar(total_relative)
    total_distogram = reduce_scalar(total_distogram)
    total_examples = int(reduce_scalar(float(total_examples)))
    denom = max(total_examples, 1)
    return total_loss / denom, total_huber / denom, total_relative / denom, total_distogram / denom


@torch.no_grad()
def evaluate_structure(
    model: TerraBindChemBERTModel | DistributedDataParallel,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total_distogram = 0.0
    total_examples = 0
    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        outputs = model(
            protein_input_ids=batch["protein_input_ids"],
            protein_attention_mask=batch["protein_attention_mask"],
            ligand_input_ids=batch["ligand_input_ids"],
            ligand_attention_mask=batch["ligand_attention_mask"],
            ligand_atom_token_index=batch["ligand_atom_token_index"],
            ligand_atom_mask=batch["ligand_atom_mask"],
        )
        distogram = masked_distogram_loss(
            outputs["distogram_logits"],
            batch["distogram_target"],
            batch["distogram_target_mask"],
        )
        batch_size = batch["affinity_target"].size(0)
        total_distogram += distogram.item() * batch_size
        total_examples += batch_size
    total_distogram = reduce_scalar(total_distogram)
    total_examples = int(reduce_scalar(float(total_examples)))
    return total_distogram / max(total_examples, 1)


def main() -> None:
    args = parse_args()
    device = setup_distributed(args.device)
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    if is_main_process():
        output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"

    config = TerraBindChemBERTConfig()
    if args.protein_model_name:
        config.protein_model_name = args.protein_model_name
    if args.ligand_model_name:
        config.ligand_model_name = args.ligand_model_name
    protein_tokenizer = load_tokenizer(config.protein_model_name)
    ligand_tokenizer = load_tokenizer(config.ligand_model_name)

    affinity_types = set(args.affinity_types)
    affinity_collator = BindingDBCollator(
        protein_tokenizer=protein_tokenizer,
        ligand_tokenizer=ligand_tokenizer,
        max_protein_length=args.max_protein_length,
        max_ligand_length=args.max_ligand_length,
    )
    structure_collator = BindingDBStructureCollator(
        protein_tokenizer=protein_tokenizer,
        ligand_tokenizer=ligand_tokenizer,
        max_protein_length=args.max_protein_length,
        max_ligand_length=args.max_ligand_length,
    )
    train_dataset = BindingDBAffinityDataset(
        csv_path=args.train_csv,
        max_examples=args.max_train_examples,
        affinity_types=affinity_types,
    )
    train_sampler = DistributedSampler(train_dataset, shuffle=True) if is_distributed() else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        collate_fn=affinity_collator,
    )
    structure_train_loader = None
    structure_train_sampler = None
    if args.structure_train_csv:
        structure_train_dataset = BindingDBStructureDataset(
            csv_path=args.structure_train_csv,
            max_examples=args.max_train_examples,
            affinity_types=affinity_types,
        )
        structure_train_sampler = DistributedSampler(structure_train_dataset, shuffle=True) if is_distributed() else None
        structure_train_loader = DataLoader(
            structure_train_dataset,
            batch_size=args.structure_batch_size or args.batch_size,
            shuffle=structure_train_sampler is None,
            sampler=structure_train_sampler,
            num_workers=args.num_workers,
            collate_fn=structure_collator,
        )

    val_loader = None
    if args.val_csv:
        val_dataset = BindingDBAffinityDataset(
            csv_path=args.val_csv,
            max_examples=args.max_val_examples,
            affinity_types=affinity_types,
        )
        val_sampler = DistributedSampler(val_dataset, shuffle=False) if is_distributed() else None
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=val_sampler,
            num_workers=args.num_workers,
            collate_fn=affinity_collator,
        )
    structure_val_loader = None
    if args.structure_val_csv:
        structure_val_dataset = BindingDBStructureDataset(
            csv_path=args.structure_val_csv,
            max_examples=args.max_val_examples,
            affinity_types=affinity_types,
        )
        structure_val_sampler = DistributedSampler(structure_val_dataset, shuffle=False) if is_distributed() else None
        structure_val_loader = DataLoader(
            structure_val_dataset,
            batch_size=args.structure_batch_size or args.batch_size,
            shuffle=False,
            sampler=structure_val_sampler,
            num_workers=args.num_workers,
            collate_fn=structure_collator,
        )

    model = TerraBindChemBERTModel(config).to(device)
    if is_distributed():
        model = DistributedDataParallel(
            model,
            device_ids=[device.index],
            output_device=device.index,
            find_unused_parameters=False,
        )
    optimizer = optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"], strict=checkpoint.get("save_full_model", False))
        optimizer.load_state_dict(checkpoint["optimizer"])
        global_step = checkpoint.get("step", 0)
        start_epoch = checkpoint.get("epoch", 0) + 1
        best_val_loss = checkpoint.get("best_val_loss", best_val_loss)
        if is_main_process():
            print(f"resumed={args.resume} epoch={start_epoch} step={global_step}")

    try:
        for epoch in range(start_epoch, start_epoch + args.epochs):
            model.train()
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            if structure_train_sampler is not None:
                structure_train_sampler.set_epoch(epoch)
            structure_iter = iter(structure_train_loader) if structure_train_loader is not None else None
            for batch_index, batch in enumerate(train_loader):
                batch = move_batch_to_device(batch, device)
                outputs = model(
                    protein_input_ids=batch["protein_input_ids"],
                    protein_attention_mask=batch["protein_attention_mask"],
                    ligand_input_ids=batch["ligand_input_ids"],
                    ligand_attention_mask=batch["ligand_attention_mask"],
                    ligand_atom_token_index=batch["ligand_atom_token_index"],
                    ligand_atom_mask=batch["ligand_atom_mask"],
                )
                loss, loss_metrics = affinity_huber_relative_loss(
                    outputs["affinity"],
                    batch["affinity_target"],
                    delta=args.huber_delta,
                    relative_weight=args.relative_loss_weight,
                )
                distogram_loss = outputs["affinity"].new_zeros(())
                if args.distogram_loss_weight > 0 and structure_iter is not None:
                    try:
                        structure_batch = next(structure_iter)
                    except StopIteration:
                        if structure_train_sampler is not None:
                            structure_train_sampler.set_epoch(epoch + global_step + 1)
                        structure_iter = iter(structure_train_loader)
                        structure_batch = next(structure_iter)
                    structure_batch = move_batch_to_device(structure_batch, device)
                    structure_outputs = model(
                        protein_input_ids=structure_batch["protein_input_ids"],
                        protein_attention_mask=structure_batch["protein_attention_mask"],
                        ligand_input_ids=structure_batch["ligand_input_ids"],
                        ligand_attention_mask=structure_batch["ligand_attention_mask"],
                        ligand_atom_token_index=structure_batch["ligand_atom_token_index"],
                        ligand_atom_mask=structure_batch["ligand_atom_mask"],
                    )
                    distogram_loss = masked_distogram_loss(
                        structure_outputs["distogram_logits"],
                        structure_batch["distogram_target"],
                        structure_batch["distogram_target_mask"],
                    )
                loss = loss + args.distogram_loss_weight * distogram_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                if global_step % args.log_every == 0 and is_main_process():
                    payload = {
                        "event": "train",
                        "epoch": epoch,
                        "step": global_step,
                        "batch": batch_index,
                        "loss": loss.item(),
                        "huber_loss": loss_metrics["huber"].item(),
                        "relative_loss": loss_metrics["relative"].item(),
                        "distogram_loss": distogram_loss.item(),
                        "batch_size": int(batch["affinity_target"].size(0)),
                        "world_size": distributed_world_size(),
                    }
                    print(
                        f"epoch={epoch} step={global_step} batch={batch_index} "
                        f"loss={loss.item():.4f} huber={loss_metrics['huber'].item():.4f} "
                        f"rel={loss_metrics['relative'].item():.4f} dist={distogram_loss.item():.4f} "
                        f"batch_size={batch['affinity_target'].size(0)} world_size={distributed_world_size()}"
                    )
                    with metrics_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(payload) + "\n")

                if global_step > 0 and global_step % args.save_every == 0:
                    checkpoint_path = output_dir / f"step_{global_step:06d}.pt"
                    save_checkpoint(
                        checkpoint_path,
                        model=model.module if isinstance(model, DistributedDataParallel) else model,
                        optimizer=optimizer,
                        config=config,
                        args=args,
                        step=global_step,
                        epoch=epoch,
                        best_val_loss=best_val_loss,
                    )

                global_step += 1

            epoch_checkpoint = output_dir / f"epoch_{epoch:03d}.pt"
            save_checkpoint(
                epoch_checkpoint,
                model=model.module if isinstance(model, DistributedDataParallel) else model,
                optimizer=optimizer,
                config=config,
                args=args,
                step=global_step,
                epoch=epoch,
                best_val_loss=best_val_loss,
            )

            if val_loader is not None:
                val_loss, val_huber, val_relative, val_distogram = evaluate(
                    model,
                    val_loader,
                    device=device,
                    huber_delta=args.huber_delta,
                    relative_loss_weight=args.relative_loss_weight,
                    distogram_loss_weight=0.0,
                )
                if structure_val_loader is not None and args.distogram_loss_weight > 0:
                    val_distogram = evaluate_structure(
                        model,
                        structure_val_loader,
                        device=device,
                    )
                    val_loss = val_loss + args.distogram_loss_weight * val_distogram
                if is_main_process():
                    print(
                        f"epoch={epoch} val_loss={val_loss:.4f} val_huber={val_huber:.4f} "
                        f"val_rel={val_relative:.4f} val_dist={val_distogram:.4f}"
                    )
                    with metrics_path.open("a", encoding="utf-8") as handle:
                        handle.write(
                            json.dumps(
                                {
                                    "event": "val",
                                    "epoch": epoch,
                                    "step": global_step,
                                    "val_loss": val_loss,
                                    "val_huber_loss": val_huber,
                                    "val_relative_loss": val_relative,
                                    "val_distogram_loss": val_distogram,
                                    "world_size": distributed_world_size(),
                                }
                            )
                            + "\n"
                        )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_path = output_dir / "best.pt"
                    save_checkpoint(
                        best_path,
                        model=model.module if isinstance(model, DistributedDataParallel) else model,
                        optimizer=optimizer,
                        config=config,
                        args=args,
                        step=global_step,
                        epoch=epoch,
                        best_val_loss=best_val_loss,
                    )

        final_path = output_dir / "last.pt"
        save_checkpoint(
            final_path,
            model=model.module if isinstance(model, DistributedDataParallel) else model,
            optimizer=optimizer,
            config=config,
            args=args,
            step=global_step,
            epoch=epoch,
            best_val_loss=best_val_loss,
        )
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
