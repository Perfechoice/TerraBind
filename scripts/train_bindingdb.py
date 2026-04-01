from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from terrabind_chembert import TerraBindChemBERTConfig, TerraBindChemBERTModel
from terrabind_chembert.datasets import BindingDBAffinityDataset, BindingDBCollator
from terrabind_chembert.losses import affinity_huber_relative_loss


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
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--huber-delta", type=float, default=1.0)
    parser.add_argument("--relative-loss-weight", type=float, default=1.0)
    parser.add_argument("--protein-model-name", default=None)
    parser.add_argument("--ligand-model-name", default=None)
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


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return moved


@torch.no_grad()
def evaluate(
    model: TerraBindChemBERTModel,
    dataloader: DataLoader,
    device: torch.device,
    huber_delta: float,
    relative_loss_weight: float,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_huber = 0.0
    total_relative = 0.0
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
        batch_size = batch["affinity_target"].size(0)
        total_loss += loss.item() * batch_size
        total_huber += metrics["huber"].item() * batch_size
        total_relative += metrics["relative"].item() * batch_size
        total_examples += batch_size
    denom = max(total_examples, 1)
    return total_loss / denom, total_huber / denom, total_relative / denom


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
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
    train_dataset = BindingDBAffinityDataset(
        csv_path=args.train_csv,
        max_examples=args.max_train_examples,
        affinity_types=affinity_types,
    )
    collator = BindingDBCollator(
        protein_tokenizer=protein_tokenizer,
        ligand_tokenizer=ligand_tokenizer,
        max_protein_length=args.max_protein_length,
        max_ligand_length=args.max_ligand_length,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collator,
    )

    val_loader = None
    if args.val_csv:
        val_dataset = BindingDBAffinityDataset(
            csv_path=args.val_csv,
            max_examples=args.max_val_examples,
            affinity_types=affinity_types,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collator,
        )

    model = TerraBindChemBERTModel(config).to(device)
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
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        global_step = checkpoint.get("step", 0)
        start_epoch = checkpoint.get("epoch", 0) + 1
        best_val_loss = checkpoint.get("best_val_loss", best_val_loss)
        print(f"resumed={args.resume} epoch={start_epoch} step={global_step}")

    for epoch in range(start_epoch, start_epoch + args.epochs):
        model.train()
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
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            if global_step % args.log_every == 0:
                payload = {
                    "event": "train",
                    "epoch": epoch,
                    "step": global_step,
                    "batch": batch_index,
                    "loss": loss.item(),
                    "huber_loss": loss_metrics["huber"].item(),
                    "relative_loss": loss_metrics["relative"].item(),
                    "batch_size": int(batch["affinity_target"].size(0)),
                }
                print(
                    f"epoch={epoch} step={global_step} batch={batch_index} "
                    f"loss={loss.item():.4f} huber={loss_metrics['huber'].item():.4f} "
                    f"rel={loss_metrics['relative'].item():.4f} "
                    f"batch_size={batch['affinity_target'].size(0)}"
                )
                with metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(payload) + "\n")

            if global_step > 0 and global_step % args.save_every == 0:
                checkpoint_path = output_dir / f"step_{global_step:06d}.pt"
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "config": config,
                        "step": global_step,
                        "epoch": epoch,
                        "args": vars(args),
                        "best_val_loss": best_val_loss,
                    },
                    checkpoint_path,
                )
                print(f"saved={checkpoint_path}")

            global_step += 1

        epoch_checkpoint = output_dir / f"epoch_{epoch:03d}.pt"
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": config,
                "step": global_step,
                "epoch": epoch,
                "args": vars(args),
                "best_val_loss": best_val_loss,
            },
            epoch_checkpoint,
        )
        print(f"saved={epoch_checkpoint}")

        if val_loader is not None:
            val_loss, val_huber, val_relative = evaluate(
                model,
                val_loader,
                device=device,
                huber_delta=args.huber_delta,
                relative_loss_weight=args.relative_loss_weight,
            )
            print(f"epoch={epoch} val_loss={val_loss:.4f} val_huber={val_huber:.4f} val_rel={val_relative:.4f}")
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
                        }
                    )
                    + "\n"
                )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path = output_dir / "best.pt"
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "config": config,
                        "step": global_step,
                        "epoch": epoch,
                        "args": vars(args),
                        "best_val_loss": best_val_loss,
                    },
                    best_path,
                )
                print(f"saved={best_path}")

    final_path = output_dir / "last.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
            "step": global_step,
            "epoch": epoch,
            "args": vars(args),
            "best_val_loss": best_val_loss,
        },
        final_path,
    )
    print(f"saved={final_path}")


if __name__ == "__main__":
    main()
