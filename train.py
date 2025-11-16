
from __future__ import annotations
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from utils import load_config, set_seed, ensure_dir, AverageMeter, count_parameters
from datasets import make_dataloaders
from models import DA_MLM
from losses import (
    DiceLoss,
    classification_loss,
    domain_adversarial_loss,
    covariance_loss,
    supervised_contrastive_loss,
)

def train_one_epoch(
    model,
    train_loader,
    optimizer,
    scaler,
    device,
    lambda_adv,
    lambda_con,
    lambda_cov,
    temperature,
):
    model.train()
    dice_loss_fn = DiceLoss()
    meters = {k: AverageMeter() for k in ["loss", "cls", "seg", "adv", "con", "cov"]}

    pbar = tqdm(train_loader, desc="Train", leave=False)
    for batch in pbar:
        imgs = batch["image"].to(device)  # [B, 4, D, H, W]
        seg = batch["seg"].to(device)
        labels = batch["label"].to(device)
        domains = batch["domain"].to(device)

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=scaler is not None):
            logits_cls, logits_seg, logits_dom, proj = model(imgs, lambd_adv=lambda_adv)
            loss_cls = classification_loss(logits_cls, labels)
            loss_seg = dice_loss_fn(logits_seg, seg)
            loss_adv = domain_adversarial_loss(logits_dom, domains)
            loss_cov = covariance_loss(proj, domains)
            loss_con = supervised_contrastive_loss(proj, labels, temperature=temperature)

            loss = loss_cls + loss_seg + lambda_adv * loss_adv + lambda_cov * loss_cov + lambda_con * loss_con

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        meters["loss"].update(loss.item(), imgs.size(0))
        meters["cls"].update(loss_cls.item(), imgs.size(0))
        meters["seg"].update(loss_seg.item(), imgs.size(0))
        meters["adv"].update(loss_adv.item(), imgs.size(0))
        meters["con"].update(loss_con.item(), imgs.size(0))
        meters["cov"].update(loss_cov.item(), imgs.size(0))

        pbar.set_postfix({k: f"{v.avg:.3f}" for k, v in meters.items()})

    return {k: v.avg for k, v in meters.items()}

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    dice_loss_fn = DiceLoss()
    meters = {k: AverageMeter() for k in ["loss", "cls", "seg"]}

    for batch in tqdm(loader, desc="Eval", leave=False):
        imgs = batch["image"].to(device)
        seg = batch["seg"].to(device)
        labels = batch["label"].to(device)

        logits_cls, logits_seg, _, _ = model(imgs, lambd_adv=0.0)
        loss_cls = classification_loss(logits_cls, labels)
        loss_seg = dice_loss_fn(logits_seg, seg)
        loss = loss_cls + loss_seg

        meters["loss"].update(loss.item(), imgs.size(0))
        meters["cls"].update(loss_cls.item(), imgs.size(0))
        meters["seg"].update(loss_seg.item(), imgs.size(0))

    return {k: v.avg for k, v in meters.items()}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(42)

    device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")
    out_dir = ensure_dir(cfg["training"]["output_dir"])

    train_loader, val_loader, test_loader = make_dataloaders(
        cfg["data"]["brats_root"],
        cfg["data"]["rembrandt_root"],
        tuple(cfg["data"]["patch_size"]),
        batch_size=cfg["training"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        split={
            "train": cfg["data"]["train_split"],
            "val": cfg["data"]["val_split"],
            "test": cfg["data"]["test_split"],
        },
    )

    model = DA_MLM(
        in_channels=cfg["model"]["in_channels"],
        base_channels=cfg["model"]["base_channels"],
        num_classes_cls=cfg["model"]["num_classes_cls"],
        num_classes_seg=cfg["model"]["num_classes_seg"],
        transformer_dim=cfg["model"]["transformer_dim"],
        transformer_layers=cfg["model"]["transformer_layers"],
        transformer_heads=cfg["model"]["transformer_heads"],
        dropout=cfg["model"]["dropout"],
        patch_size=tuple(cfg["data"]["patch_size"]),
    ).to(device)

    print(f"Trainable parameters: {count_parameters(model) / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    scaler = GradScaler(enabled=cfg["training"]["mixed_precision"])

    start_epoch = 0
    best_val = float("inf")
    checkpoint_path = out_dir / "best_model.pt"

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt.get("epoch", 0)
        best_val = ckpt.get("best_val", best_val)
        print(f"Loaded checkpoint from {args.checkpoint} (epoch {start_epoch})")

    if args.eval_only:
        metrics = evaluate(model, test_loader, device)
        print("Test metrics:", metrics)
        return

    patience = cfg["training"]["patience"]
    no_improve = 0

    for epoch in range(start_epoch, cfg["training"]["max_epochs"]):
        print(f"Epoch {epoch+1}/{cfg['training']['max_epochs']}")
        train_stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            lambda_adv=cfg["adaptation"]["lambda_adv"],
            lambda_con=cfg["adaptation"]["lambda_con"],
            lambda_cov=cfg["adaptation"]["lambda_cov"],
            temperature=cfg["adaptation"]["contrastive_temperature"],
        )
        print("Train:", train_stats)

        val_stats = evaluate(model, val_loader, device)
        print("Val:", val_stats)

        val_loss = val_stats["loss"]
        if val_loss < best_val:
            best_val = val_loss
            no_improve = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch + 1,
                    "best_val": best_val,
                    "config": cfg,
                },
                checkpoint_path,
            )
            print(f"Saved new best model to {checkpoint_path}")
        else:
            no_improve += 1
            if no_improve >= patience:
                print("Early stopping triggered.")
                break

    # Final evaluation on test set
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    test_stats = evaluate(model, test_loader, device)
    print("Test:", test_stats)

if __name__ == "__main__":
    main()
