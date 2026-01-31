import argparse
import os
import json
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from chaos_token import AttributeChaosExtractor, ChaosToken
from fuzzy_network import ChaosCluesFNN
from data.dataset import DermMelDataset, PH2SortedDataset


# ============================================================
# CONFIG (defaults; can be overridden by CLI)
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 5
LR = 1e-3
BATCH_SIZE = 8
NUM_WORKERS = 0

DATA_ROOT = r"E:\datasets\Melanoma\DermMel"
PH2_ROOT = r"E:\datasets\Melanoma\PH2_dataset\PH2_sorted"
SEG_MODEL_PATH = r"E:\computer_vision\segmentation\checkpoints\deeplabv3_resnet50_isic.pt"
PROTOTYPE_PATH = r"E:\computer_vision\ProtoCC_Net\anchor_tokens\prototype_pool\prototypes.pt"
META_PATH = r"E:\computer_vision\ProtoCC_Net\anchor_tokens\prototype_pool\prototype_meta.json"


# ============================================================
# UTILITIES
# ============================================================

def _resolve_valid_split(root: str) -> str:
    if os.path.isdir(os.path.join(root, "valid")):
        return "valid"
    if os.path.isdir(os.path.join(root, "val")):
        return "val"
    return "valid"


def compute_metrics(y_true, y_prob):
    # y_prob must be probabilities in [0, 1]
    y_pred = [1 if p > 0.5 else 0 for p in y_prob]
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = float("nan")
    return acc, f1, auc


def plot_history(history: dict, out_path: str):
    epochs = history["epoch"]

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.plot(epochs, history["train_loss"], label="train")
    plt.plot(epochs, history["val_loss"], label="val")
    plt.title("Loss")
    plt.legend()

    plt.subplot(2, 2, 2)
    plt.plot(epochs, history["train_acc"], label="train")
    plt.plot(epochs, history["val_acc"], label="val")
    plt.title("Accuracy")
    plt.legend()

    plt.subplot(2, 2, 3)
    plt.plot(epochs, history["train_f1"], label="train")
    plt.plot(epochs, history["val_f1"], label="val")
    plt.title("F1")
    plt.legend()

    plt.subplot(2, 2, 4)
    plt.plot(epochs, history["train_auc"], label="train")
    plt.plot(epochs, history["val_auc"], label="val")
    plt.title("AUC")
    plt.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_checkpoint(path, epoch, best_metric, history, chaos_token, fuzzy_model, optimizer):
    torch.save(
        {
            "epoch": epoch,
            "best_metric": best_metric,
            "chaos_token": chaos_token.state_dict(),
            "fuzzy_model": fuzzy_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "history": history,
        },
        path,
    )


# ============================================================
# TRAIN / VAL EPOCH
# ============================================================

def run_epoch(loader, train, extractor, chaos_token, fuzzy_model, criterion, optimizer=None):

    chaos_token.train(train)
    fuzzy_model.train(train)

    total_loss = 0.0
    y_true, y_prob = [], []

    for img_paths, labels in tqdm(loader):

        labels = labels.float().to(DEVICE).view(-1)

        cls_tokens, attr_vectors = [], []

        # ----------------------------------------------------
        # PERCEPTION (FROZEN)
        # ----------------------------------------------------
        with torch.no_grad():
            for img_path in img_paths:
                cls, attrs = extractor.extract_cls_and_attr(img_path)
                cls_tokens.append(cls)
                attr_vectors.append(attrs)

        cls_tokens = torch.stack(cls_tokens).to(DEVICE)
        attributes = torch.stack(attr_vectors).to(DEVICE)

        # ----------------------------------------------------
        # CHAOS (TRAINABLE)
        # ----------------------------------------------------
        chaos = chaos_token(cls_tokens)
        chaos = chaos.clamp(0.001, 0.999)

        # ----------------------------------------------------
        # FUZZY REASONING
        # ----------------------------------------------------
        logits, _ = fuzzy_model(chaos, attributes)
        logits = logits.view(-1)

        # BCEWithLogitsLoss expects raw logits
        loss = criterion(logits, labels)

        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            # Hard constraints on chaos membership weights
            if hasattr(fuzzy_model, "enforce_constraints"):
                fuzzy_model.enforce_constraints()

        total_loss += loss.item()

        probs = torch.sigmoid(logits.detach())
        y_true.extend(labels.detach().cpu().tolist())
        y_prob.extend(probs.cpu().tolist())

    avg_loss = total_loss / max(1, len(loader))
    acc, f1, auc = compute_metrics(y_true, y_prob)
    return avg_loss, acc, f1, auc


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Train ProtoCC_Net (ChaosToken + fuzzy reasoning)")
    parser.add_argument("--dataset", choices=["dermmel", "ph2"], default="ph2")
    parser.add_argument("--data-root", default=None, help="Dataset root (overrides built-in defaults)")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.2, help="PH2 train/val split ratio")
    parser.add_argument(
        "--momentum",
        type=float,
        default=0.05,
        help="Running standardizer momentum (higher adapts faster).",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to a checkpoint (.pth) to resume from (uses the checkpoint's run directory)",
    )
    args = parser.parse_args()

    torch.manual_seed(int(args.seed))

    base_dir = os.path.dirname(os.path.abspath(__file__))
    if args.resume:
        resume_path = os.path.abspath(args.resume)
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        run_dir = os.path.dirname(resume_path)
        os.makedirs(run_dir, exist_ok=True)
    else:
        run_dir = os.path.join(base_dir, "runs", f"{args.dataset}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(run_dir, exist_ok=True)

    best_ckpt_path = os.path.join(run_dir, "best.pth")
    last_ckpt_path = os.path.join(run_dir, "last.pth")
    metrics_json_path = os.path.join(run_dir, "metrics.json")
    metrics_csv_path = os.path.join(run_dir, "metrics.csv")
    plots_path = os.path.join(run_dir, "metrics.png")

    # ----------------------------------------------------
    # MODELS
    # ----------------------------------------------------

    extractor = AttributeChaosExtractor(
        seg_model_path=SEG_MODEL_PATH,
        prototype_path=PROTOTYPE_PATH,
        meta_path=META_PATH,
        device=DEVICE,
    )

    for p in extractor.vit.parameters():
        p.requires_grad = False
    for p in extractor.seg_model.parameters():
        p.requires_grad = False

    chaos_token = ChaosToken(dim=768).to(DEVICE)
    num_attributes = len(extractor.meta)
    fuzzy_model = ChaosCluesFNN(num_attributes=num_attributes, momentum=float(args.momentum)).to(DEVICE)

    optimizer = torch.optim.Adam(
        list(chaos_token.parameters()) + list(fuzzy_model.parameters()),
        lr=float(args.lr),
    )

    # Use logits-stable BCE; metrics use sigmoid(logits)
    criterion = nn.BCEWithLogitsLoss()

    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "train_f1": [],
        "train_auc": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
        "val_auc": [],
    }

    # ----------------------------------------------------
    # DATA
    # ----------------------------------------------------

    if args.dataset == "ph2":
        data_root = args.data_root or PH2_ROOT
        train_ds = PH2SortedDataset(data_root, split="train", val_ratio=float(args.val_ratio), seed=int(args.seed))
        val_ds = PH2SortedDataset(data_root, split="val", val_ratio=float(args.val_ratio), seed=int(args.seed))
    else:
        data_root = args.data_root or DATA_ROOT
        valid_split = _resolve_valid_split(data_root)
        train_ds = DermMelDataset(data_root, split="train")
        val_ds = DermMelDataset(data_root, split=valid_split)

    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
    )

    valid_loader = DataLoader(
        val_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
    )

    start_epoch = 1
    best_metric = float("-inf")

    if args.resume:
        ckpt = torch.load(resume_path, map_location=DEVICE)
        if "chaos_token" in ckpt:
            chaos_token.load_state_dict(ckpt["chaos_token"], strict=True)
        if "fuzzy_model" in ckpt:
            fuzzy_model.load_state_dict(ckpt["fuzzy_model"], strict=False)
        if "optimizer" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
            except Exception:
                # Optimizer state may be incompatible if args changed; continue with fresh optimizer.
                pass

        if "history" in ckpt and isinstance(ckpt["history"], dict):
            history = ckpt["history"]

        best_metric = float(ckpt.get("best_metric", best_metric))
        last_epoch = int(ckpt.get("epoch", 0))
        start_epoch = last_epoch + 1

        print(f"Resuming from: {resume_path}")
        print(f"Run dir: {run_dir}")
        print(f"Start epoch: {start_epoch}")
        print(f"Best metric so far: {best_metric}")

    # Ensure metrics CSV exists with header
    if not os.path.isfile(metrics_csv_path) or os.path.getsize(metrics_csv_path) == 0:
        with open(metrics_csv_path, "w") as f:
            f.write("epoch,train_loss,train_acc,train_f1,train_auc,val_loss,val_acc,val_f1,val_auc\n")

    # ----------------------------------------------------
    # TRAIN LOOP
    # ----------------------------------------------------

    for epoch in range(start_epoch, int(args.epochs) + 1):

        train_loss, train_acc, train_f1, train_auc = run_epoch(
            train_loader, True, extractor, chaos_token, fuzzy_model, criterion, optimizer
        )

        val_loss, val_acc, val_f1, val_auc = run_epoch(
            valid_loader, False, extractor, chaos_token, fuzzy_model, criterion
        )

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["train_f1"].append(train_f1)
        history["train_auc"].append(train_auc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        history["val_auc"].append(val_auc)

        # Persist metrics after every epoch
        with open(metrics_csv_path, "a") as f:
            f.write(
                f"{epoch},{train_loss:.6f},{train_acc:.6f},{train_f1:.6f},{train_auc:.6f},"
                f"{val_loss:.6f},{val_acc:.6f},{val_f1:.6f},{val_auc:.6f}\n"
            )
        with open(metrics_json_path, "w", encoding="utf-8") as f:
            json.dump({**history, "run_dir": run_dir}, f, indent=2)

        plot_history(history, plots_path)

        metric = val_auc if val_auc == val_auc else val_f1

        if metric > best_metric:
            best_metric = metric
            save_checkpoint(best_ckpt_path, epoch, best_metric, history, chaos_token, fuzzy_model, optimizer)

        save_checkpoint(last_ckpt_path, epoch, best_metric, history, chaos_token, fuzzy_model, optimizer)

        print(
            f"Epoch {epoch}/{int(args.epochs)}\n"
            f"  Train → "
            f"Loss: {train_loss:.4f} | "
            f"Acc: {train_acc:.4f} | "
            f"F1: {train_f1:.4f} | "
            f"AUC: {train_auc:.4f}\n"
            f"  Val   → "
            f"Loss: {val_loss:.4f} | "
            f"Acc: {val_acc:.4f} | "
            f"F1: {val_f1:.4f} | "
            f"AUC: {val_auc:.4f}\n"
            f"  Best metric so far: {best_metric:.4f}\n"
        )


if __name__ == "__main__":
    main()
