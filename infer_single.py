import argparse
import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from chaos_token import AttributeChaosExtractor, ChaosToken
from fuzzy_network import ChaosCluesFNN, RuleBasedFuzzy

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None

device = 'cuda' if torch.cuda.is_available() else 'cpu'


@torch.no_grad()
def extract_patch_tokens(extractor: AttributeChaosExtractor, image_path: str):
    """Re-run the perception pipeline to get normalized patch tokens for visualization.

    Returns:
        orig_img_pil: original input image (for optional mapping)
        lesion_vis_pil: lesion crop resized to ViT input size (224x224)
        patch_tokens: normalized patch tokens [N, D]
        crop_box: (left, top, right, bottom) box in original image coordinates
    """
    # This mirrors AttributeChaosExtractor.extract_cls_and_attr but keeps patch tokens.
    from PIL import Image
    import torch.nn.functional as F

    img = Image.open(image_path).convert("RGB")
    W, H = img.size

    x = extractor.seg_tf(img).unsqueeze(0).to(extractor.device)
    mask = torch.sigmoid(extractor.seg_model(x)["out"])[0, 0].cpu().numpy()

    mask = Image.fromarray((mask * 255).astype("uint8")).resize((W, H))
    mask = np.array(mask) / 255.0

    ys, xs = np.where(mask > extractor.mask_threshold)
    if len(xs) == 0:
        lesion = img
        crop_box = (0, 0, W, H)
    else:
        left, top, right, bottom = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        lesion = img.crop((left, top, right, bottom))
        crop_box = (left, top, right, bottom)

    # For visualization, draw on the same resized lesion crop used by the ViT.
    # (ViT transform also normalizes; we keep an unnormalized PIL copy for display.)
    lesion_vis = lesion.resize((224, 224))

    vit_input = extractor.vit_tf(lesion).unsqueeze(0).to(extractor.device)
    feats = extractor.vit.forward_features(vit_input)

    if isinstance(feats, dict):
        patches = feats["x_norm_patchtokens"].squeeze(0)
    else:
        patches = feats[:, 1:].squeeze(0)

    patches = F.normalize(patches, dim=1)
    return img, lesion_vis, patches, crop_box


def _grid_from_num_patches(num_patches: int) -> int:
    grid = int(round(num_patches ** 0.5))
    if grid * grid != num_patches:
        raise ValueError(f"Expected square number of patches, got {num_patches}")
    return grid


def _patch_bbox(idx: int, grid: int, img_w: int, img_h: int):
    patch_w = img_w / grid
    patch_h = img_h / grid
    row = idx // grid
    col = idx % grid
    x1 = int(round(col * patch_w))
    y1 = int(round(row * patch_h))
    x2 = int(round((col + 1) * patch_w))
    y2 = int(round((row + 1) * patch_h))
    x1 = max(0, min(img_w - 1, x1))
    y1 = max(0, min(img_h - 1, y1))
    x2 = max(0, min(img_w, x2))
    y2 = max(0, min(img_h, y2))
    return x1, y1, x2, y2

def find_latest_checkpoint(runs_dir: Path) -> Path:
    if not runs_dir.exists():
        raise FileNotFoundError(f"runs dir not found: {runs_dir}")

    run_dirs = [p for p in runs_dir.iterdir() if p.is_dir() and p.name.startswith("dermmel_")]
    if not run_dirs:
        raise FileNotFoundError(f"No run dirs found under: {runs_dir}")

    run_dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    latest = run_dirs[0]

    best = latest / "best.pth"
    last = latest / "last.pth"

    if best.exists():
        return best
    if last.exists():
        return last

    raise FileNotFoundError(f"No best.pth/last.pth found in: {latest}")


@torch.no_grad()
def infer_one(
    image_path: str,
    ckpt_path: str,
    device: str,
    seg_model_path: str,
    prototype_path: str,
    meta_path: str,
    momentum: float = 0.05,
    fuzzy_mode: str = "rules",
    chaos_threshold: float = 0.5,
    attr_high_threshold: float = 0.07,
    rule_logit_mag: float = 5.0,
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    extractor = AttributeChaosExtractor(
        seg_model_path=seg_model_path,
        prototype_path=prototype_path,
        meta_path=meta_path,
        device=device,
    )

    # Perception frozen
    for p in extractor.vit.parameters():
        p.requires_grad = False
    for p in extractor.seg_model.parameters():
        p.requires_grad = False

    chaos_token = ChaosToken(dim=768).to(device)
    num_attributes = len(extractor.meta)
    if str(fuzzy_mode).lower() == "rules":
        fuzzy_model = RuleBasedFuzzy(
            chaos_threshold=float(chaos_threshold),
            attr_high_threshold=float(attr_high_threshold),
            logit_mag=float(rule_logit_mag),
        ).to(device)
    else:
        fuzzy_model = ChaosCluesFNN(num_attributes=num_attributes, momentum=float(momentum)).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    chaos_token.load_state_dict(ckpt["chaos_token"], strict=True)
    if str(fuzzy_mode).lower() != "rules" and "fuzzy_model" in ckpt:
        fuzzy_model.load_state_dict(ckpt["fuzzy_model"], strict=False)

    chaos_token.eval()
    fuzzy_model.eval()

    cls, attrs = extractor.extract_cls_and_attr(image_path)
    cls = cls.unsqueeze(0).to(device)
    attrs = attrs.unsqueeze(0).to(device)

    chaos = chaos_token(cls)  # [B]
    logits, rules = fuzzy_model(chaos, attrs)
    prob = torch.sigmoid(logits.view(-1))[0].item()


    pred = "Melanoma" if prob > 0.5 else "Benign"

    # Attribute names follow meta JSON insertion order (same order used during extraction)
    attr_names = list(extractor.meta.keys())
    attr_scores = attrs.view(-1).detach().cpu().tolist()
    attribute_scores = {name: float(score) for name, score in zip(attr_names, attr_scores)}

    return {
        "image": image_path,
        "checkpoint": ckpt_path,
        "device": device,
        "prob_melanoma": prob,
        "prediction": pred,
        "chaos": float(chaos.view(-1)[0].item()),
        "rules": rules.view(-1).detach().cpu().tolist(),
        "attribute_scores": attribute_scores,
    }


def visualize_selected_attributes(
    lesion_vis_pil,
    patch_tokens,
    prototypes,
    meta,
    attribute_scores,
    chaos: float | None = None,
    prob_melanoma: float | None = None,
    prediction: str | None = None,
    threshold=0.07,
    top_k=5,
    alpha=0.5,
    save_path: str | None = None,
    show: bool = False,
    orig_image_pil=None,
    crop_box=None,
    space: str = "lesion",
):
    """
    Draw bounding boxes for top-K contributing tokens per attribute.
    Outputs a single comparison figure: Original + one panel per selected attribute.
    """

    if space not in {"lesion", "original"}:
        raise ValueError("space must be 'lesion' or 'original'")

    lesion_np = np.array(lesion_vis_pil)
    lesion_h, lesion_w = lesion_np.shape[:2]

    if space == "original":
        if orig_image_pil is None or crop_box is None:
            raise ValueError("orig_image_pil and crop_box are required when space='original'")
        base_np = np.array(orig_image_pil)
        base_h, base_w = base_np.shape[:2]
    else:
        base_np = lesion_np
        base_h, base_w = lesion_h, lesion_w

    num_patches = patch_tokens.shape[0]
    grid = _grid_from_num_patches(int(num_patches))

    selected = {
        k: v for k, v in attribute_scores.items()
        if v >= threshold
    }

    print("\nToken visualization for attributes ≥", threshold)
    if len(selected) == 0:
        # Still save an image so users can confirm the pipeline and output path.
        fig, ax = plt.subplots(1, 1, figsize=(5, 5))
        ax.imshow(base_np)
        title = f"No attributes ≥ {threshold}"
        if chaos is not None:
            title += f" | chaos={chaos:.3f}"
        ax.set_title(title)
        ax.axis("off")
        plt.tight_layout()
        if save_path is not None:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            print("Saved visualization to:", save_path)
        if show:
            plt.show()
        plt.close(fig)
        return save_path

    def _draw_chaos_gauge(ax, chaos_value: float):
        # Simple 0..1 bar gauge
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(plt.Rectangle((0.05, 0.45), 0.90, 0.10, fill=False, linewidth=2))
        fill_w = max(0.0, min(1.0, float(chaos_value))) * 0.90
        ax.add_patch(plt.Rectangle((0.05, 0.45), fill_w, 0.10, color="#1f77b4"))
        ax.text(0.5, 0.70, "Chaos Token", ha="center", va="center", fontsize=12)
        ax.text(0.5, 0.25, f"{float(chaos_value):.3f}", ha="center", va="center", fontsize=14)

        pattern_msg = (
            "chaos pattern detected" if float(chaos_value) >= 0.5 else "no chaos pattern detected"
        )
        ax.text(0.5, 0.86, pattern_msg, ha="center", va="center", fontsize=10)

        if prob_melanoma is not None:
            ax.text(0.5, 0.12, f"P(melanoma)={float(prob_melanoma):.3f}", ha="center", va="center", fontsize=10)
        if prediction is not None:
            ax.text(0.5, 0.04, f"Pred={prediction}", ha="center", va="center", fontsize=10)

    # Create a single comparison figure
    has_chaos_panel = chaos is not None
    ncols = len(selected) + 1 + (1 if has_chaos_panel else 0)
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))
    if ncols == 1:
        axes = [axes]

    start_idx = 0
    if has_chaos_panel:
        _draw_chaos_gauge(axes[0], float(chaos))
        start_idx = 1

    axes[start_idx].imshow(base_np)
    axes[start_idx].set_title("Input" if space == "lesion" else "Original")
    axes[start_idx].axis("off")

    for ax, (attr, score) in zip(axes[start_idx + 1 :], selected.items()):
        proto_ids = meta[attr]["prototype_indices"]
        attr_protos = prototypes[proto_ids]

        sim = torch.matmul(attr_protos, patch_tokens.T)
        patch_scores = sim.max(dim=0).values
        _, top_idxs = torch.topk(patch_scores, min(top_k, patch_scores.numel()))

        img_vis = base_np.copy()

        # Precompute boxes
        boxes = []
        for idx in top_idxs.tolist():
            x1_l, y1_l, x2_l, y2_l = _patch_bbox(int(idx), grid, lesion_w, lesion_h)
            if space == "lesion":
                boxes.append((x1_l, y1_l, x2_l, y2_l))
            else:
                left, top, right, bottom = crop_box
                crop_w = max(1, right - left)
                crop_h = max(1, bottom - top)

                # Map lesion(224x224) coords back into the crop in original image
                x1 = int(round(left + (x1_l / lesion_w) * crop_w))
                y1 = int(round(top + (y1_l / lesion_h) * crop_h))
                x2 = int(round(left + (x2_l / lesion_w) * crop_w))
                y2 = int(round(top + (y2_l / lesion_h) * crop_h))

                x1 = max(0, min(base_w - 1, x1))
                y1 = max(0, min(base_h - 1, y1))
                x2 = max(0, min(base_w, x2))
                y2 = max(0, min(base_h, y2))
                boxes.append((x1, y1, x2, y2))

        # Draw boxes using cv2 when available, otherwise PIL.
        if cv2 is not None:
            for rank, (x1, y1, x2, y2) in enumerate(boxes, start=1):
                color = (255, 0, 0) if rank == 1 else (0, 255, 0)
                cv2.rectangle(img_vis, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    img_vis,
                    f"{rank}",
                    (x1 + 2, y1 + 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )
        else:
            from PIL import Image, ImageDraw

            pil_img = Image.fromarray(img_vis)
            draw = ImageDraw.Draw(pil_img)
            for rank, (x1, y1, x2, y2) in enumerate(boxes, start=1):
                color = (255, 0, 0) if rank == 1 else (0, 255, 0)
                draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                draw.text((x1 + 2, y1 + 2), str(rank), fill=color)
            img_vis = np.array(pil_img)

        # Optional alpha blend back to original (helps readability)
        img_vis = (base_np * (1 - alpha) + img_vis * alpha).astype(np.uint8)

        ax.imshow(img_vis)
        ax.set_title(f"{attr}\nscore={score:.3f}")
        ax.axis("off")

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print("Saved visualization to:", save_path)
    if show:
        plt.show()
    plt.close(fig)
    return save_path



def main():
    def resolve_viz_out(viz_out: str | None, image_path: str) -> str:
        """Resolve --viz-out into a concrete .png filepath.

        - If viz_out is a file path with a suffix (e.g. .png), use it.
        - Otherwise treat viz_out as a directory.
        - If viz_out is None, default to E:\\computer_vision\\ProtoCC_Net\\infer_output/<image>_viz_selected_attributes.png
        """

        image_stem = Path(image_path).stem
        default_dir = Path(r"E:\computer_vision\ProtoCC_Net\infer_output")
        out = Path(viz_out) if viz_out else default_dir

        # Treat as directory if no suffix or if it already exists as a directory.
        if out.exists() and out.is_dir():
            out_dir = out
            out_file = out_dir / f"{image_stem}_viz_selected_attributes.png"
        elif out.suffix:
            out_dir = out.parent
            out_file = out
        else:
            out_dir = out
            out_file = out_dir / f"{image_stem}_viz_selected_attributes.png"

        out_dir.mkdir(parents=True, exist_ok=True)
        if out_file.suffix.lower() != ".png":
            out_file = out_file.with_suffix(".png")
        return str(out_file)

    parser = argparse.ArgumentParser(description="Infer melanoma vs benign for a single image")
    parser.add_argument("--image", required=True, help="Path to image file")
    parser.add_argument(
        "--ckpt",
        default=r"E:/computer_vision/ProtoCC_Net/runs/dermmel_20260121_011544/best.pth",
        help="Path to checkpoint .pth ",
    )
    parser.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    parser.add_argument("--debug", action="store_true", help="Print internal fuzzy memberships/logit components")
    parser.add_argument(
        "--momentum",
        type=float,
        default=0.05,
        help="Running standardizer momentum (higher adapts faster).",
    )
    parser.add_argument(
        "--fuzzy-mode",
        choices=["rules", "neuro"],
        default="rules",
        help="Use deterministic rules (recommended) or the neuro-fuzzy model from the checkpoint.",
    )
    parser.add_argument(
        "--chaos-threshold",
        type=float,
        default=0.5,
        help="Rule mode: chaos >= threshold is treated as high.",
    )
    parser.add_argument(
        "--attr-high-threshold",
        type=float,
        default=0.07,
        help="Rule mode: any attribute >= threshold counts as high.",
    )
    parser.add_argument(
        "--rule-logit-mag",
        type=float,
        default=5.0,
        help="Rule mode: output logits are +/- this magnitude.",
    )

    # Defaults match main.py
    parser.add_argument("--seg-model", default=r"E:/computer_vision/segmentation/checkpoints/deeplabv3_resnet50_isic.pt")
    parser.add_argument("--prototypes", default=r"E:/computer_vision/ProtoCC_Net/anchor_tokens/prototype_pool/prototypes.pt")
    parser.add_argument("--meta", default=r"E:/computer_vision/ProtoCC_Net/anchor_tokens/prototype_pool/prototype_meta.json")

    parser.add_argument("--viz", action="store_true", help="Visualize selected attributes as patch heatmaps")
    parser.add_argument("--viz-threshold", type=float, default=0.07, help="Attribute score threshold")
    parser.add_argument("--viz-alpha", type=float, default=0.5, help="Overlay alpha")
    parser.add_argument(
        "--viz-out",
        default=r"E:/computer_vision/ProtoCC_Net/infer_output",
        help="Output PNG path (file or directory) for visualization",
    )
    parser.add_argument("--viz-show", action="store_true", help="Show matplotlib window (if supported)")
    parser.add_argument(
        "--viz-space",
        choices=["lesion", "original"],
        default="lesion",
        help="Draw bboxes on lesion crop (ViT input) or map them back to the original image",
    )

    args = parser.parse_args()

    image_path = args.image
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    if args.ckpt is None:
        runs_dir = Path(__file__).resolve().parent / "runs"
        ckpt_path = str(find_latest_checkpoint(runs_dir))
    else:
        ckpt_path = args.ckpt
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    result = infer_one(
        image_path=image_path,
        ckpt_path=ckpt_path,
        device=args.device,
        seg_model_path=args.seg_model,
        prototype_path=args.prototypes,
        meta_path=args.meta,
        momentum=args.momentum,
        fuzzy_mode=args.fuzzy_mode,
        chaos_threshold=args.chaos_threshold,
        attr_high_threshold=args.attr_high_threshold,
        rule_logit_mag=args.rule_logit_mag,
    )

    print("=== Inference Result ===")
    print("Image:", result["image"])
    print("Checkpoint:", result["checkpoint"])
    print("Device:", result["device"])
    print("P(melanoma):", f"{result['prob_melanoma']:.4f}")
    print("Prediction:", result["prediction"])
    print("Chaos:", f"{result['chaos']:.4f}")

    if args.debug:
        # Recreate the fuzzy model to compute intermediate values.
        num_attributes = len(result["attribute_scores"])
        if str(args.fuzzy_mode).lower() == "rules":
            fuzzy_model = RuleBasedFuzzy(
                chaos_threshold=float(args.chaos_threshold),
                attr_high_threshold=float(args.attr_high_threshold),
                logit_mag=float(args.rule_logit_mag),
            ).to(result["device"])
        else:
            fuzzy_model = ChaosCluesFNN(num_attributes=num_attributes, momentum=float(args.momentum)).to(result["device"])
            ckpt = torch.load(result["checkpoint"], map_location=result["device"])
            if "fuzzy_model" in ckpt:
                fuzzy_model.load_state_dict(ckpt["fuzzy_model"], strict=False)
        fuzzy_model.eval()

        chaos = torch.tensor([result["chaos"]], device=result["device"], dtype=torch.float32)
        attrs = torch.tensor(
            [list(result["attribute_scores"].values())],
            device=result["device"],
            dtype=torch.float32,
        )

        if chaos.dim() == 1:
            chaos_2d = chaos.unsqueeze(1)
        else:
            chaos_2d = chaos

        x = torch.cat([chaos_2d, attrs], dim=1)  # [B, 1+num_attr]
        logits, mu = fuzzy_model(chaos, attrs)
        prob_dbg = torch.sigmoid(logits.view(-1))[0].item()

        print("\n=== Debug: Fuzzy Internals ===")
        print(f"fuzzy_mode={args.fuzzy_mode}")
        print(f"raw_x[0,:5]={x[0,:5].detach().cpu().numpy().round(4).tolist()}")
        print(f"logit={logits.view(-1)[0].item():.4f} sigmoid(logit)={prob_dbg:.4f}")

        if str(args.fuzzy_mode).lower() == "rules":
            # mu here is the rule-state tensor [chaos_high, any_attr_high, melanoma_rule]
            chaos_high, any_attr_high, melanoma_rule = mu[0].detach().cpu().tolist()
            max_attr = float(attrs.max(dim=1).values[0].item())
            print(
                f"rule: chaos_high={chaos_high:.0f} any_attr_high={any_attr_high:.0f} -> melanoma={melanoma_rule:.0f}"
            )
            print(
                f"thresholds: chaos>={float(args.chaos_threshold):.3f}, attr>={float(args.attr_high_threshold):.3f}, max_attr={max_attr:.4f}"
            )
            return

        x_scaled = fuzzy_model.standardizer(x)

        n_inputs = x.shape[1]
        mu_low = mu[:, 0:n_inputs]
        mu_mid = mu[:, n_inputs : 2 * n_inputs]
        mu_high = mu[:, 2 * n_inputs : 3 * n_inputs]

        # Contribution breakdown: reasoner is linear on mu
        w = fuzzy_model.reasoner.weight.view(-1)  # [num_inputs*3]
        contrib = (mu.view(-1) * w).detach().cpu().numpy()

        input_names = ["chaos"] + list(result["attribute_scores"].keys())
        feat_labels = []
        for i, name in enumerate(input_names):
            feat_labels.append(f"{name}:low")
        for i, name in enumerate(input_names):
            feat_labels.append(f"{name}:mid")
        for i, name in enumerate(input_names):
            feat_labels.append(f"{name}:high")

        # Get top contributors
        top_pos = contrib.argsort()[-5:][::-1]
        top_neg = contrib.argsort()[:5]

        print(f"num_inputs={n_inputs} (chaos + {num_attributes} attributes)")
        print(f"std_x01[0,:5]={x_scaled[0,:5].detach().cpu().numpy().round(4).tolist()}")
        print(
            "chaos_membership(low,mid,high)="
            f"({mu_low[0,0].item():.4f}, {mu_mid[0,0].item():.4f}, {mu_high[0,0].item():.4f})"
        )
        print("\nTop + contributions (mu * weight):")
        for idx in top_pos:
            print(f"  {feat_labels[int(idx)]:45s} : {float(contrib[int(idx)]): .4f}")
        print("Top - contributions (mu * weight):")
        for idx in top_neg:
            print(f"  {feat_labels[int(idx)]:45s} : {float(contrib[int(idx)]): .4f}")

    # Print attribute score tokens (prototype-aggregated attribute scores)
    print("\n=== Attribute Score Tokens ===")
    attr_items = sorted(result["attribute_scores"].items(), key=lambda kv: -kv[1])
    for name, score in attr_items:
        print(f"{name:35s} : {score:.4f}")

    if args.viz:
        # Re-create extractor (same as in infer_one) to get patch tokens + prototypes/meta
        extractor = AttributeChaosExtractor(
            seg_model_path=args.seg_model,
            prototype_path=args.prototypes,
            meta_path=args.meta,
            device=(args.device or device),
        )

        orig_image_pil, lesion_vis_pil, patch_tokens, crop_box = extract_patch_tokens(extractor, image_path)
        prototypes = extractor.prototypes
        meta = extractor.meta

        out_path = resolve_viz_out(args.viz_out, image_path)
        print("\nSaving attribute-token visualization to:", out_path)

        visualize_selected_attributes(
            lesion_vis_pil=lesion_vis_pil,
            patch_tokens=patch_tokens,
            prototypes=prototypes,
            meta=meta,
            attribute_scores=result["attribute_scores"],
            chaos=float(result.get("chaos")) if result.get("chaos") is not None else None,
            prob_melanoma=float(result.get("prob_melanoma")) if result.get("prob_melanoma") is not None else None,
            prediction=str(result.get("prediction")) if result.get("prediction") is not None else None,
            threshold=args.viz_threshold,
            save_path=out_path,
            show=args.viz_show,
            orig_image_pil=orig_image_pil,
            crop_box=crop_box,
            space=args.viz_space,
        )




if __name__ == "__main__":
    main()
