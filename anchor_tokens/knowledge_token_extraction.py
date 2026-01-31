import os
import torch
import pandas as pd
from PIL import Image
from torchvision import transforms
import torch.nn.functional as F

# ============================================================
# CONFIG
# ============================================================

IMAGE_DIR = r"E:\datasets\Melanoma\PH2_dataset\PH2_sorted\Melanoma"
ANNOTATION_FILE = r"E:\datasets\Melanoma\PH2_dataset\annotated features\ph2_annotation_only.xlsx"
OUTPUT_PATH = "annotated_attribute_tokens.pt"

PATCH_SIZE = 16
MIN_BB_SIZE = 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# LOAD BACKBONE (ViT / DINO compatible)
# ============================================================

import timm

def load_backbone():
    model = timm.create_model(
        "vit_base_patch16_224",
        pretrained=True,
        features_only=False
    )
    model.eval().to(DEVICE)
    return model


# ============================================================
# IMAGE NORMALIZATION (ImageNet)
# ============================================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])


# ============================================================
# PATCH-ALIGNED ATTRIBUTE TOKEN EXTRACTION
# ============================================================

@torch.no_grad()
def extract_attribute_token(model, crop: Image.Image):

    w, h = crop.size

    # pad to patch-aligned size
    new_w = ((w + PATCH_SIZE - 1) // PATCH_SIZE) * PATCH_SIZE
    new_h = ((h + PATCH_SIZE - 1) // PATCH_SIZE) * PATCH_SIZE

    padded = Image.new("RGB", (new_w, new_h))
    padded.paste(crop, (0, 0))

    x = transform(padded).unsqueeze(0).to(DEVICE)

    features = model.forward_features(x)

    # robust patch-token retrieval
    if isinstance(features, dict):
        for key in ["x_norm_patchtokens", "patch_tokens"]:
            if key in features:
                patch_tokens = features[key]
                break
        else:
            raise RuntimeError("Patch tokens not found in model output.")
    else:
        patch_tokens = features[:, 1:, :]  # remove CLS

    # mean-pool patch tokens
    token = patch_tokens.mean(dim=1).squeeze(0)

    # normalize final attribute token
    token = F.normalize(token, dim=0)

    return token.cpu()


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    df = pd.read_excel(ANNOTATION_FILE)
    model = load_backbone()

    attribute_tokens = {}

    print("\nBuilding annotated attribute tokens...\n")

    for idx, row in df.iterrows():

        attr = row["label_name"]
        img_name = row["image_name"]

        x = int(row["bbox_x"])
        y = int(row["bbox_y"])
        w = int(row["bbox_width"])
        h = int(row["bbox_height"])

        img_path = os.path.join(IMAGE_DIR, img_name)
        if not os.path.exists(img_path):
            continue

        img = Image.open(img_path).convert("RGB")
        W, H = img.size

        # clamp bounding box
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(W, x + w)
        y2 = min(H, y + h)

        if x2 <= x1 or y2 <= y1:
            continue

        # filter extremely tiny boxes
        if (x2 - x1) < MIN_BB_SIZE or (y2 - y1) < MIN_BB_SIZE:
            continue

        crop = img.crop((x1, y1, x2, y2))

        token = extract_attribute_token(model, crop)

        attribute_tokens.setdefault(attr, []).append(token)

        if idx % 25 == 0:
            print(f"Processed {idx}/{len(df)} bounding boxes")

    # convert lists → tensors
    for k in attribute_tokens:
        attribute_tokens[k] = torch.stack(attribute_tokens[k])

    torch.save(attribute_tokens, OUTPUT_PATH)

    print("\n✅ DONE")
    print("Saved to:", OUTPUT_PATH)
    print("\nAttribute summary:")

    for k, v in attribute_tokens.items():
        print(f"{k:35s} → {v.shape[0]} tokens")


if __name__ == "__main__":
    main()
