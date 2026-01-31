import os
import json
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import torch.nn.functional as F
import timm
from collections import OrderedDict

# ============================================================
# CONFIG
# ============================================================

IMAGE_PATH = r"E:\datasets\Melanoma\PH2_dataset\PH2_sorted\Melanoma\IMD061.bmp"
SEG_MODEL_PATH = r"E:\computer_vision\segmentation\checkpoints\deeplabv3_resnet50_isic.pt"

PROTOTYPE_PATH = r"E:\computer_vision\ProtoCC_Net\anchor_tokens\prototype_pool\prototypes.pt"
META_PATH = r"E:\computer_vision\ProtoCC_Net\anchor_tokens\prototype_pool\prototype_meta.json"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
TEMPERATURE = 0.05
MASK_THRESHOLD = 0.5


# ============================================================
# LOAD SEGMENTATION MODEL
# ============================================================

from torchvision.models.segmentation import deeplabv3_resnet50

seg_model = deeplabv3_resnet50(num_classes=2)

ckpt = torch.load(SEG_MODEL_PATH, map_location=DEVICE)
if isinstance(ckpt, dict):
    state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt))
else:
    state_dict = ckpt

new_state_dict = OrderedDict()
for k, v in state_dict.items():
    if k.startswith("module."):
        k = k[len("module."):]
    if k.startswith("model."):
        k = k[len("model."):]
    new_state_dict[k] = v

seg_model.load_state_dict(new_state_dict, strict=False)
seg_model.eval().to(DEVICE)

seg_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])


@torch.no_grad()
def segment_lesion(img):
    x = seg_transform(img).unsqueeze(0).to(DEVICE)
    mask = torch.sigmoid(seg_model(x)["out"])[0, 0].cpu().numpy()
    return mask


# ============================================================
# LOAD ViT BACKBONE
# ============================================================

vit = timm.create_model(
    "vit_base_patch16_224",
    pretrained=True,
    features_only=False
)
vit.eval().to(DEVICE)

vit_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])


# ============================================================
# LOAD IMAGE AND SEGMENT
# ============================================================

img = Image.open(IMAGE_PATH).convert("RGB")
W, H = img.size

mask = segment_lesion(img)
mask = Image.fromarray((mask * 255).astype(np.uint8)).resize((W, H))
mask = np.array(mask) / 255.0

binary = mask > MASK_THRESHOLD
ys, xs = np.where(binary)

x1, x2 = xs.min(), xs.max()
y1, y2 = ys.min(), ys.max()

lesion_crop = img.crop((x1, y1, x2, y2))

vit_input = vit_transform(lesion_crop).unsqueeze(0).to(DEVICE)

# ============================================================
# PATCH TOKENS
# ============================================================

with torch.no_grad():
    feats = vit.forward_features(vit_input)

    if isinstance(feats, dict):
        for k in ["x_norm_patchtokens", "patch_tokens"]:
            if k in feats:
                patch_tokens = feats[k]
                break
        else:
            raise RuntimeError("Patch tokens not found")
    else:
        patch_tokens = feats[:, 1:, :]

patch_tokens = F.normalize(patch_tokens.squeeze(0), dim=1)

num_patches = patch_tokens.shape[0]

# ============================================================
# LOAD PROTOTYPES + META
# ============================================================

prototypes = torch.load(PROTOTYPE_PATH).to(DEVICE)
prototypes = F.normalize(prototypes, dim=1)

with open(META_PATH, "r") as f:
    meta = json.load(f)

# ============================================================
# 🔥 PROTOTYPE–PATCH COMPETITION (FINAL FIX)
# ============================================================

# similarity: [num_prototypes, num_patches]
sim = torch.matmul(prototypes, patch_tokens.T)

# each patch chooses its most likely prototype
proto_competition = torch.softmax(sim / TEMPERATURE, dim=0)

# area-based evidence (normalized)
proto_scores = proto_competition.sum(dim=1) / num_patches

# ============================================================
# ATTRIBUTE AGGREGATION
# ============================================================

attribute_scores = {}

for attr, info in meta.items():
    idxs = info["prototype_indices"]
    attribute_scores[attr] = proto_scores[idxs].max().item()

# ============================================================
# PRINT RESULTS
# ============================================================

print("\n=== ATTRIBUTE SCORES (FINAL FIXED) ===\n")

for k, v in sorted(attribute_scores.items(), key=lambda x: -x[1]):
    print(f"{k:35s} : {v:.3f}")
