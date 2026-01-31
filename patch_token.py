import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
import torch.nn.functional as F
import timm

# ============================================================
# CONFIG
# ============================================================

IMAGE_PATH = r"E:\datasets\Melanoma\PH2_dataset\PH2_sorted\Melanoma\IMD061.bmp"
SEG_MODEL_PATH = r"E:\computer_vision\segmentation\checkpoints\deeplabv3_resnet50_isic.pt"
PROTOTYPE_PATH = r"E:\computer_vision\ProtoCC_Net\anchor_tokens\prototype_pool\prototypes.pt"
META_PATH = r"E:\computer_vision\ProtoCC_Net\anchor_tokens\prototype_pool\prototype_meta.json"

IMG_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SAVE_DIR = "prototype_attention_with_segmentation"
os.makedirs(SAVE_DIR, exist_ok=True)

TEMPERATURE = 0.05
MASK_THRESHOLD = 0.7


# ============================================================
# LOAD SEGMENTATION MODEL
# ============================================================

# Use num_classes=2 to match checkpoint
from torchvision.models.segmentation import deeplabv3_resnet50
seg_model = deeplabv3_resnet50(num_classes=2)
# Robust checkpoint loading: use only the contained state_dict/model
ckpt = torch.load(SEG_MODEL_PATH, map_location=DEVICE)
if isinstance(ckpt, dict):
    if 'model' in ckpt:
        state_dict = ckpt['model']
    elif 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    else:
        state_dict = ckpt
else:
    state_dict = ckpt
# Remove possible prefixes
from collections import OrderedDict
new_state_dict = OrderedDict()
for k, v in state_dict.items():
    new_k = k
    if new_k.startswith('module.'):
        new_k = new_k[len('module.'):]
    if new_k.startswith('model.'):
        new_k = new_k[len('model.'):]
    new_state_dict[new_k] = v
res = seg_model.load_state_dict(new_state_dict, strict=False)
print('Segmentation model missing keys:', res.missing_keys)
print('Segmentation model unexpected keys:', res.unexpected_keys)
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
def segment_lesion(img: Image.Image):
    x = seg_transform(img).unsqueeze(0).to(DEVICE)
    out = seg_model(x)["out"]
    mask = torch.sigmoid(out)[0, 0].cpu().numpy()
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
# LOAD IMAGE AND APPLY SEGMENTATION
# ============================================================

img = Image.open(IMAGE_PATH).convert("RGB")
orig_w, orig_h = img.size

mask = segment_lesion(img)

# resize mask back to image size
mask = Image.fromarray((mask * 255).astype(np.uint8))
mask = mask.resize((orig_w, orig_h), Image.BILINEAR)
mask = np.array(mask) / 255.0

binary = mask > MASK_THRESHOLD

ys, xs = np.where(binary)

if len(xs) == 0 or len(ys) == 0:
    raise RuntimeError("Segmentation failed — empty lesion mask.")

x1, x2 = xs.min(), xs.max()
y1, y2 = ys.min(), ys.max()

lesion_crop = img.crop((x1, y1, x2, y2))

# ============================================================
# ViT INPUT
# ============================================================

vit_input = vit_transform(lesion_crop).unsqueeze(0).to(DEVICE)

# ============================================================
# EXTRACT PATCH TOKENS
# ============================================================

with torch.no_grad():
    feats = vit.forward_features(vit_input)

    if isinstance(feats, dict):
        for k in ["x_norm_patchtokens", "patch_tokens"]:
            if k in feats:
                patch_tokens = feats[k]
                break
        else:
            raise RuntimeError("Patch tokens not found.")
    else:
        patch_tokens = feats[:, 1:, :]

patch_tokens = F.normalize(patch_tokens.squeeze(0), dim=1)

# ============================================================
# LOAD PROTOTYPES
# ============================================================

prototypes = torch.load(PROTOTYPE_PATH).to(DEVICE)
prototypes = F.normalize(prototypes, dim=1)

# ============================================================
# SIMILARITY + SOFTMAX
# ============================================================

similarity = torch.matmul(prototypes, patch_tokens.T)
attention = torch.softmax(similarity / TEMPERATURE, dim=1)

# ============================================================
# VISUALIZATION
# ============================================================

def visualize(attn, proto_id):
    attn = attn.reshape(14, 14).cpu().numpy()
    attn = (attn - attn.min()) / (attn.max() - attn.min() + 1e-6)

    plt.figure(figsize=(4, 4))
    plt.imshow(lesion_crop.resize((224, 224)))
    plt.imshow(attn, cmap="jet", alpha=0.5, extent=(0, 224, 224, 0))
    plt.axis("off")
    plt.title(f"Prototype {proto_id}")
    plt.tight_layout()

    path = os.path.join(SAVE_DIR, f"proto_{proto_id}.png")
    plt.savefig(path, dpi=150)
    plt.close()


print("\nGenerating attention maps on lesion-only image...\n")

for i in range(prototypes.shape[0]):
    visualize(attention[i], i)

print(f"\n✅ Saved to: {SAVE_DIR}")
