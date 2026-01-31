import json
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import timm
from collections import OrderedDict
from torchvision.models.segmentation import deeplabv3_resnet50
import torch.nn as nn
import torch.nn.functional as F



class AttributeChaosExtractor:

    def __init__(
        self,
        seg_model_path,
        prototype_path,
        meta_path,
        device="cuda"
    ):
        self.device = device

        # ---------------- segmentation
        self.seg_model = deeplabv3_resnet50(num_classes=2)

        ckpt = torch.load(seg_model_path, map_location=device)
        state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt))
        clean = OrderedDict()
        for k, v in state_dict.items():
            if k.startswith("module."):
                k = k[7:]
            if k.startswith("model."):
                k = k[6:]
            clean[k] = v

        self.seg_model.load_state_dict(clean, strict=False)
        self.seg_model.eval().to(device)

        self.seg_tf = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)
            )
        ])

        # ---------------- ViT
        self.vit = timm.create_model(
            "vit_base_patch16_224",
            pretrained=True
        )
        self.vit.eval().to(device)

        self.vit_tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)
            )
        ])

        # ---------------- prototypes
        self.prototypes = F.normalize(
            torch.load(prototype_path).to(device),
            dim=1
        )

        with open(meta_path, "r") as f:
            self.meta = json.load(f)

        self.temperature = 0.15
        self.mask_threshold = 0.5

    @torch.no_grad()
    def extract_cls_and_attr(self, image_path):

        img = Image.open(image_path).convert("RGB")
        W, H = img.size

        # -------- segmentation
        x = self.seg_tf(img).unsqueeze(0).to(self.device)
        mask = torch.sigmoid(self.seg_model(x)["out"])[0, 0].cpu().numpy()

        mask = Image.fromarray((mask * 255).astype("uint8")).resize((W, H))
        mask = np.array(mask) / 255.0

        ys, xs = np.where(mask > self.mask_threshold)
        if len(xs) == 0:
            lesion = img
        else:
            lesion = img.crop((xs.min(), ys.min(), xs.max(), ys.max()))

        # -------- ViT
        vit_input = self.vit_tf(lesion).unsqueeze(0).to(self.device)
        feats = self.vit.forward_features(vit_input)

        if isinstance(feats, dict):
            cls = feats["x_norm_clstoken"].squeeze(0)
            patches = feats["x_norm_patchtokens"].squeeze(0)
        else:
            cls = feats[:, 0].squeeze(0)
            patches = feats[:, 1:].squeeze(0)

        cls = F.normalize(cls, dim=0)
        patches = F.normalize(patches, dim=1)

        # -------- attribute similarity
        sim = torch.matmul(self.prototypes, patches.T)
        comp = torch.softmax(sim / self.temperature, dim=0)
        proto_scores = comp.sum(dim=1) / patches.shape[0]

        attrs = []
        for attr, info in self.meta.items():
            idxs = info["prototype_indices"]
            attrs.append(proto_scores[idxs].max().item())

        return cls, torch.tensor(attrs)

    @torch.no_grad()
    def extract_all(self, image_path):
        """
        Returns:
            cls_token      [D]
            patch_tokens   [196, D]
            attribute_vec  [num_attributes]
            lesion_crop_pil
        """

        img = Image.open(image_path).convert("RGB")
        W, H = img.size

        x = self.seg_tf(img).unsqueeze(0).to(self.device)
        mask = torch.sigmoid(self.seg_model(x)["out"])[0, 0].cpu().numpy()

        mask = Image.fromarray((mask * 255).astype("uint8")).resize((W, H))
        mask = np.array(mask) / 255.0

        ys, xs = np.where(mask > self.mask_threshold)
        lesion = img if len(xs) == 0 else img.crop((xs.min(), ys.min(), xs.max(), ys.max()))

        vit_input = self.vit_tf(lesion).unsqueeze(0).to(self.device)
        feats = self.vit.forward_features(vit_input)

        if isinstance(feats, dict):
            patch_tokens = feats["x_norm_patchtokens"].squeeze(0)
        else:
            patch_tokens = feats[:, 1:].squeeze(0)

        cls_token = feats[:, 0].squeeze(0)

        patch_tokens = F.normalize(patch_tokens, dim=1)
        cls_token = F.normalize(cls_token, dim=0)

        # attribute scores (same logic as training)
        attributes = self.compute_attribute_scores(patch_tokens)

        return cls_token, patch_tokens, attributes, lesion

        
class ChaosToken(nn.Module):

    def __init__(self, dim=768):
        super().__init__()
        self.token = nn.Parameter(torch.randn(dim))

    def forward(self, cls_tokens):
        token = F.normalize(self.token, dim=0)
        cls = F.normalize(cls_tokens, dim=1)
        chaos = torch.matmul(cls, token)
        return (chaos + 1) / 2
