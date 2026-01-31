import os
import random
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


class DermMelDataset(Dataset):
    """
    DermMel dataset loader supporting train/valid/test folders and flexible label detection.
    Directory structure:
      root/
        train/
          Melanoma/
          Benign/
        valid/ (or val/)
          Melanoma/
          Benign/
        test/
          Melanoma/
          Benign/
    """

    IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

    def __init__(self, root_dir, split="train"):
        self.samples = []
        split_dir = os.path.join(root_dir, split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Split directory not found: {split_dir}")
        for class_name in os.listdir(split_dir):
            class_dir = os.path.join(split_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            label = 1 if class_name.strip().lower() == "melanoma" else 0
            for fname in os.listdir(class_dir):
                if fname.lower().endswith(self.IMG_EXTENSIONS):
                    self.samples.append((os.path.join(class_dir, fname), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class PH2SortedDataset(Dataset):
    """PH2_sorted dataset loader.

    Expected structure:
      root/
        Melanoma/
        Typical/            (treated as benign)
        Atypical/           (treated as benign, if present)

    Labels:
      melanoma => 1
      anything else => 0
    """

    IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

    def __init__(self, root_dir: str, split: str = "train", val_ratio: float = 0.2, seed: int = 42):
        if split not in {"train", "val", "valid"}:
            raise ValueError("split must be 'train' or 'val'/'valid'")

        if not os.path.isdir(root_dir):
            raise FileNotFoundError(f"PH2 root not found: {root_dir}")

        # Collect samples from top-level class folders
        all_samples: list[tuple[str, int]] = []
        for class_name in os.listdir(root_dir):
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            label = 1 if class_name.strip().lower() == "melanoma" else 0
            for fname in os.listdir(class_dir):
                if fname.lower().endswith(self.IMG_EXTENSIONS):
                    all_samples.append((os.path.join(class_dir, fname), label))

        if not all_samples:
            raise FileNotFoundError(f"No images found under PH2 root: {root_dir}")

        # Deterministic stratified split by label (no sklearn dependency)
        rng = random.Random(int(seed))
        by_label: dict[int, list[tuple[str, int]]] = {0: [], 1: []}
        for p, y in all_samples:
            by_label[int(y)].append((p, int(y)))

        train_samples: list[tuple[str, int]] = []
        val_samples: list[tuple[str, int]] = []
        for y, items in by_label.items():
            rng.shuffle(items)
            n_val = int(round(len(items) * float(val_ratio)))
            val_samples.extend(items[:n_val])
            train_samples.extend(items[n_val:])

        self.samples = train_samples if split == "train" else val_samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def get_train_loader(root_dir, batch_size=32, num_workers=0, shuffle=True):
    class DermMelDatasetWithTransform(DermMelDataset):
        def __init__(self, root_dir, transform=None):
            super().__init__(root_dir)
            self.transform = transform or transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ])

        def __getitem__(self, idx):
            img_path, label = self.samples[idx]
            img = Image.open(img_path).convert("RGB")
            img = self.transform(img)
            return img, label

    dataset = DermMelDatasetWithTransform(root_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    return loader

