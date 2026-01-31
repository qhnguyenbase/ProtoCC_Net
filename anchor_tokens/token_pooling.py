import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import torch.nn.functional as F

# ============================================================
# CONFIG
# ============================================================

INPUT_TOKENS = "annotated_attribute_tokens.pt"
OUTPUT_DIR = "prototype_pool"
PLOT_DIR = os.path.join(OUTPUT_DIR, "sanity_plots")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

# thresholds
THRESH_3 = 20
THRESH_2 = 10
THRESH_MEAN = 4


# ============================================================
# HELPERS
# ============================================================

def normalize(x):
    return F.normalize(x, dim=-1)


def build_prototypes(tokens, attr_name):
    """
    Adaptive prototype strategy
    """
    n = tokens.shape[0]

    if n >= THRESH_3:
        k = 3
        method = "kmeans-3"
    elif n >= THRESH_2:
        k = 2
        method = "kmeans-2"
    elif n >= THRESH_MEAN:
        k = 1
        method = "mean"
    else:
        k = n
        method = "exemplar"

    prototypes = []

    if method.startswith("kmeans"):
        km = KMeans(n_clusters=k, random_state=0)
        km.fit(tokens.numpy())
        centers = torch.tensor(km.cluster_centers_, dtype=torch.float32)
        prototypes = normalize(centers)

    elif method == "mean":
        prototypes = normalize(tokens.mean(dim=0, keepdim=True))

    else:
        prototypes = normalize(tokens)

    return prototypes, method


def visualize_attribute(tokens, prototypes, attr_name):
    """
    PCA visualization sanity check
    """

    X = torch.cat([tokens, prototypes], dim=0).numpy()
    labels = (
        ["sample"] * tokens.shape[0]
        + ["prototype"] * prototypes.shape[0]
    )

    pca = PCA(n_components=2)
    X2 = pca.fit_transform(X)

    plt.figure(figsize=(6, 5))

    for i, lab in enumerate(labels):
        if lab == "sample":
            plt.scatter(X2[i, 0], X2[i, 1], c="blue", alpha=0.5)
        else:
            plt.scatter(
                X2[i, 0],
                X2[i, 1],
                c="red",
                s=150,
                marker="X"
            )

    plt.title(attr_name)
    plt.axis("off")
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, f"{attr_name.replace(' ', '_')}_pca.png")
    plt.savefig(path)
    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nLoading annotated attribute tokens...")
    attr_tokens = torch.load(INPUT_TOKENS)

    all_prototypes = []
    meta = {}

    proto_index = 0

    print("\nBuilding prototype pool...\n")

    for attr, tokens in attr_tokens.items():

        tokens = normalize(tokens)

        prototypes, method = build_prototypes(tokens, attr)

        visualize_attribute(tokens, prototypes, attr)

        n_proto = prototypes.shape[0]

        all_prototypes.append(prototypes)

        meta[attr] = {
            "num_samples": tokens.shape[0],
            "num_prototypes": n_proto,
            "method": method,
            "prototype_indices": list(
                range(proto_index, proto_index + n_proto)
            )
        }

        proto_index += n_proto

        print(
            f"{attr:35s} | "
            f"samples={tokens.shape[0]:3d} | "
            f"prototypes={n_proto} | "
            f"{method}"
        )

    all_prototypes = torch.cat(all_prototypes, dim=0)
    torch.save(all_prototypes, os.path.join(OUTPUT_DIR, "prototypes.pt"))

    with open(os.path.join(OUTPUT_DIR, "prototype_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n✅ Prototype pool created")
    print("Total prototypes:", all_prototypes.shape[0])
    print("Saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
