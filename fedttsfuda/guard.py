"""
Label-free guard against harmful local adaptation.

After local TT-SFUDA, compare the received model with the adapted model on a fixed subset of the
client's own UNLABELED images using top2_ratio: the share of predicted foreground that lies in
the two largest connected components (two lungs -> close to 1; fragmented or hollow masks -> lower).
The adapted model is accepted only if the proxy did not drop by more than tau; otherwise the
client sends back the model it received.
"""

import os
import random

import numpy as np
import torch


def mask_top2_ratio(mask: np.ndarray) -> float:
    import cv2

    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    areas = sorted((int(a) for a in stats[1:, cv2.CC_STAT_AREA]), reverse=True)
    total = sum(areas)
    return sum(areas[:2]) / total if total else 0.0


def load_unlabeled_subset(images_dir: str, n: int, seed: int = 0, ext: str = ".png") -> torch.Tensor:
    """Fixed random subset of unlabeled images, preprocessed exactly like the vendor Dataset."""
    import albumentations as A
    from dataset import Dataset  # vendor/TT_SFUDA_2D

    ids = sorted(os.path.splitext(f)[0] for f in os.listdir(images_dir) if f.endswith(ext))
    if len(ids) > n:
        ids = sorted(random.Random(seed).sample(ids, n))
    ds = Dataset(ids, images_dir, images_dir, ext, ext, 1,
                 transform=A.Compose([A.Resize(512, 512), A.Normalize()]),
                 missing_mask_strategy="zeros")  # masks are never read as labels here
    return torch.stack([torch.from_numpy(ds[i][0]) for i in range(len(ds))])


def top2_ratio(model: torch.nn.Module, images: torch.Tensor, device: str, batch_size: int = 4) -> float:
    model.eval()
    values = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            masks = (torch.sigmoid(model(images[i:i + batch_size].to(device))) > 0.5).cpu().numpy()
            values.extend(mask_top2_ratio(m[0]) for m in masks)
    return float(np.mean(values))


def decide(incoming: torch.nn.Module, adapted: torch.nn.Module, images: torch.Tensor,
           device: str, tau: float = 0.0) -> dict:
    before = top2_ratio(incoming, images, device)
    after = top2_ratio(adapted.to(device), images, device)
    return {"proxy_before": before, "proxy_after": after, "accepted": bool(after >= before - tau)}
