"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 64          # 16 left the T4 idle: CPU launch cost per step dominated
INFER_BATCH = 256
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)


class ParcelImages(torch.utils.data.Dataset):
    """Returns raw uint8 32x32x3 images. Resize + normalise happen on the GPU (gpu_preprocess),
    so the CPU only indexes memory and the PCIe copy is 4x32x32 smaller than float 64x64."""

    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(d[f"x_{split}"])                  # N,32,32,3 uint8
        self.y = torch.from_numpy(d[f"y_{split}"].astype(np.int64))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


_NORM = {}


def gpu_preprocess(x):
    """uint8 NHWC on device -> normalised float NCHW at IMAGE_SIZE, matching the PIL path:
    bilinear upsample (half-pixel centres, like PIL), round to uint8 levels, /255, normalise."""
    key = (x.device, IMAGE_SIZE)
    if key not in _NORM:
        mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
        _NORM[key] = (mean, std)
    mean, std = _NORM[key]
    x = x.permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    x = x.round_().clamp_(0, 255).div_(255)
    return (x - mean) / std


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE,
                                       shuffle=True, num_workers=NUM_WORKERS)


def infer_loader():
    return torch.utils.data.DataLoader(ParcelImages("test"), batch_size=INFER_BATCH,
                                       shuffle=False, num_workers=NUM_WORKERS)


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    losses = []
    # fp16 autocast uses the T4 tensor cores; GradScaler keeps small fp16 gradients from
    # underflowing. Weights stay fp32, so the saved checkpoint is unchanged in format.
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = F.cross_entropy(model(gpu_preprocess(x)), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        # keep the loss on the GPU: .item() every step forces the CPU to wait for the GPU,
        # so it can never queue the next step's kernels ahead of time
        losses.append(loss.detach())
        if step % 100 == 0:     # one sync per 100 steps for the progress line
            print(f"  step {step:4d}  loss {torch.stack(losses[-100:]).mean().item():.3f}")
    return torch.stack(losses).float().cpu().tolist()


def prepare_for_inference(model, device):
    return model.to(device).eval()


@torch.no_grad()
def infer_step(model, x):
    with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
        return model(gpu_preprocess(x))
