"""PyTorch model architectures for C-NMC 2019 leukemia classification.

Implements three unified architectures sharing a common interface:
- ``rgb_only``: ImageNet-pretrained EfficientNet-B0 backbone with LayerNorm projection.
- ``wavelet_only``: Orthonormal 2D Haar DWT high-frequency detail branch (LH/HL/HH subbands)
  with GroupNorm and squeeze-excitation blocks.
- ``fusion``: Residual gated fusion combining RGB and high-frequency Haar representations
  via ``z = z_rgb + sigmoid(gate([z_rgb, z_wav])) * z_wav``.

Also provides ``compute_gradcam`` targeting EfficientNet-B0's final convolutional block.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import EfficientNet_B0_Weights


class HaarDWT2D(nn.Module):
    """Fixed orthonormal 2D Haar wavelet decomposition (groups=in_ch, output=4*in_ch)."""

    def __init__(self, in_channels: int = 3):
        super().__init__()
        ll = np.array([[1, 1], [1, 1]], dtype=np.float32) * 0.5
        lh = np.array([[1, -1], [1, -1]], dtype=np.float32) * 0.5
        hl = np.array([[1, 1], [-1, -1]], dtype=np.float32) * 0.5
        hh = np.array([[1, -1], [-1, 1]], dtype=np.float32) * 0.5
        base = np.stack([ll, lh, hl, hh], axis=0)  # (4, 2, 2)
        weight = np.tile(base, (in_channels, 1, 1))[:, None, :, :]  # (4*C, 1, 2, 2)
        self.register_buffer("weight", torch.from_numpy(weight))
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight, stride=2, padding=0, groups=self.in_channels)


class SEBlock(nn.Module):
    def __init__(self, ch: int, ratio: int = 8):
        super().__init__()
        mid = max(ch // ratio, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class WaveletBranch(nn.Module):
    """High-frequency Haar wavelet branch (drops raw LL channels to prevent cell-size shortcut).

    Uses ONLY the 9 detail subbands (LH, HL, HH x 3 RGB channels) focusing on chromatin texture,
    nuclear irregularity, and fine edge morphology rather than global brightness/area.
    """

    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.dwt = HaarDWT2D(3)
        # Keep indices [1,2,3, 5,6,7, 9,10,11] (drop LL indices 0, 4, 8)
        self.register_buffer("hf_idx", torch.tensor([1, 2, 3, 5, 6, 7, 9, 10, 11], dtype=torch.long))
        self.net = nn.Sequential(
            nn.GroupNorm(3, 9),
            nn.Conv2d(9, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            SEBlock(32, 8),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            SEBlock(64, 8),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 128),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, x_01: torch.Tensor) -> torch.Tensor:
        w = self.dwt(x_01)
        w_hf = w.index_select(dim=1, index=self.hf_idx)
        return self.net(w_hf)


class CNMCNet(nn.Module):
    """Unified model supporting 'rgb_only', 'wavelet_only', and residual-gated 'fusion'."""

    def __init__(self, mode: str = "fusion", dropout: float = 0.30, pretrained: bool = True):
        super().__init__()
        assert mode in ("rgb_only", "wavelet_only", "fusion"), f"Invalid mode: {mode}"
        self.mode = mode
        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        if mode in ("rgb_only", "fusion"):
            w = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            bb = torchvision.models.efficientnet_b0(weights=w)
            self.backbone_features = bb.features
            self.backbone_pool = bb.avgpool
            self.rgb_proj = nn.Sequential(
                nn.LayerNorm(1280),
                nn.Dropout(dropout),
                nn.Linear(1280, 256),
                nn.SiLU(inplace=True),
            )
        else:
            self.backbone_features = None

        if mode in ("wavelet_only", "fusion"):
            self.wavelet = WaveletBranch(out_dim=128)
            if mode == "fusion":
                self.wav_proj = nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(128, 256),
                    nn.SiLU(inplace=True),
                )
                self.gate = nn.Sequential(
                    nn.Linear(512, 128),
                    nn.SiLU(inplace=True),
                    nn.Linear(128, 256),
                    nn.Sigmoid(),
                )
                # Initialize gate bias slightly negative so fusion starts near strong pretrained RGB
                nn.init.constant_(self.gate[2].bias, -1.5)
        else:
            self.wavelet = None

        head_in = 128 if mode == "wavelet_only" else 256
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, 1),
        )

    def freeze_backbone_all(self) -> None:
        if self.backbone_features is not None:
            for p in self.backbone_features.parameters():
                p.requires_grad = False

    def unfreeze_backbone_top(self, n_blocks: int = 2, freeze_bn: bool = True) -> None:
        if self.backbone_features is None:
            return
        self.freeze_backbone_all()
        for blk in list(self.backbone_features.children())[-n_blocks:]:
            for m in blk.modules():
                if freeze_bn and isinstance(m, nn.BatchNorm2d):
                    for p in m.parameters():
                        p.requires_grad = False
                else:
                    for p in m.parameters(recurse=False):
                        p.requires_grad = True

    def set_backbone_bn_eval(self) -> None:
        """Keep frozen BatchNorm running stats intact during fine-tuning."""
        if self.backbone_features is not None:
            for m in self.backbone_features.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()

    def forward(self, x_01: torch.Tensor) -> torch.Tensor:
        # Input x_01: float32 RGB in [0, 1]
        if self.mode == "wavelet_only":
            z = self.wavelet(x_01)
            return self.classifier(z).squeeze(-1)

        x_norm = (x_01 - self.im_mean) / self.im_std
        fmap = self.backbone_features(x_norm)
        rgb = self.backbone_pool(fmap).flatten(1)
        z_rgb = self.rgb_proj(rgb)

        if self.mode == "rgb_only":
            return self.classifier(z_rgb).squeeze(-1)

        z_wav = self.wav_proj(self.wavelet(x_01))
        g = self.gate(torch.cat([z_rgb, z_wav], dim=1))
        z = z_rgb + g * z_wav
        return self.classifier(z).squeeze(-1)


def compute_gradcam(model: CNMCNet, img_01_chw: torch.Tensor) -> np.ndarray:
    """Compute verified Grad-CAM heatmap in [0, 1] for the ALL logit wrt backbone_features[-1]."""
    assert model.backbone_features is not None, "Grad-CAM requires an RGB backbone."
    model.eval()
    target_layer = model.backbone_features[-1]
    activations = []
    gradients = []

    def fwd_hook(_m, _inp, out):
        activations.append(out)

    def bwd_hook(_m, _gin, gout):
        gradients.append(gout[0])

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        x = img_01_chw.unsqueeze(0).clone().detach().requires_grad_(True)
        model.zero_grad()
        logit = model(x)
        logit.sum().backward()
        act = activations[0][0]   # (C, H, W)
        grad = gradients[0][0]    # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * act).sum(dim=0))
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam
    finally:
        h1.remove()
        h2.remove()
