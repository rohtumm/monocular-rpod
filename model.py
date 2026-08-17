"""
model.py — HeatmapPoseNet
ResNet-34 encoder + lightweight bilinear-upsample decoder for spacecraft keypoint heatmap prediction.

Architecture summary:
  Encoder: torchvision ResNet-34 (ImageNet-pretrained), features extracted before global avg pool.
  Decoder: 4× progressive upsampling (16×16 → 64×64) via bilinear upsample + conv blocks.
  Output:  (B, 11, 64, 64) float32 heatmap predictions (raw logits, no sigmoid — use MSE loss).

Feature map sizes (for 512×512 input with standard ResNet-34 strides):
  After layer1: 128×128  (64-d)
  After layer2:  64×64  (128-d)
  After layer3:  32×32  (256-d)
  After layer4:  16×16  (512-d)   ← decoder starts here
  Decoder out:   64×64  (11-d)    ← 4× upsampling
"""

import torch
import torch.nn as nn
import torchvision.models as models


# ── Decoder block ─────────────────────────────────────────────────────────────

class UpsampleBlock(nn.Module):
    """
    2× upsample (bilinear) → Conv 3×3 → BN → ReLU → Conv 3×3 → BN → ReLU
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ── Full model ────────────────────────────────────────────────────────────────

class HeatmapPoseNet(nn.Module):
    """
    ResNet-34 encoder + 4-stage bilinear-upsample decoder → 11-channel heatmap.

    Args:
        num_keypoints: number of output heatmap channels (default 11)
        pretrained:    if True, load ImageNet weights for the encoder (default True)
    """

    def __init__(self, num_keypoints: int = 11, pretrained: bool = True):
        super().__init__()
        self.num_keypoints = num_keypoints

        # ── Encoder: ResNet-34 ────────────────────────────────────────────────
        weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet34(weights=weights)

        # Extract layers; drop avgpool and fc
        self.enc_stem   = nn.Sequential(backbone.conv1, backbone.bn1,
                                        backbone.relu, backbone.maxpool)
        self.enc_layer1 = backbone.layer1   # → (B, 64, 128, 128)
        self.enc_layer2 = backbone.layer2   # → (B, 128, 64, 64)
        self.enc_layer3 = backbone.layer3   # → (B, 256, 32, 32)
        self.enc_layer4 = backbone.layer4   # → (B, 512, 16, 16)

        # ── Decoder: 4× upsampling (16→32→64) ────────────────────────────────
        # We upsample 2× twice to go from 16→64 (4× total)
        self.dec1 = UpsampleBlock(512, 256)   # 16→32
        self.dec2 = UpsampleBlock(256, 128)   # 32→64

        # Final 1×1 conv → num_keypoints channels
        self.head = nn.Conv2d(128, num_keypoints, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, 512, 512) normalised image tensor
        Returns:
            heatmaps: (B, 11, 64, 64) raw (pre-sigmoid) predictions
        """
        # Encoder
        x = self.enc_stem(x)     # (B, 64, 128, 128)
        x = self.enc_layer1(x)   # (B, 64, 128, 128)
        x = self.enc_layer2(x)   # (B, 128, 64, 64)
        x = self.enc_layer3(x)   # (B, 256, 32, 32)
        x = self.enc_layer4(x)   # (B, 512, 16, 16)

        # Decoder
        x = self.dec1(x)         # (B, 256, 32, 32)
        x = self.dec2(x)         # (B, 128, 64, 64)

        # Head
        x = self.head(x)         # (B, 11, 64, 64)
        return x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Loss function ─────────────────────────────────────────────────────────────

class MaskedMSELoss(nn.Module):
    """
    Per-pixel MSE loss, zeroing out channels where the keypoint is not visible.

    The visibility mask (B, 11) is broadcast over the spatial dimensions of
    the heatmap to zero out the entire channel's loss contribution when a
    keypoint is out-of-frame.
    """

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss(reduction="none")

    def forward(
        self,
        pred: torch.Tensor,    # (B, 11, H, W)
        target: torch.Tensor,  # (B, 11, H, W)
        vis: torch.Tensor,     # (B, 11) float32, 1=visible 0=masked
    ) -> torch.Tensor:
        """
        Returns a scalar mean loss, averaged only over visible channels.
        """
        loss = self.mse(pred, target)                        # (B, 11, H, W)
        mask = vis.unsqueeze(-1).unsqueeze(-1)               # (B, 11, 1, 1)
        loss = (loss * mask).sum() / (mask.sum() * loss.shape[-1] * loss.shape[-2] + 1e-8)
        return loss


# ── Test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = HeatmapPoseNet(num_keypoints=11, pretrained=False)
    print(f"Parameters: {model.count_parameters():,}")

    dummy_img  = torch.randn(2, 3, 512, 512)
    dummy_hm   = torch.rand(2, 11, 64, 64)
    dummy_vis  = torch.ones(2, 11)

    out = model(dummy_img)
    print(f"Output shape: {out.shape}")   # should be (2, 11, 64, 64)
    assert out.shape == (2, 11, 64, 64), f"Unexpected shape: {out.shape}"

    criterion = MaskedMSELoss()
    loss = criterion(out, dummy_hm, dummy_vis)
    print(f"Loss: {loss.item():.6f}")

    print("model.py smoke test passed ✓")
