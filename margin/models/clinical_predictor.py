import torch
from torch import Tensor, nn
from torch.nn import functional as F

from margin.config import DataConfig


class ImageClinicalPredictor(nn.Module):
    def __init__(self, config: DataConfig):
        super().__init__()
        self.binary_indices = [
            index for index, name in enumerate(config.clinical_order)
            if name in config.binary_clinical
        ]
        self.continuous_indices = [
            index for index, name in enumerate(config.clinical_order)
            if name not in config.binary_clinical
        ]
        self.encoder = nn.Sequential(
            nn.Conv2d(2 * config.image_channels, 32, 5, stride=2, padding=2),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Linear(128, config.clinical_dim)

    def forward(self, ct: Tensor, pet: Tensor) -> Tensor:
        return self.head(self.encoder(torch.cat((ct, pet), dim=1)))

    def loss(self, output: Tensor, clinical: Tensor) -> Tensor:
        regression = F.smooth_l1_loss(
            output[:, self.continuous_indices], clinical[:, self.continuous_indices]
        )
        classification = F.binary_cross_entropy_with_logits(
            output[:, self.binary_indices], clinical[:, self.binary_indices]
        )
        return regression + classification

    @torch.no_grad()
    def estimate(self, ct: Tensor, pet: Tensor) -> Tensor:
        output = self(ct, pet)
        binary = output[:, self.binary_indices]
        output[:, self.binary_indices] = torch.where(
            binary.isfinite(), (binary >= 0).to(output.dtype), binary
        )
        return output
