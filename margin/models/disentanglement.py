from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from margin.config import DisentanglementConfig
from margin.models.blocks import ConvBlock, MLP
from margin.models.losses import dice_bce_loss


def _group_count(channels: int, max_groups: int = 8) -> int:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class EncoderUnit(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(
                num_groups=_group_count(out_channels),
                num_channels=out_channels,
            ),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class FeatureBranch(nn.Module):
    def __init__(
        self, in_channels: int, branch_channels: Tuple[int, int, int], feature_dim: int
    ):
        super().__init__()
        c1, c2, c3 = branch_channels
        self.blocks = nn.Sequential(
            EncoderUnit(in_channels, c1),
            EncoderUnit(c1, c2),
            EncoderUnit(c2, c3),
        )
        self.head = nn.Conv2d(c3, feature_dim, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.blocks(x))


class SiameseMarrowEncoder(nn.Module):
    def __init__(self, in_channels: int, base_channels: int, feature_dim: int):
        super().__init__()
        self.stem = EncoderUnit(in_channels, base_channels)
        branch_channels = (base_channels * 2, base_channels * 4, base_channels * 8)
        self.abm_branch = FeatureBranch(base_channels, branch_channels, feature_dim)
        self.ibm_branch = FeatureBranch(base_channels, branch_channels, feature_dim)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        shared = self.stem(x)
        return self.abm_branch(shared), self.ibm_branch(shared)

    def encode_abm(self, x: Tensor) -> Tensor:
        return self.abm_branch(self.stem(x))

    def encode_ibm(self, x: Tensor) -> Tensor:
        return self.ibm_branch(self.stem(x))


class CTFeatureEncoder(nn.Module):
    def __init__(self, in_channels: int, base_channels: int):
        super().__init__()
        self.encoder = nn.Sequential(
            EncoderUnit(in_channels, base_channels),
            EncoderUnit(base_channels, base_channels * 2),
            EncoderUnit(base_channels * 2, base_channels * 4),
            EncoderUnit(base_channels * 4, base_channels * 8),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.encoder(x)


class WassersteinCritic(nn.Module):
    def __init__(self, feature_dim: int):
        super().__init__()
        self.net = MLP(feature_dim, feature_dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class MaskDecoder(nn.Module):
    def __init__(self, in_channels: int, base_channels: int):
        super().__init__()
        self.decode = nn.Sequential(
            ConvBlock(in_channels, base_channels * 4),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(base_channels * 4, base_channels * 2),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(base_channels * 2, base_channels),
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
            ConvBlock(base_channels, base_channels),
            nn.Conv2d(base_channels, 1, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(x)


def _global_pool(x: Tensor) -> Tensor:
    return F.adaptive_avg_pool2d(x, output_size=1).flatten(1)


def _spatial_vectors(x: Tensor) -> Tensor:
    return x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])


class ABMDisentangler(nn.Module):
    def __init__(self, config: DisentanglementConfig):
        super().__init__()
        self.config = config
        self.marrow_encoder = SiameseMarrowEncoder(
            config.in_channels, config.base_channels, config.feature_dim
        )
        self.ct_encoder = CTFeatureEncoder(config.ct_channels, config.base_channels)
        fused_channels = config.feature_dim + config.base_channels * 8
        self.decoder = MaskDecoder(fused_channels, config.base_channels)
        self.abm_aux_decoder = MaskDecoder(config.feature_dim, config.base_channels)
        self.ibm_reconstruction_decoder = MaskDecoder(
            config.feature_dim, config.base_channels
        )
        self.critic = WassersteinCritic(config.feature_dim)

    @staticmethod
    def _resize_output(output: Tensor, target: Tensor) -> Tensor:
        if output.shape[-2:] == target.shape[-2:]:
            return output
        return F.interpolate(
            output,
            size=target.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    def localize(self, refined_pet: Tensor, ct: Tensor) -> Tensor:
        abm_feat = self.marrow_encoder.encode_abm(refined_pet)
        ct_feat = self.ct_encoder(ct)
        fused = torch.cat([ct_feat, abm_feat], dim=1)
        return self._resize_output(self.decoder(fused), refined_pet)

    def _gradient_penalty(self, real: Tensor, fake: Tensor) -> Tensor:
        alpha = torch.rand(real.shape[0], 1, device=real.device)
        interpolated = alpha * real + (1.0 - alpha) * fake
        interpolated.requires_grad_(True)
        critic_score = self.critic(interpolated)
        gradients = torch.autograd.grad(
            outputs=critic_score,
            inputs=interpolated,
            grad_outputs=torch.ones_like(critic_score),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        return ((gradients.norm(2, dim=1) - 1.0) ** 2).mean()

    @staticmethod
    def _negative_sample(refined_pet: Tensor, abm_mask: Tensor) -> Tensor:
        return refined_pet * (1.0 - abm_mask).clamp(min=0.0, max=1.0)

    def critic_losses(self, refined_pet: Tensor, abm_mask: Tensor) -> Dict[str, Tensor]:
        negative = self._negative_sample(refined_pet, abm_mask)
        with torch.no_grad():
            ibm_pos = self.marrow_encoder.encode_ibm(refined_pet)
            ibm_neg = self.marrow_encoder.encode_ibm(negative)
            critic_real_input = _spatial_vectors(ibm_neg)
            critic_fake_input = _spatial_vectors(ibm_pos)

        critic_real = self.critic(critic_real_input)
        critic_fake = self.critic(critic_fake_input)
        gradient_penalty = self._gradient_penalty(critic_real_input, critic_fake_input)
        critic_loss = (
            critic_fake.mean()
            - critic_real.mean()
            + self.config.gradient_penalty_weight * gradient_penalty
        )
        return {
            "critic_loss": self.config.critic_weight * critic_loss,
            "critic_real": critic_real.mean(),
            "critic_fake": critic_fake.mean(),
            "gradient_penalty": gradient_penalty,
        }

    def generator_losses(
        self, refined_pet: Tensor, ct: Tensor, abm_mask: Tensor
    ) -> Dict[str, Tensor]:
        positive = refined_pet
        negative = self._negative_sample(refined_pet, abm_mask)

        abm_pos, ibm_pos = self.marrow_encoder(positive)
        abm_neg, ibm_neg = self.marrow_encoder(negative)

        abm_pos_vec = F.normalize(_global_pool(abm_pos), p=2, dim=1)
        abm_neg_vec = F.normalize(_global_pool(abm_neg), p=2, dim=1)
        ibm_pos_vec = _spatial_vectors(ibm_pos)

        contrast_distance = torch.norm(abm_pos_vec - abm_neg_vec, dim=1)
        has_abm = abm_mask.flatten(1).sum(dim=1) > 0
        contrast_penalty = F.relu(self.config.contrast_margin - contrast_distance)
        if has_abm.any():
            loss_contrast = contrast_penalty[has_abm].mean()
        else:
            loss_contrast = contrast_penalty.sum() * 0.0

        pseudo_ibm_loss = -self.critic(ibm_pos_vec).mean()

        ct_feat = self.ct_encoder(ct)
        fused = torch.cat([ct_feat, abm_pos], dim=1)
        logits = self._resize_output(self.decoder(fused), abm_mask)
        seg_loss = dice_bce_loss(
            logits,
            abm_mask,
            dice_weight=self.config.dice_weight,
            bce_weight=self.config.ce_weight,
        )

        abm_aux_logits = self._resize_output(self.abm_aux_decoder(abm_pos), abm_mask)
        abm_aux_loss = dice_bce_loss(
            abm_aux_logits,
            abm_mask,
            dice_weight=self.config.dice_weight,
            bce_weight=self.config.ce_weight,
        )

        ibm_reconstruction = torch.tanh(
            self._resize_output(self.ibm_reconstruction_decoder(ibm_neg), negative)
        )
        ibm_reconstruction_loss = F.l1_loss(ibm_reconstruction, negative)

        total_loss = (
            self.config.seg_weight
            * (seg_loss + self.config.abm_aux_weight * abm_aux_loss)
            + self.config.ibm_reconstruction_weight * ibm_reconstruction_loss
            + self.config.contrast_weight * loss_contrast
            + self.config.pseudo_ibm_weight * pseudo_ibm_loss
        )
        return {
            "abm_logits": logits,
            "loss_total": total_loss,
            "loss_seg": seg_loss,
            "loss_abm_aux": abm_aux_loss,
            "loss_ibm_reconstruction": ibm_reconstruction_loss,
            "loss_contrast": loss_contrast,
            "loss_pseudo_ibm": pseudo_ibm_loss,
        }

    def losses(
        self, refined_pet: Tensor, ct: Tensor, abm_mask: Tensor
    ) -> Dict[str, Tensor]:
        return {
            **self.generator_losses(refined_pet, ct, abm_mask),
            **self.critic_losses(refined_pet.detach(), abm_mask),
        }
