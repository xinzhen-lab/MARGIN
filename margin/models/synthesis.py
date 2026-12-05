import functools
import random
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from margin.config import SynthesisConfig


def _weights_init(module: nn.Module) -> None:
    classname = module.__class__.__name__
    if "Conv" in classname and hasattr(module, "weight"):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if getattr(module, "bias", None) is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, mean=1.0, std=0.02)
        nn.init.zeros_(module.bias)


class ImagePool:
    def __init__(self, pool_size: int):
        self.pool_size = pool_size
        self.images = []

    def query(self, images: Tensor) -> Tensor:
        images = images.detach()
        if self.pool_size <= 0:
            return images

        selected = []
        for image in images:
            image = image.unsqueeze(0)
            if len(self.images) < self.pool_size:
                self.images.append(image)
                selected.append(image)
            elif random.random() > 0.5:
                index = random.randrange(self.pool_size)
                selected.append(self.images[index].clone())
                self.images[index] = image
            else:
                selected.append(image)
        return torch.cat(selected, dim=0)


class GANLoss(nn.Module):
    def __init__(
        self,
        use_lsgan: bool = True,
        target_real_label: float = 1.0,
        target_fake_label: float = 0.0,
    ):
        super().__init__()
        self.real_label = target_real_label
        self.fake_label = target_fake_label
        self.loss = nn.MSELoss() if use_lsgan else nn.BCELoss()

    def forward(self, prediction: Tensor, is_real: bool) -> Tensor:
        label = self.real_label if is_real else self.fake_label
        target_tensor = torch.full_like(prediction, label)
        return self.loss(prediction, target_tensor)


def get_norm_layer(norm_type: str = "instance"):
    if norm_type == "batch":
        return functools.partial(nn.BatchNorm2d, affine=True)
    if norm_type == "instance":
        return functools.partial(nn.InstanceNorm2d, affine=False)
    raise NotImplementedError(f"normalization layer [{norm_type}] is not found")


class ResnetBlock(nn.Module):
    def __init__(self, dim, padding_type, norm_layer, use_dropout, use_bias):
        super().__init__()
        conv_block = []
        p = 0
        if padding_type == "reflect":
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == "replicate":
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == "zero":
            p = 1
        else:
            raise NotImplementedError(f"padding [{padding_type}] is not implemented")

        conv_block += [
            nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias),
            norm_layer(dim),
            nn.ReLU(True),
        ]
        if use_dropout:
            conv_block += [nn.Dropout(0.5)]

        p = 0
        if padding_type == "reflect":
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == "replicate":
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == "zero":
            p = 1
        else:
            raise NotImplementedError(f"padding [{padding_type}] is not implemented")
        conv_block += [
            nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias),
            norm_layer(dim),
        ]
        self.conv_block = nn.Sequential(*conv_block)

    def forward(self, x):
        return x + self.conv_block(x)


class ResnetGenerator(nn.Module):
    def __init__(
        self,
        input_nc,
        output_nc,
        ngf=64,
        norm_layer=nn.BatchNorm2d,
        use_dropout=False,
        n_blocks=6,
        padding_type="reflect",
    ):
        if n_blocks < 0:
            raise ValueError("n_blocks must be non-negative.")
        super().__init__()
        if isinstance(norm_layer, functools.partial):
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0, bias=use_bias),
            norm_layer(ngf),
            nn.ReLU(True),
        ]

        n_downsampling = 2
        for i in range(n_downsampling):
            mult = 2**i
            model += [
                nn.Conv2d(
                    ngf * mult,
                    ngf * mult * 2,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    bias=use_bias,
                ),
                norm_layer(ngf * mult * 2),
                nn.ReLU(True),
            ]

        mult = 2**n_downsampling
        for _ in range(n_blocks):
            model += [
                ResnetBlock(
                    ngf * mult,
                    padding_type=padding_type,
                    norm_layer=norm_layer,
                    use_dropout=use_dropout,
                    use_bias=use_bias,
                )
            ]

        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            model += [
                nn.ConvTranspose2d(
                    ngf * mult,
                    int(ngf * mult / 2),
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1,
                    bias=use_bias,
                ),
                norm_layer(int(ngf * mult / 2)),
                nn.ReLU(True),
            ]
        model += [nn.ReflectionPad2d(3)]
        model += [nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0), nn.Tanh()]
        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)


class NLayerDiscriminator(nn.Module):
    def __init__(
        self,
        input_nc,
        ndf=64,
        n_layers=3,
        norm_layer=nn.BatchNorm2d,
        use_sigmoid=False,
    ):
        super().__init__()
        if isinstance(norm_layer, functools.partial):
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        kw = 4
        padw = int(np.ceil((kw - 1) / 2))
        sequence = [
            nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw),
            nn.LeakyReLU(0.2, True),
        ]

        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            sequence += [
                nn.Conv2d(
                    ndf * nf_mult_prev,
                    ndf * nf_mult,
                    kernel_size=kw,
                    stride=2,
                    padding=padw,
                    bias=use_bias,
                ),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, True),
            ]

        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        sequence += [
            nn.Conv2d(
                ndf * nf_mult_prev,
                ndf * nf_mult,
                kernel_size=kw,
                stride=1,
                padding=padw,
                bias=use_bias,
            ),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True),
        ]
        sequence += [
            nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)
        ]
        if use_sigmoid:
            sequence += [nn.Sigmoid()]
        self.model = nn.Sequential(*sequence)

    def forward(self, x):
        return self.model(x)


class CycleSynthesisModel(nn.Module):
    def __init__(self, config: SynthesisConfig):
        super().__init__()
        self.config = config
        if config.which_model_netG not in {"resnet_6blocks", "resnet_9blocks"}:
            raise ValueError(f"Unsupported generator model: {config.which_model_netG}")
        if config.which_model_netD not in {"basic", "n_layers"}:
            raise ValueError(
                f"Unsupported discriminator model: {config.which_model_netD}"
            )
        if config.pool_size < 0:
            raise ValueError("pool_size must be non-negative.")
        if config.lambda_identity > 0 and config.in_channels != config.out_channels:
            raise ValueError(
                "Identity loss requires matching synthesis input/output channels."
            )
        norm_layer = get_norm_layer(config.norm)
        n_blocks = 9 if config.which_model_netG == "resnet_9blocks" else 6
        n_layers_d = 3 if config.which_model_netD == "basic" else config.n_layers_D

        self.netG_A = ResnetGenerator(
            config.in_channels,
            config.out_channels,
            config.ngf,
            norm_layer=norm_layer,
            use_dropout=not config.no_dropout,
            n_blocks=n_blocks,
        )
        self.netG_B = ResnetGenerator(
            config.out_channels,
            config.in_channels,
            config.ngf,
            norm_layer=norm_layer,
            use_dropout=not config.no_dropout,
            n_blocks=n_blocks,
        )
        self.netD_A = NLayerDiscriminator(
            config.out_channels,
            config.ndf,
            n_layers=n_layers_d,
            norm_layer=norm_layer,
            use_sigmoid=config.no_lsgan,
        )
        self.netD_B = NLayerDiscriminator(
            config.in_channels,
            config.ndf,
            n_layers=n_layers_d,
            norm_layer=norm_layer,
            use_sigmoid=config.no_lsgan,
        )
        self.criterionGAN = GANLoss(use_lsgan=not config.no_lsgan)
        self.criterionCycle = nn.L1Loss()
        self.criterionIdt = nn.L1Loss()
        self.fake_pet_pool = ImagePool(config.pool_size)
        self.fake_ct_pool = ImagePool(config.pool_size)
        self.netG_A.apply(_weights_init)
        self.netG_B.apply(_weights_init)
        self.netD_A.apply(_weights_init)
        self.netD_B.apply(_weights_init)

    def translate_ct_to_pet(self, ct: Tensor) -> Tensor:
        return self.netG_A(ct)

    def generator_losses(self, ct: Tensor, pet: Tensor) -> Dict[str, Tensor]:
        fake_pet = self.netG_A(ct)
        fake_ct = self.netG_B(pet)
        rec_ct = self.netG_B(fake_pet)
        rec_pet = self.netG_A(fake_ct)

        loss_g_a = self.criterionGAN(self.netD_A(fake_pet), True)
        loss_g_b = self.criterionGAN(self.netD_B(fake_ct), True)
        loss_cycle_ct = self.criterionCycle(rec_ct, ct) * self.config.lambda_cycle
        loss_cycle_pet = self.criterionCycle(rec_pet, pet) * self.config.lambda_cycle
        if self.config.lambda_identity > 0:
            idt_pet = self.netG_A(pet)
            idt_ct = self.netG_B(ct)
            loss_id = (
                (self.criterionIdt(idt_pet, pet) + self.criterionIdt(idt_ct, ct))
                * self.config.lambda_cycle
                * self.config.lambda_identity
            )
        else:
            loss_id = fake_pet.new_zeros(())
        loss_g = loss_g_a + loss_g_b + loss_cycle_ct + loss_cycle_pet + loss_id

        return {
            "pseudo_pet": fake_pet,
            "pseudo_ct": fake_ct,
            "loss_g": loss_g,
            "loss_adv_ct2pet": loss_g_a,
            "loss_adv_pet2ct": loss_g_b,
            "loss_cycle_ct": loss_cycle_ct,
            "loss_cycle_pet": loss_cycle_pet,
            "loss_identity": loss_id,
        }

    def discriminator_loss(
        self,
        ct: Tensor,
        pet: Tensor,
        pseudo_pet: Tensor,
        pseudo_ct: Tensor,
        use_pool: bool = True,
    ) -> Tensor:
        fake_pet = pseudo_pet.detach()
        fake_ct = pseudo_ct.detach()
        if use_pool:
            fake_pet = self.fake_pet_pool.query(fake_pet)
            fake_ct = self.fake_ct_pool.query(fake_ct)

        loss_d_a = 0.5 * (
            self.criterionGAN(self.netD_A(pet), True)
            + self.criterionGAN(self.netD_A(fake_pet), False)
        )
        loss_d_b = 0.5 * (
            self.criterionGAN(self.netD_B(ct), True)
            + self.criterionGAN(self.netD_B(fake_ct), False)
        )
        return loss_d_a + loss_d_b
