from typing import Dict

import torch
from torch import Tensor

from margin.config import MAGRINConfig
from margin.models.margin import MAGRINModel


def _set_requires_grad(modules, requires_grad: bool) -> None:
    for module in modules:
        module.requires_grad_(requires_grad)


def _backward_and_step(
    loss: Tensor,
    optimizer: torch.optim.Optimizer,
    max_grad_norm: float | None = None,
) -> None:
    if not torch.isfinite(loss).all():
        raise FloatingPointError("Non-finite loss encountered before backward().")
    loss.backward()
    parameters = [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
        if parameter.grad is not None
    ]
    if max_grad_norm is not None:
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
        if not torch.isfinite(grad_norm):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("Non-finite gradient norm encountered.")
    elif any(not torch.isfinite(parameter.grad).all() for parameter in parameters):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("Non-finite gradient encountered.")
    optimizer.step()


def build_optimizers(
    model: MAGRINModel, config: MAGRINConfig, stage: str
) -> Dict[str, torch.optim.Optimizer]:
    if stage == "synthesis":
        optim_kwargs = {
            "lr": config.optim.synthesis_lr,
            "betas": config.optim.synthesis_betas,
            "weight_decay": config.optim.synthesis_weight_decay,
        }
        return {
            "generator": torch.optim.AdamW(
                list(model.synthesis.netG_A.parameters())
                + list(model.synthesis.netG_B.parameters()),
                **optim_kwargs,
            ),
            "discriminator": torch.optim.AdamW(
                list(model.synthesis.netD_A.parameters())
                + list(model.synthesis.netD_B.parameters()),
                **optim_kwargs,
            ),
        }
    if stage in {"causal", "hvae"}:
        optim_kwargs = {
            "lr": config.optim.hvae_lr,
            "betas": config.optim.hvae_betas,
            "weight_decay": config.optim.hvae_weight_decay,
        }
        return {
            "generator": torch.optim.AdamW(model.causal.parameters(), **optim_kwargs)
        }
    if stage == "full":
        optim_kwargs = {
            "lr": config.optim.full_lr,
            "betas": config.optim.full_betas,
            "weight_decay": config.optim.full_weight_decay,
        }
        excluded = set(id(p) for p in model.synthesis.netD_A.parameters())
        excluded.update(id(p) for p in model.synthesis.netD_B.parameters())
        excluded.update(id(p) for p in model.disentangler.critic.parameters())
        gen_params = [p for p in model.parameters() if id(p) not in excluded]
        return {
            "generator": torch.optim.AdamW(gen_params, **optim_kwargs),
            "discriminator": torch.optim.AdamW(
                list(model.synthesis.netD_A.parameters())
                + list(model.synthesis.netD_B.parameters()),
                **optim_kwargs,
            ),
            "critic": torch.optim.AdamW(
                model.disentangler.critic.parameters(), **optim_kwargs
            ),
        }
    raise ValueError(f"Unsupported stage: {stage}")


def _to_device(batch: Dict[str, Tensor], device: torch.device) -> Dict[str, Tensor]:
    moved: Dict[str, Tensor] = {}
    for key, value in batch.items():
        if hasattr(value, "to"):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def run_train_step(
    model: MAGRINModel,
    batch: Dict[str, Tensor],
    optimizers: Dict[str, torch.optim.Optimizer],
    stage: str,
    device: torch.device,
) -> Dict[str, float]:
    batch = _to_device(batch, device)
    metrics: Dict[str, float] = {}

    if stage == "synthesis":
        discriminators = [model.synthesis.netD_A, model.synthesis.netD_B]
        _set_requires_grad(discriminators, False)
        optimizers["generator"].zero_grad()
        generator_out = model.synthesis.generator_losses(batch["ct"], batch["pet"])
        _backward_and_step(generator_out["loss_g"], optimizers["generator"])

        _set_requires_grad(discriminators, True)
        optimizers["discriminator"].zero_grad()
        with torch.no_grad():
            fake_pet = model.synthesis.netG_A(batch["ct"])
            fake_ct = model.synthesis.netG_B(batch["pet"])
        loss_d = model.synthesis.discriminator_loss(
            batch["ct"], batch["pet"], fake_pet, fake_ct, use_pool=True
        )
        _backward_and_step(loss_d, optimizers["discriminator"])

        for name in ["loss_g", "loss_cycle_ct", "loss_cycle_pet"]:
            metrics[name] = float(generator_out[name].detach().item())
        metrics["loss_d"] = float(loss_d.detach().item())
        return metrics

    if stage in {"causal", "hvae"}:
        out = model.causal_losses(batch["ct"], batch["pet"], batch["clinical"])
        optimizers["generator"].zero_grad()
        _backward_and_step(
            out["loss_total"],
            optimizers["generator"],
            max_grad_norm=model.config.optim.hvae_grad_clip,
        )
        for name in ["loss_total", "loss_recon", "loss_kl"]:
            metrics[name] = float(out[name].detach().item())
        return metrics

    if stage == "full":
        discriminators = [model.synthesis.netD_A, model.synthesis.netD_B]
        _set_requires_grad(discriminators, True)
        optimizers["discriminator"].zero_grad()
        with torch.no_grad():
            fake_pet = model.synthesis.netG_A(batch["ct"])
            fake_ct = model.synthesis.netG_B(batch["pet"])
        loss_d = model.synthesis.discriminator_loss(
            batch["ct"], batch["pet"], fake_pet, fake_ct, use_pool=True
        )
        _backward_and_step(loss_d, optimizers["discriminator"])

        model.disentangler.critic.requires_grad_(True)
        optimizers["critic"].zero_grad()
        with torch.no_grad():
            pseudo_pet = model.synthesis.translate_ct_to_pet(batch["ct"])
            refined_pet = model.causal.refine(pseudo_pet, batch["clinical"])
        critic_out = model.disentangler.critic_losses(refined_pet, batch["abm_mask"])
        _backward_and_step(critic_out["critic_loss"], optimizers["critic"])

        _set_requires_grad(discriminators, False)
        model.disentangler.critic.requires_grad_(False)
        optimizers["generator"].zero_grad()
        generator_out = model.full_losses(
            batch["ct"],
            batch["pet"],
            batch["clinical"],
            batch["abm_mask"],
        )
        _backward_and_step(
            generator_out["loss_generator_total"],
            optimizers["generator"],
            max_grad_norm=model.config.optim.full_grad_clip,
        )
        _set_requires_grad(discriminators, True)
        model.disentangler.critic.requires_grad_(True)

        for name in [
            "loss_generator_total",
            "loss_recon",
            "loss_kl",
            "loss_seg",
            "loss_abm_aux",
            "loss_ibm_reconstruction",
            "loss_contrast",
        ]:
            metrics[name] = float(generator_out[name].detach().item())
        metrics["loss_d"] = float(loss_d.detach().item())
        metrics["critic_loss"] = float(critic_out["critic_loss"].detach().item())
        return metrics

    raise ValueError(f"Unsupported stage: {stage}")
