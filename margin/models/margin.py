from typing import Dict

import torch
import torch.nn as nn
from torch import Tensor

from margin.config import MAGRINConfig
from margin.models.causal import ConditionalHVAERefiner
from margin.models.dscm import MAGRINDSCM
from margin.models.disentanglement import ABMDisentangler
from margin.models.synthesis import CycleSynthesisModel


class MAGRINModel(nn.Module):
    def __init__(self, config: MAGRINConfig):
        super().__init__()
        self.config = config
        expected_clinical = ("wbc", "hb", "plt", "age", "sex")
        if tuple(config.data.clinical_order) != expected_clinical:
            raise ValueError(
                f"clinical_order must be {expected_clinical}, got "
                f"{tuple(config.data.clinical_order)}."
            )
        if tuple(config.data.binary_clinical) != ("sex",):
            raise ValueError("binary_clinical must contain only 'sex'.")
        if config.causal.input_res != config.data.image_size:
            raise ValueError("HVAE input_res must match data image_size.")
        if config.causal.in_channels != config.data.image_channels:
            raise ValueError("HVAE channels must match data image_channels.")
        if (
            config.synthesis.in_channels != config.data.image_channels
            or config.synthesis.out_channels != config.data.image_channels
        ):
            raise ValueError("Synthesis channels must match data image_channels.")
        if (
            config.disentanglement.in_channels != config.data.image_channels
            or config.disentanglement.ct_channels != config.data.image_channels
        ):
            raise ValueError("Disentanglement channels must match data channels.")
        self.synthesis = CycleSynthesisModel(config.synthesis)
        self.causal = ConditionalHVAERefiner(config.causal, config.data)
        self.dscm = MAGRINDSCM(self.causal)
        self.disentangler = ABMDisentangler(config.disentanglement)

    def forward(self, ct: Tensor, clinical: Tensor) -> Dict[str, Tensor]:
        pseudo_pet = self.synthesis.translate_ct_to_pet(ct)
        refined_pet = self.causal.refine(pseudo_pet, clinical)
        abm_logits = self.disentangler.localize(refined_pet, ct)
        return {
            "pseudo_pet": pseudo_pet,
            "refined_pet": refined_pet,
            "abm_logits": abm_logits,
        }

    @torch.no_grad()
    def predict_abm(self, ct: Tensor, clinical: Tensor) -> Dict[str, Tensor]:
        pseudo_pet = self.synthesis.translate_ct_to_pet(ct)
        refined_pet = self.causal.refine(pseudo_pet, clinical)
        abm_logits = self.disentangler.localize(refined_pet, ct)
        return {
            "pseudo_pet": pseudo_pet,
            "refined_pet": refined_pet,
            "abm_logits": abm_logits,
        }

    @torch.no_grad()
    def predict_counterfactual_abm(
        self,
        ct: Tensor,
        clinical: Tensor,
        cf_clinical: Tensor,
    ) -> Dict[str, Tensor]:
        pseudo_pet = self.synthesis.translate_ct_to_pet(ct)
        causal_out = self.dscm.counterfactual_decode(
            pseudo_pet,
            clinical,
            cf_clinical,
            t_abduct=self.config.causal.counterfactual_temperature,
        )
        factual_logits = self.disentangler.localize(causal_out["factual_pet"], ct)
        cf_logits = self.disentangler.localize(causal_out["counterfactual_pet"], ct)
        null_mask = causal_out["null_intervention"][:, None, None, None]
        cf_logits = torch.where(null_mask, factual_logits, cf_logits)
        return {
            "pseudo_pet": pseudo_pet,
            "refined_pet": causal_out["factual_pet"],
            "counterfactual_pet": causal_out["counterfactual_pet"],
            "factual_abm_logits": factual_logits,
            "counterfactual_abm_logits": cf_logits,
        }

    def synthesis_losses(
        self, ct: Tensor, pet: Tensor, use_pool: bool = False
    ) -> Dict[str, Tensor]:
        losses = self.synthesis.generator_losses(ct, pet)
        losses["loss_d"] = self.synthesis.discriminator_loss(
            ct,
            pet,
            losses["pseudo_pet"],
            losses["pseudo_ct"],
            use_pool=use_pool,
        )
        return losses

    def causal_losses(
        self, ct: Tensor, pet: Tensor, clinical: Tensor
    ) -> Dict[str, Tensor]:
        pseudo_pet = self.synthesis.translate_ct_to_pet(ct).detach()
        losses = self.causal(pseudo_pet, clinical, pet)
        losses["pseudo_pet"] = pseudo_pet
        return losses

    def full_losses(
        self,
        ct: Tensor,
        pet: Tensor,
        clinical: Tensor,
        abm_mask: Tensor,
    ) -> Dict[str, Tensor]:
        synth = self.synthesis.generator_losses(ct, pet)
        causal = self.causal(synth["pseudo_pet"], clinical, pet)
        disent = self.disentangler.generator_losses(causal["refined_pet"], ct, abm_mask)
        total_generator = (
            self.config.objective.synthesis_weight * synth["loss_g"]
            + self.config.objective.hvae_weight * causal["loss_total"]
            + disent["loss_total"]
        )
        return {
            **synth,
            **causal,
            **disent,
            "loss_generator_total": total_generator,
        }
