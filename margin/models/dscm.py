from typing import Dict

import torch
from torch import Tensor

from margin.models.causal import ConditionalHVAERefiner


class MAGRINDSCM:
    def __init__(self, refiner: ConditionalHVAERefiner):
        self.refiner = refiner

    def _expand_parents(self, clinical: Tensor) -> Tensor:
        return self.refiner._expand_parents(clinical)

    @torch.no_grad()
    def factual_reconstruction(
        self, pseudo_pet: Tensor, clinical: Tensor, t_abduct: float = 1.0
    ) -> Dict[str, Tensor]:
        if t_abduct <= 0:
            raise ValueError("Abduction temperature must be greater than zero.")
        parents = self._expand_parents(clinical)
        latents = self.refiner.model.abduct(pseudo_pet, parents=parents, t=t_abduct)
        rec_loc, rec_scale = self.refiner.model.forward_latents(
            latents, parents=parents
        )
        return {
            "latents": latents,
            "reconstruction": rec_loc,
            "scale": rec_scale,
            "parents": parents,
        }

    @torch.no_grad()
    def counterfactual_decode(
        self,
        pseudo_pet: Tensor,
        clinical: Tensor,
        cf_clinical: Tensor,
        t_abduct: float = 1.0,
    ) -> Dict[str, Tensor]:
        factual = self.factual_reconstruction(pseudo_pet, clinical, t_abduct=t_abduct)
        cf_parents = self._expand_parents(cf_clinical)
        cf_loc, cf_scale = self.refiner.model.forward_latents(
            factual["latents"], parents=cf_parents
        )
        u = (pseudo_pet - factual["reconstruction"]) / factual["scale"].clamp(min=1e-12)
        raw_cf_pet = torch.clamp(cf_loc + cf_scale * u, min=-1.0, max=1.0)
        cf_pet = torch.clamp(
            factual["reconstruction"] + raw_cf_pet - pseudo_pet,
            min=-1.0,
            max=1.0,
        )
        null_intervention = (cf_clinical == clinical).all(dim=1)
        null_image_mask = null_intervention[:, None, None, None]
        cf_pet = torch.where(null_image_mask, factual["reconstruction"], cf_pet)
        return {
            "factual_pet": factual["reconstruction"],
            "counterfactual_pet": cf_pet,
            "raw_dscm_counterfactual_pet": raw_cf_pet,
            "factual_scale": factual["scale"],
            "counterfactual_scale": cf_scale,
            "counterfactual_parents": cf_clinical,
            "null_intervention": null_intervention,
        }
