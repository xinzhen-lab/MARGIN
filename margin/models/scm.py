from typing import Dict

import pyro
import pyro.distributions as dist
import pyro.distributions.transforms as T
import torch
import torch.nn as nn
from pyro.distributions.conditional import (
    ConditionalTransformModule,
    ConditionalTransformedDistribution,
)
from pyro.infer.reparam.transform import TransformReparam
from pyro.nn import DenseNN
from torch import Tensor

from margin.config import SCMConfig


class ConditionalAffineTransform(ConditionalTransformModule):
    def __init__(self, context_nn, event_dim=0, log_scale_clip=5.0, **kwargs):
        super().__init__(**kwargs)
        self.event_dim = event_dim
        self.context_nn = context_nn
        self.log_scale_clip = log_scale_clip

    def condition(self, context):
        loc, log_scale = self.context_nn(context)
        log_scale = log_scale.clamp(min=-self.log_scale_clip, max=self.log_scale_clip)
        return torch.distributions.transforms.AffineTransform(
            loc, log_scale.exp(), event_dim=self.event_dim
        )


class BasePGM(nn.Module):
    def __init__(self):
        super().__init__()

    def scm(self, *args, **kwargs):
        def config(msg):
            if isinstance(msg["fn"], dist.TransformedDistribution):
                return TransformReparam()
            return None

        return pyro.poutine.reparam(self.model, config=config)(*args, **kwargs)

    def sample_scm(self, n_samples: int = 1):
        with pyro.plate("obs", n_samples):
            return self.scm()

    def sample(self, n_samples: int = 1):
        with pyro.plate("obs", n_samples):
            return self.model()

    def affected_variables(self, intervention_names) -> set:
        if not intervention_names:
            return set()
        return set(self.variables)

    def infer_exogeneous(self, obs: Dict[str, Tensor]) -> Dict[str, Tensor]:
        batch_size = list(obs.values())[0].shape[0]
        cond_model = pyro.condition(self.sample, data=obs)
        cond_trace = pyro.poutine.trace(cond_model).get_trace(batch_size)
        output = {}
        for name, node in cond_trace.nodes.items():
            if "fn" not in node or "value" not in node:
                continue
            fn = node["fn"]
            if isinstance(fn, dist.Independent):
                fn = fn.base_dist
            if isinstance(fn, dist.TransformedDistribution):
                output[name + "_base"] = T.ComposeTransform(fn.transforms).inv(
                    node["value"]
                )
        return output

    def counterfactual(
        self,
        obs: Dict[str, Tensor],
        intervention: Dict[str, Tensor],
        num_particles: int = 1,
        detach: bool = True,
    ) -> Dict[str, Tensor]:
        if num_particles < 1:
            raise ValueError("num_particles must be at least 1.")
        dag_variables = self.variables.keys()
        if set(obs) != set(dag_variables):
            raise ValueError(
                f"SCM observations must contain {sorted(dag_variables)}, "
                f"got {sorted(obs)}."
            )
        unknown_interventions = set(intervention) - set(dag_variables)
        if unknown_interventions:
            raise ValueError(
                f"Unknown SCM intervention variables: {sorted(unknown_interventions)}"
            )
        reference_shape = next(iter(obs.values())).shape
        if (
            len(reference_shape) != 2
            or reference_shape[0] < 1
            or reference_shape[1] != 1
        ):
            raise ValueError("SCM values must have shape [batch, 1].")
        for name, value in obs.items():
            if value.shape != reference_shape:
                raise ValueError("All SCM observations must have the same shape.")
            if not torch.isfinite(value).all():
                raise ValueError(f"SCM observation {name!r} must be finite.")
        for name, value in intervention.items():
            if value.shape != obs[name].shape:
                raise ValueError(
                    f"SCM intervention {name!r} must match its observation shape."
                )
            if not torch.isfinite(value).all():
                raise ValueError(f"SCM intervention {name!r} must be finite.")
        avg_cfs = {k: torch.zeros_like(obs[k]) for k in obs.keys()}
        affected = self.affected_variables(set(intervention))
        batch_size = list(obs.values())[0].shape[0]
        for _ in range(num_particles):
            exo_noise = self.infer_exogeneous(obs)
            exo_noise = {k: v.detach() if detach else v for k, v in exo_noise.items()}
            for k in dag_variables:
                if k not in intervention and k not in [
                    i.split("_base")[0] for i in exo_noise
                ]:
                    exo_noise[k] = obs[k]
            abducted_scm = pyro.poutine.condition(self.sample_scm, data=exo_noise)
            counterfactual_scm = pyro.poutine.do(abducted_scm, data=intervention)
            counterfactuals = counterfactual_scm(batch_size)
            for name in set(dag_variables) - affected:
                counterfactuals[name] = obs[name]
            for k, v in counterfactuals.items():
                avg_cfs[k] += v / num_particles
        return avg_cfs


class ClinicalSCM(BasePGM):
    def __init__(self, config: SCMConfig):
        super().__init__()
        if tuple(config.continuous_order) != ("age", "hb", "wbc", "plt"):
            raise ValueError("Unexpected SCM continuous variable order.")
        if tuple(config.binary_order) != ("sex",):
            raise ValueError("Unexpected SCM binary variable order.")
        if config.flow_log_scale_clip <= 0:
            raise ValueError("flow_log_scale_clip must be positive.")
        if not config.flow_widths or any(width <= 0 for width in config.flow_widths):
            raise ValueError("SCM flow widths must be positive.")
        self.config = config
        self.variables = {
            "sex": "binary",
            "age": "continuous",
            "hb": "continuous",
            "wbc": "continuous",
            "plt": "continuous",
        }
        self.causal_children = {
            "sex": {"hb", "wbc", "plt"},
            "age": {"hb", "wbc", "plt"},
            "hb": {"wbc", "plt"},
            "wbc": {"plt"},
            "plt": set(),
        }
        self.sex_logit = nn.Parameter(torch.zeros(1))
        self.register_buffer("age_base_loc", torch.zeros(1))
        self.register_buffer("age_base_scale", torch.ones(1))
        self.register_buffer("hb_base_loc", torch.zeros(1))
        self.register_buffer("hb_base_scale", torch.ones(1))
        self.register_buffer("wbc_base_loc", torch.zeros(1))
        self.register_buffer("wbc_base_scale", torch.ones(1))
        self.register_buffer("plt_base_loc", torch.zeros(1))
        self.register_buffer("plt_base_scale", torch.ones(1))

        self.age_module = T.ComposeTransformModule(
            [T.Spline(1, count_bins=4, order="linear")]
        )
        self.age_flow = T.ComposeTransform([self.age_module])

        hb_net = DenseNN(
            2, list(config.flow_widths), [1, 1], nonlinearity=nn.LeakyReLU(0.1)
        )
        wbc_net = DenseNN(
            3, list(config.flow_widths), [1, 1], nonlinearity=nn.LeakyReLU(0.1)
        )
        plt_net = DenseNN(
            4, list(config.flow_widths), [1, 1], nonlinearity=nn.LeakyReLU(0.1)
        )
        flow_kwargs = {
            "event_dim": 0,
            "log_scale_clip": config.flow_log_scale_clip,
        }
        self.hb_flow = ConditionalAffineTransform(context_nn=hb_net, **flow_kwargs)
        self.wbc_flow = ConditionalAffineTransform(context_nn=wbc_net, **flow_kwargs)
        self.plt_flow = ConditionalAffineTransform(context_nn=plt_net, **flow_kwargs)

    def affected_variables(self, intervention_names) -> set:
        affected = set(intervention_names)
        frontier = list(intervention_names)
        while frontier:
            parent = frontier.pop()
            for child in self.causal_children[parent]:
                if child not in affected:
                    affected.add(child)
                    frontier.append(child)
        return affected

    def counterfactual(
        self,
        obs: Dict[str, Tensor],
        intervention: Dict[str, Tensor],
        num_particles: int = 1,
        detach: bool = True,
    ) -> Dict[str, Tensor]:
        if "sex" in intervention:
            sex = intervention["sex"]
            if torch.any((sex != 0) & (sex != 1)):
                raise ValueError("SCM sex intervention must be encoded as 0 or 1.")
        return super().counterfactual(
            obs,
            intervention,
            num_particles=num_particles,
            detach=detach,
        )

    def model(self) -> Dict[str, Tensor]:
        pyro.module("ClinicalSCM", self)
        sex = pyro.sample("sex", dist.Bernoulli(logits=self.sex_logit).to_event(1))

        age_base = dist.Normal(self.age_base_loc, self.age_base_scale).to_event(1)
        age = pyro.sample("age", dist.TransformedDistribution(age_base, self.age_flow))

        hb_base = dist.Normal(self.hb_base_loc, self.hb_base_scale).to_event(1)
        hb_dist = ConditionalTransformedDistribution(hb_base, [self.hb_flow]).condition(
            torch.cat([sex, age], dim=1)
        )
        hb = pyro.sample("hb", hb_dist)

        wbc_base = dist.Normal(self.wbc_base_loc, self.wbc_base_scale).to_event(1)
        wbc_dist = ConditionalTransformedDistribution(
            wbc_base, [self.wbc_flow]
        ).condition(torch.cat([sex, age, hb], dim=1))
        wbc = pyro.sample("wbc", wbc_dist)

        plt_base = dist.Normal(self.plt_base_loc, self.plt_base_scale).to_event(1)
        plt_dist = ConditionalTransformedDistribution(
            plt_base, [self.plt_flow]
        ).condition(torch.cat([sex, age, hb, wbc], dim=1))
        plt = pyro.sample("plt", plt_dist)

        return {"sex": sex, "age": age, "hb": hb, "wbc": wbc, "plt": plt}

    def svi_model(self, **obs) -> None:
        with pyro.plate("observations", obs["sex"].shape[0]):
            pyro.condition(self.model, data=obs)()

    def guide_pass(self, **obs) -> None:
        # Clinical variables are observed during fitting, so the guide is empty.
        pass

    @torch.no_grad()
    def sample_parents(self, n_samples: int = 1) -> Dict[str, Tensor]:
        return self.sample(n_samples)


def clinical_batch_to_dict(batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
    return {
        "sex": batch["sex"].float(),
        "age": batch["age"].float(),
        "hb": batch["hb"].float(),
        "wbc": batch["wbc"].float(),
        "plt": batch["plt"].float(),
    }
