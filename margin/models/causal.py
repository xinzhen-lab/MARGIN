from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.distributions as dist
import torch.nn.functional as F
from torch import Tensor

from margin.config import CausalConfig, DataConfig

EPS = -9


@torch.jit.script
def gaussian_kl(
    q_loc: Tensor, q_logscale: Tensor, p_loc: Tensor, p_logscale: Tensor
) -> Tensor:
    return (
        -0.5
        + p_logscale
        - q_logscale
        + 0.5
        * (q_logscale.exp().pow(2) + (q_loc - p_loc).pow(2))
        / p_logscale.exp().pow(2)
    )


@torch.jit.script
def sample_gaussian(loc: Tensor, logscale: Tensor) -> Tensor:
    return loc + logscale.exp() * torch.randn_like(loc)


class Block(nn.Module):
    def __init__(
        self,
        in_width: int,
        bottleneck: int,
        out_width: int,
        kernel_size: int = 3,
        residual: bool = True,
        down_rate: Optional[int] = None,
        version: Optional[str] = None,
    ):
        super().__init__()
        self.d = down_rate
        self.residual = residual
        padding = 0 if kernel_size == 1 else 1

        if version == "light":
            activation = nn.ReLU()
            self.conv = nn.Sequential(
                activation,
                nn.Conv2d(in_width, bottleneck, kernel_size, 1, padding),
                activation,
                nn.Conv2d(bottleneck, out_width, kernel_size, 1, padding),
            )
        else:
            activation = nn.GELU()
            self.conv = nn.Sequential(
                activation,
                nn.Conv2d(in_width, bottleneck, 1, 1),
                activation,
                nn.Conv2d(bottleneck, bottleneck, kernel_size, 1, padding),
                activation,
                nn.Conv2d(bottleneck, bottleneck, kernel_size, 1, padding),
                activation,
                nn.Conv2d(bottleneck, out_width, 1, 1),
            )

        if self.residual and in_width != out_width:
            self.width_proj = nn.Conv2d(in_width, out_width, 1, 1)

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv(x)
        if self.residual:
            if x.shape[1] != out.shape[1]:
                x = self.width_proj(x)
            out = x + out
        if self.d:
            if isinstance(self.d, float):
                out = F.adaptive_avg_pool2d(out, int(out.shape[-1] / self.d))
            else:
                out = F.avg_pool2d(out, kernel_size=self.d, stride=self.d)
        return out


class Encoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        stages = []
        for i, stage in enumerate(args.enc_arch.split(",")):
            start = stage.index("b") + 1
            end = stage.index("d") if "d" in stage else None
            n_blocks = int(stage[start:end])
            if i == 0:
                if n_blocks == 0 and "d" not in stage:
                    stem_width, stem_stride = args.widths[1], 2
                    continue
                stem_width, stem_stride = args.widths[0], 1
                self.stem = nn.Conv2d(
                    args.input_channels,
                    stem_width,
                    kernel_size=7,
                    stride=stem_stride,
                    padding=3,
                )
            stages += [(args.widths[i], None) for _ in range(n_blocks)]
            if "d" in stage:
                stages += [(args.widths[i + 1], int(stage[stage.index("d") + 1]))]
        blocks = []
        for i, (width, d) in enumerate(stages):
            prev_width = stages[max(0, i - 1)][0]
            bottleneck = int(prev_width / args.bottleneck)
            blocks.append(
                Block(prev_width, bottleneck, width, down_rate=d, version=args.vr)
            )
        for block in blocks:
            block.conv[-1].weight.data *= np.sqrt(1 / len(blocks))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: Tensor) -> Dict[int, Tensor]:
        x = self.stem(x)
        acts = {}
        for block in self.blocks:
            x = block(x)
            if x.shape[2] % 2 and x.shape[2] > 1:
                x = F.pad(x, [0, 1, 0, 1])
            acts[x.size(-1)] = x
        return acts


class DecoderBlock(nn.Module):
    def __init__(self, args, in_width: int, out_width: int, resolution: int):
        super().__init__()
        bottleneck = int(in_width / args.bottleneck)
        self.res = resolution
        self.stochastic = self.res <= args.z_max_res
        self.z_dim = args.z_dim
        self.cond_prior = args.cond_prior
        self.q_correction = args.q_correction
        k = 3 if self.res > 2 else 1

        self.prior = Block(
            (in_width + args.context_dim if self.cond_prior else in_width),
            bottleneck,
            2 * self.z_dim + in_width,
            kernel_size=k,
            residual=False,
            version=args.vr,
        )
        if self.stochastic:
            self.posterior = Block(
                2 * in_width + args.context_dim,
                bottleneck,
                2 * self.z_dim,
                kernel_size=k,
                residual=False,
                version=args.vr,
            )
        self.z_proj = nn.Conv2d(self.z_dim + args.context_dim, in_width, 1)
        if not self.q_correction:
            self.z_feat_proj = nn.Conv2d(self.z_dim + in_width, out_width, 1)
        self.conv = Block(
            in_width, bottleneck, out_width, kernel_size=k, version=args.vr
        )

    def forward_prior(
        self, z: Tensor, pa: Optional[Tensor] = None, t: Optional[float] = None
    ):
        if self.cond_prior:
            z = torch.cat([z, pa], dim=1)
        z = self.prior(z)
        p_loc = z[:, : self.z_dim, ...]
        p_logscale = z[:, self.z_dim : 2 * self.z_dim, ...]
        p_features = z[:, 2 * self.z_dim :, ...]
        if t is not None:
            p_logscale = p_logscale + torch.tensor(t).to(z.device).log()
        return p_loc, p_logscale, p_features

    def forward_posterior(
        self, z: Tensor, x: Tensor, pa: Tensor, t: Optional[float] = None
    ):
        q_loc, q_logscale = self.posterior(torch.cat([z, pa, x], dim=1)).chunk(2, dim=1)
        if t is not None:
            q_logscale = q_logscale + torch.tensor(t).to(z.device).log()
        return q_loc, q_logscale


class Decoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        stages = []
        for i, stage in enumerate(args.dec_arch.split(",")):
            res = int(stage.split("b")[0])
            n_blocks = int(stage[stage.index("b") + 1 :])
            stages += [(res, args.widths[::-1][i]) for _ in range(n_blocks)]
        self.blocks = []
        for i, (res, width) in enumerate(stages):
            next_width = stages[min(len(stages) - 1, i + 1)][1]
            self.blocks.append(DecoderBlock(args, width, next_width, res))
        self._scale_weights()
        self.blocks = nn.ModuleList(self.blocks)
        self.all_res = list(np.unique([stage[0] for stage in stages]))
        bias = []
        for i, res in enumerate(self.all_res):
            if res <= args.bias_max_res:
                bias.append(
                    nn.Parameter(torch.zeros(1, args.widths[::-1][i], res, res))
                )
        self.bias = nn.ParameterList(bias)
        self.cond_prior = args.cond_prior
        self.is_drop_cond = False

    def forward(
        self,
        parents: Tensor,
        x: Optional[Dict[int, Tensor]] = None,
        t: Optional[float] = None,
        abduct: bool = False,
        latents: Optional[List[Optional[Tensor]]] = None,
    ):
        bias = {r.shape[2]: r for r in self.bias}
        h = z = bias[1].repeat(parents.shape[0], 1, 1, 1)
        p_sto, p_det = (
            self.drop_cond() if (self.training and self.cond_prior) else (1, 1)
        )
        stats = []
        for i, block in enumerate(self.blocks):
            res = block.res
            pa = parents[..., :res, :res].clone()

            if self.is_drop_cond:
                pa_sto, pa_det = pa.clone(), pa.clone()
                pa_sto[:, 2:, ...] = pa_sto[:, 2:, ...] * p_sto
                pa_det[:, 2:, ...] = pa_det[:, 2:, ...] * p_det
            else:
                pa_sto = pa_det = pa

            if h.size(-1) < res:
                b = bias[res] if res in bias else 0
                h = b + F.interpolate(h, scale_factor=res / h.shape[-1])
            else:
                b = bias[res] if res in bias else 0

            if block.q_correction:
                p_input = h
            else:
                p_input = (
                    b + F.interpolate(z, scale_factor=res / z.shape[-1])
                    if z.size(-1) < res
                    else z
                )
            p_loc, p_logscale, p_feat = block.forward_prior(p_input, pa_sto, t=t)

            if block.stochastic:
                if x is not None:
                    q_loc, q_logscale = block.forward_posterior(h, x[res], pa, t=t)
                    z = sample_gaussian(q_loc, q_logscale)
                    stat = dict(kl=gaussian_kl(q_loc, q_logscale, p_loc, p_logscale))
                    if abduct:
                        if block.cond_prior:
                            stat.update(
                                dict(
                                    z={
                                        "z": z,
                                        "q_loc": q_loc,
                                        "q_logscale": q_logscale,
                                    }
                                )
                            )
                        else:
                            stat.update(dict(z=z))
                    stats.append(stat)
                else:
                    if latents is not None and i < len(latents):
                        z = latents[i]
                        z = sample_gaussian(p_loc, p_logscale) if z is None else z
                    else:
                        z = sample_gaussian(p_loc, p_logscale)
                        if abduct and block.cond_prior:
                            stats.append(
                                dict(z={"p_loc": p_loc, "p_logscale": p_logscale})
                            )
            else:
                z = p_loc

            h = h + p_feat
            h = h + block.z_proj(torch.cat([z, pa], dim=1))
            h = block.conv(h)
            if not block.q_correction and (i + 1) < len(self.blocks):
                z = block.z_feat_proj(torch.cat([z, p_feat], dim=1))
        return h, stats

    def _scale_weights(self):
        scale = np.sqrt(1 / len(self.blocks))
        for block in self.blocks:
            block.z_proj.weight.data *= scale
            block.conv.conv[-1].weight.data *= scale
            block.prior.conv[-1].weight.data *= 0.0

    @torch.no_grad()
    def drop_cond(self) -> Tuple[int, int]:
        opt = dist.Categorical((1.0 / 3.0) * torch.ones(3)).sample()
        if opt == 0:
            return 0, 1
        if opt == 1:
            return 1, 0
        return 1, 1


class DGaussNet(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.x_loc = nn.Conv2d(
            args.widths[0], args.input_channels, kernel_size=1, stride=1
        )
        self.x_logscale = nn.Conv2d(
            args.widths[0], args.input_channels, kernel_size=1, stride=1
        )
        if args.std_init < 0:
            raise ValueError("std_init must be non-negative.")
        if args.std_init > 0:
            nn.init.zeros_(self.x_logscale.weight)
            nn.init.constant_(self.x_logscale.bias, np.log(args.std_init))
            covariance = args.x_like.split("_")[0]
            if covariance == "fixed":
                self.x_logscale.weight.requires_grad = False
                self.x_logscale.bias.requires_grad = False
            elif covariance == "shared":
                self.x_logscale.weight.requires_grad = False
                self.x_logscale.bias.requires_grad = True
            elif covariance != "diag":
                raise ValueError(f"Unsupported likelihood covariance: {covariance}")

    def forward(self, h: Tensor, x: Optional[Tensor] = None, t: Optional[float] = None):
        loc, logscale = self.x_loc(h), self.x_logscale(h).clamp(min=EPS)
        if t is not None:
            logscale = logscale + torch.tensor(t).to(h.device).log()
        return loc, logscale

    def approx_cdf(self, x: Tensor):
        return 0.5 * (
            1.0 + torch.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * torch.pow(x, 3)))
        )

    def nll(self, h: Tensor, x: Tensor):
        loc, logscale = self.forward(h, x)
        centered_x = x - loc
        inv_stdv = torch.exp(-logscale)
        plus_in = inv_stdv * (centered_x + 1.0 / 255.0)
        cdf_plus = self.approx_cdf(plus_in)
        min_in = inv_stdv * (centered_x - 1.0 / 255.0)
        cdf_min = self.approx_cdf(min_in)
        log_cdf_plus = torch.log(cdf_plus.clamp(min=1e-12))
        log_one_minus_cdf_min = torch.log((1.0 - cdf_min).clamp(min=1e-12))
        cdf_delta = cdf_plus - cdf_min
        log_probs = torch.where(
            x < -0.999,
            log_cdf_plus,
            torch.where(
                x > 0.999,
                log_one_minus_cdf_min,
                torch.log(cdf_delta.clamp(min=1e-12)),
            ),
        )
        return -1.0 * log_probs.mean(dim=(1, 2, 3))

    def sample(self, h: Tensor, return_loc: bool = True, t: Optional[float] = None):
        if return_loc:
            x, logscale = self.forward(h)
        else:
            loc, logscale = self.forward(h, t=t)
            x = loc + torch.exp(logscale) * torch.randn_like(loc)
        x = torch.clamp(x, min=-1.0, max=1.0)
        return x, logscale.exp()


class HVAE(nn.Module):
    def __init__(self, args):
        super().__init__()
        args.vr = "light" if "ukbb" in args.hps else None
        likelihood_parts = args.x_like.split("_", maxsplit=1)
        if len(likelihood_parts) != 2 or likelihood_parts[1] != "dgauss":
            raise ValueError(f"Unsupported image likelihood: {args.x_like}")
        self.encoder = Encoder(args)
        self.decoder = Decoder(args)
        self.likelihood = DGaussNet(args)
        self.cond_prior = args.cond_prior
        self.free_bits = args.kl_free_bits

    def forward(self, x: Tensor, parents: Tensor, beta: float = 1.0):
        acts = self.encoder(x)
        h, stats = self.decoder(parents=parents, x=acts)
        nll_pp = self.likelihood.nll(h, x)
        if self.free_bits > 0:
            free_bits = torch.tensor(self.free_bits).type_as(nll_pp)
            kl_pp = 0.0
            for stat in stats:
                kl_pp += torch.maximum(
                    free_bits, stat["kl"].sum(dim=(2, 3)).mean(dim=0)
                ).sum()
        else:
            kl_pp = torch.zeros_like(nll_pp)
            for stat in stats:
                kl_pp += stat["kl"].sum(dim=(1, 2, 3))
        kl_pp = kl_pp / np.prod(x.shape[1:])
        kl_pp = kl_pp.mean()
        nll_pp = nll_pp.mean()
        nelbo = nll_pp + beta * kl_pp
        return dict(elbo=nelbo, nll=nll_pp, kl=kl_pp)

    def sample(
        self, parents: Tensor, return_loc: bool = True, t: Optional[float] = None
    ):
        h, _ = self.decoder(parents=parents, t=t)
        return self.likelihood.sample(h, return_loc, t=t)

    def abduct(
        self,
        x: Tensor,
        parents: Tensor,
        cf_parents: Optional[Tensor] = None,
        alpha: float = 0.5,
        t: Optional[float] = None,
    ):
        acts = self.encoder(x)
        _, q_stats = self.decoder(x=acts, parents=parents, abduct=True, t=t)
        q_stats = [s["z"] for s in q_stats]

        if self.cond_prior and cf_parents is not None:
            _, p_stats = self.decoder(parents=cf_parents, abduct=True, t=t)
            p_stats = [s["z"] for s in p_stats]

            cf_zs = []
            for i in range(len(q_stats)):
                q_loc = q_stats[i]["q_loc"]
                q_scale = q_stats[i]["q_logscale"].exp()
                u = (q_stats[i]["z"] - q_loc) / q_scale
                p_loc = p_stats[i]["p_loc"]
                p_var = p_stats[i]["p_logscale"].exp().pow(2)

                r_loc = alpha * q_loc + (1 - alpha) * p_loc
                r_var = alpha**2 * q_scale.pow(2) + (1 - alpha) ** 2 * p_var
                r_scale = r_var.sqrt()
                r_scale = r_scale * t if t is not None else r_scale
                cf_zs.append(r_loc + r_scale * u)
            return cf_zs
        if self.cond_prior:
            return [stat["z"] for stat in q_stats]
        return q_stats

    def forward_latents(
        self, latents: List[Tensor], parents: Tensor, t: Optional[float] = None
    ):
        h, _ = self.decoder(latents=latents, parents=parents, t=t)
        return self.likelihood.sample(h, t=t)


class ConditionalHVAERefiner(nn.Module):
    def __init__(self, config: CausalConfig, data_config: DataConfig):
        super().__init__()
        if config.input_res != data_config.image_size:
            raise ValueError("HVAE input_res must match data image_size.")
        if config.in_channels != data_config.image_channels:
            raise ValueError("HVAE channels must match data image_channels.")
        if config.counterfactual_temperature <= 0:
            raise ValueError("counterfactual_temperature must be positive.")
        if config.beta_kl < 0 or config.recon_weight < 0:
            raise ValueError("HVAE loss weights must be non-negative.")
        self.config = config
        self.data_config = data_config
        self.args = SimpleNamespace(
            hps=config.hps,
            input_channels=config.in_channels,
            input_res=config.input_res,
            enc_arch=config.enc_arch,
            dec_arch=config.dec_arch,
            widths=list(config.widths),
            bottleneck=config.bottleneck,
            z_dim=config.z_dim,
            z_max_res=config.z_max_res,
            bias_max_res=config.bias_max_res,
            x_like=config.x_like,
            std_init=config.std_init,
            cond_prior=config.cond_prior,
            q_correction=config.q_correction,
            context_dim=data_config.clinical_dim,
            kl_free_bits=config.kl_free_bits,
            vr=None,
        )
        self.model = HVAE(self.args)

    def _expand_parents(self, clinical: Tensor) -> Tensor:
        return clinical[..., None, None].repeat(
            1, 1, self.config.input_res, self.config.input_res
        )

    def forward(
        self, pseudo_pet: Tensor, clinical: Tensor, target_pet: Tensor
    ) -> Dict[str, Tensor]:
        parents = self._expand_parents(clinical)
        out = self.model(target_pet, parents, beta=1.0)
        latents = self.model.abduct(pseudo_pet, parents)
        refined_pet, _ = self.model.forward_latents(latents, parents)
        loss_recon = F.l1_loss(refined_pet, target_pet)
        loss_total = (
            self.config.recon_weight * loss_recon
            + out["nll"]
            + self.config.beta_kl * out["kl"]
        )
        return {
            "refined_pet": refined_pet,
            "loss_total": loss_total,
            "loss_recon": loss_recon,
            "loss_kl": out["kl"],
        }

    def refine(self, pseudo_pet: Tensor, clinical: Tensor) -> Tensor:
        parents = self._expand_parents(clinical)
        latents = self.model.abduct(pseudo_pet, parents)
        refined_pet, _ = self.model.forward_latents(latents, parents)
        return refined_pet

    @torch.no_grad()
    def counterfactual(
        self, pseudo_pet: Tensor, clinical: Tensor, cf_clinical: Tensor
    ) -> Tensor:
        parents = self._expand_parents(clinical)
        cf_parents = self._expand_parents(cf_clinical)
        latents = self.model.abduct(
            x=pseudo_pet,
            parents=parents,
            t=self.config.counterfactual_temperature,
        )
        cf_loc, cf_scale = self.model.forward_latents(latents, cf_parents)
        rec_loc, rec_scale = self.model.forward_latents(latents, parents)
        u = (pseudo_pet - rec_loc) / rec_scale.clamp(min=1e-12)
        raw_cf_pet = torch.clamp(cf_loc + cf_scale * u, min=-1.0, max=1.0)
        cf_pet = torch.clamp(rec_loc + raw_cf_pet - pseudo_pet, min=-1.0, max=1.0)
        null_mask = (cf_clinical == clinical).all(dim=1)[:, None, None, None]
        return torch.where(null_mask, rec_loc, cf_pet)
