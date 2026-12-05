from dataclasses import dataclass, field
from typing import Sequence, Tuple


@dataclass
class DataConfig:
    image_size: int = 192
    image_channels: int = 1
    image_normalization: str = "png_255"
    ct_clip: Tuple[float, float] = (-500.0, 1000.0)
    pet_clip: Tuple[float, float] = (0.01, 7.0)
    clinical_order: Sequence[str] = ("wbc", "hb", "plt", "age", "sex")
    binary_clinical: Sequence[str] = ("sex",)

    @property
    def clinical_dim(self) -> int:
        return len(self.clinical_order)


@dataclass
class SynthesisConfig:
    in_channels: int = 1
    out_channels: int = 1
    ngf: int = 64
    ndf: int = 64
    which_model_netG: str = "resnet_9blocks"
    which_model_netD: str = "basic"
    n_layers_D: int = 3
    norm: str = "instance"
    no_dropout: bool = True
    no_lsgan: bool = False
    pool_size: int = 50
    lambda_cycle: float = 10.0
    lambda_identity: float = 0.0


@dataclass
class CausalConfig:
    hps: str = "ukbb192"
    in_channels: int = 1
    input_res: int = 192
    enc_arch: str = "192b1d2,96b3d2,48b7d2,24b11d2,12b7d2,6b3d6,1b2"
    dec_arch: str = "1b2,6b4,12b8,24b12,48b8,96b4,192b2"
    widths: Sequence[int] = (32, 64, 96, 128, 160, 192, 512)
    bottleneck: int = 4
    z_dim: int = 16
    z_max_res: int = 96
    bias_max_res: int = 64
    x_like: str = "diag_dgauss"
    std_init: float = 0.0
    cond_prior: bool = False
    q_correction: bool = False
    beta_kl: float = 7.0
    recon_weight: float = 1.0
    counterfactual_temperature: float = 1.0
    kl_free_bits: float = 0.0


@dataclass
class SCMConfig:
    continuous_order: Sequence[str] = ("age", "hb", "wbc", "plt")
    binary_order: Sequence[str] = ("sex",)
    flow_widths: Sequence[int] = (16, 16)
    flow_log_scale_clip: float = 5.0
    lr: float = 1e-3
    epochs: int = 100
    batch_size: int = 32


@dataclass
class DisentanglementConfig:
    in_channels: int = 1
    ct_channels: int = 1
    base_channels: int = 32
    feature_dim: int = 128
    contrast_margin: float = 1.0
    seg_weight: float = 10.0
    contrast_weight: float = 1e-3
    critic_weight: float = 1e-2
    gradient_penalty_weight: float = 10.0
    pseudo_ibm_weight: float = 1e-2
    abm_aux_weight: float = 0.5
    ibm_reconstruction_weight: float = 1.0
    dice_weight: float = 1.0
    ce_weight: float = 1.0


@dataclass
class OptimConfig:
    synthesis_lr: float = 2e-4
    synthesis_betas: Tuple[float, float] = (0.5, 0.999)
    synthesis_weight_decay: float = 0.0
    hvae_lr: float = 1e-3
    hvae_betas: Tuple[float, float] = (0.9, 0.9)
    hvae_weight_decay: float = 0.1
    hvae_ema_decay: float = 0.999
    full_lr: float = 2e-4
    full_betas: Tuple[float, float] = (0.5, 0.999)
    full_weight_decay: float = 1e-4
    hvae_grad_clip: float = 350.0
    full_grad_clip: float = 350.0
    batch_size: int = 8
    epochs: int = 50
    num_workers: int = 4
    seed: int = 7


@dataclass
class ObjectiveConfig:
    synthesis_weight: float = 10.0
    hvae_weight: float = 10.0


@dataclass
class MAGRINConfig:
    data: DataConfig = field(default_factory=DataConfig)
    synthesis: SynthesisConfig = field(default_factory=SynthesisConfig)
    causal: CausalConfig = field(default_factory=CausalConfig)
    scm: SCMConfig = field(default_factory=SCMConfig)
    disentanglement: DisentanglementConfig = field(
        default_factory=DisentanglementConfig
    )
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
