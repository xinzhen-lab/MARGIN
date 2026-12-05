import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from margin.checkpointing import (
    capture_rng_state,
    config_from_payload,
    restore_rng_state,
)
from margin.config import (
    CausalConfig,
    DataConfig,
    DisentanglementConfig,
    MAGRINConfig,
    SynthesisConfig,
)
from margin.data.datasets import (
    MAGRINDataset,
    _normalize_png_tensor,
    validate_compatible_datasets,
)
from margin.data.manifest import build_manifests_from_excel
from margin.models.causal import ConditionalHVAERefiner, DGaussNet
from margin.models.disentanglement import ABMDisentangler, _spatial_vectors
from margin.models.dscm import MAGRINDSCM
from margin.models.synthesis import CycleSynthesisModel
from margin.training import ModelEMA


def test_hvae_has_38_stochastic_layers() -> None:
    config = CausalConfig()
    count = 0
    for stage in config.dec_arch.split(","):
        resolution = int(stage.split("b")[0])
        blocks = int(stage.split("b")[1])
        if resolution <= config.z_max_res:
            count += blocks
    assert count == 38


def test_supplementary_objective_weights() -> None:
    config = MAGRINConfig()
    assert config.objective.synthesis_weight == 10.0
    assert config.objective.hvae_weight == 10.0
    assert config.disentanglement.seg_weight == 10.0
    assert config.disentanglement.pseudo_ibm_weight == 1e-2
    assert config.disentanglement.contrast_weight == 1e-3
    assert config.disentanglement.critic_weight == 1e-2
    assert config.disentanglement.abm_aux_weight > 0
    assert config.disentanglement.ibm_reconstruction_weight > 0
    assert config.causal.beta_kl == 7.0


def test_negative_sample_is_abm_suppressed_image() -> None:
    image = torch.tensor([[[[0.2, -0.4], [0.7, -0.1]]]])
    mask = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    negative = ABMDisentangler._negative_sample(image, mask)
    torch.testing.assert_close(negative, image * (1.0 - mask))


def test_segmentation_decoder_excludes_ibm_features() -> None:
    config = DisentanglementConfig(base_channels=8, feature_dim=16)
    model = ABMDisentangler(config)
    first_conv = model.decoder.decode[0].block[0]
    assert first_conv.in_channels == config.base_channels * 8 + config.feature_dim


def test_disentanglement_has_non_collapse_decoders() -> None:
    model = ABMDisentangler(DisentanglementConfig(base_channels=8, feature_dim=16))
    assert model.abm_aux_decoder is not None
    assert model.ibm_reconstruction_decoder is not None


def test_spatial_critic_preserves_feature_locations() -> None:
    features = torch.randn(2, 16, 3, 4)
    vectors = _spatial_vectors(features)
    assert vectors.shape == (24, 16)


def test_disentanglement_losses_backpropagate_to_all_branches() -> None:
    model = ABMDisentangler(DisentanglementConfig(base_channels=8, feature_dim=16))
    refined_pet = torch.rand(2, 1, 32, 32) * 2.0 - 1.0
    ct = torch.rand(2, 1, 32, 32) * 2.0 - 1.0
    mask = (torch.rand(2, 1, 32, 32) > 0.8).float()

    critic_out = model.critic_losses(refined_pet, mask)
    critic_out["critic_loss"].backward()
    assert model.critic.net.net[0].weight.grad is not None

    model.zero_grad(set_to_none=True)
    model.critic.requires_grad_(False)
    generator_out = model.generator_losses(refined_pet, ct, mask)
    generator_out["loss_total"].backward()
    assert generator_out["abm_logits"].shape == mask.shape
    assert model.abm_aux_decoder.decode[-1].weight.grad is not None
    assert model.ibm_reconstruction_decoder.decode[-1].weight.grad is not None


def test_empty_abm_mask_has_no_impossible_contrast_target() -> None:
    model = ABMDisentangler(DisentanglementConfig(base_channels=8, feature_dim=16))
    refined_pet = torch.rand(1, 1, 32, 32) * 2.0 - 1.0
    ct = torch.rand(1, 1, 32, 32) * 2.0 - 1.0
    empty_mask = torch.zeros(1, 1, 32, 32)
    output = model.generator_losses(refined_pet, ct, empty_mask)
    assert output["loss_contrast"].item() == 0.0


def test_scm_log_scale_is_bounded() -> None:
    assert MAGRINConfig().scm.flow_log_scale_clip > 0


def test_old_checkpoint_config_uses_current_optional_defaults() -> None:
    config = config_from_payload({"causal": {"z_max_res": 96}})
    assert config.disentanglement.abm_aux_weight > 0
    assert config.disentanglement.ibm_reconstruction_weight > 0
    assert config.scm.flow_log_scale_clip > 0


def test_manifest_uses_first_sheet_and_excel_relative_paths(tmp_path) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    for name in ("ct.png", "pet.png", "abm.png"):
        Image.new("L", (8, 8), color=255).save(image_dir / name)

    excel_path = tmp_path / "clinical.xlsx"
    pd.DataFrame(
        [
            {
                "sample_id": "CASE001",
                "ct_path": "images/ct.png",
                "pet_path": "images/pet.png",
                "abm_path": "images/abm.png",
                "WBC": 5.0,
                "Hb": 130.0,
                "PLT": 220.0,
                "Age": 50.0,
                "Sex": 0,
            }
        ]
    ).to_excel(excel_path, index=False)

    outputs = build_manifests_from_excel(
        excel_path=str(excel_path),
        output_dir=str(tmp_path / "manifests"),
        sheet_name=None,
        column_map={
            "id": "sample_id",
            "ct": "ct_path",
            "pet": "pet_path",
            "abm_mask": "abm_path",
            "wbc": "WBC",
            "hb": "Hb",
            "plt": "PLT",
            "age": "Age",
            "sex": "Sex",
            "split": None,
        },
        ct_dir=None,
        pet_dir=None,
        abm_dir=None,
        ct_suffix=".png",
        pet_suffix=".png",
        abm_suffix=".png",
        valid_ratio=0.0,
        test_ratio=0.0,
        seed=7,
        binary_keys=("sex",),
    )
    record = json.loads(
        Path(outputs["train"]).read_text(encoding="utf-8").splitlines()[0]
    )
    assert record["ct"] == str((image_dir / "ct.png").resolve())
    dataset = MAGRINDataset(outputs["train"], DataConfig(image_size=8), with_masks=True)
    sample = dataset[0]
    assert sample["ct"].shape == (1, 8, 8)
    assert sample["ct"].min().item() == 1.0
    assert sample["abm_mask"].min().item() == 1.0
    with pytest.raises(ValueError, match="share sample ids"):
        validate_compatible_datasets(dataset, dataset)


def test_get_by_id_decodes_only_matching_image(tmp_path) -> None:
    Image.new("L", (8, 8)).save(tmp_path / "ct.png")
    (tmp_path / "invalid.png").write_text("invalid image", encoding="utf-8")
    clinical = {"wbc": 5.0, "hb": 130.0, "plt": 220.0, "age": 50.0, "sex": 0}
    rows = [
        {"id": "OTHER", "ct": "invalid.png", "clinical": clinical},
        {"id": "CASE001", "ct": "ct.png", "clinical": clinical},
    ]
    manifest = tmp_path / "test.jsonl"
    manifest.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    stats = {
        "clinical_order": list(clinical),
        "binary_clinical": ["sex"],
        "stats": {key: {"mean": 0, "std": 1} for key in clinical if key != "sex"},
    }
    (tmp_path / "clinical_stats.json").write_text(json.dumps(stats), encoding="utf-8")
    dataset = MAGRINDataset(
        str(manifest), DataConfig(image_size=8), with_pet=False, with_masks=False
    )
    assert dataset.get_by_id("CASE001")["ct"].shape == (1, 8, 8)
    with pytest.raises(ValueError, match="Sample id not found: MISSING"):
        dataset.get_by_id("MISSING")


def test_invalid_manifest_reports_line_number(tmp_path) -> None:
    manifest = tmp_path / "test.jsonl"
    manifest.write_text("\n{invalid}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"test\.jsonl:2"):
        MAGRINDataset(str(manifest), DataConfig())


def test_png_255_normalization_does_not_misread_low_dynamic_range() -> None:
    pixels = torch.tensor([0.0, 1.0, 255.0])
    normalized = _normalize_png_tensor(pixels)
    expected = pixels / 255.0 * 2.0 - 1.0
    torch.testing.assert_close(normalized, expected)


def test_synthesis_uses_reference_initialization_and_basic_patchgan_depth() -> None:
    config = SynthesisConfig(ngf=8, ndf=8, n_layers_D=5)
    model = CycleSynthesisModel(config)
    first_conv = next(
        layer for layer in model.netG_A.modules() if isinstance(layer, torch.nn.Conv2d)
    )
    assert abs(float(first_conv.weight.std()) - 0.02) < 0.005
    discriminator_convs = [
        layer for layer in model.netD_A.modules() if isinstance(layer, torch.nn.Conv2d)
    ]
    assert len(discriminator_convs) == 5


def test_dgauss_std_initialization_is_honored() -> None:
    args = type(
        "Args",
        (),
        {
            "widths": [8],
            "input_channels": 1,
            "std_init": 0.5,
            "x_like": "fixed_dgauss",
        },
    )()
    likelihood = DGaussNet(args)
    torch.testing.assert_close(
        likelihood.x_logscale.bias,
        torch.full_like(likelihood.x_logscale.bias, torch.log(torch.tensor(0.5))),
    )
    assert not likelihood.x_logscale.weight.requires_grad


def test_hvae_ema_updates_and_remains_frozen() -> None:
    source = torch.nn.Linear(2, 1, bias=False)
    torch.nn.init.zeros_(source.weight)
    ema = ModelEMA(source, decay=0.5)
    torch.nn.init.ones_(source.weight)
    ema.update(source)
    torch.testing.assert_close(
        ema.module.weight, torch.full_like(ema.module.weight, 0.5)
    )
    assert not any(parameter.requires_grad for parameter in ema.module.parameters())
    assert MAGRINConfig().optim.hvae_ema_decay == 0.999


def test_rng_state_roundtrip_includes_loader_generator() -> None:
    random.seed(11)
    np.random.seed(11)
    torch.manual_seed(11)
    loader_generator = torch.Generator().manual_seed(11)
    state = capture_rng_state(loader_generator)
    expected = (
        random.random(),
        float(np.random.rand()),
        torch.rand(1),
        torch.rand(1, generator=loader_generator),
    )

    restore_rng_state(state, loader_generator)
    actual = (
        random.random(),
        float(np.random.rand()),
        torch.rand(1),
        torch.rand(1, generator=loader_generator),
    )
    assert expected[0] == actual[0]
    assert expected[1] == actual[1]
    torch.testing.assert_close(expected[2], actual[2])
    torch.testing.assert_close(expected[3], actual[3])


class _StubHVAE:
    def abduct(self, x, parents, t=None):
        self.x = x
        return []

    def forward_latents(self, latents, parents):
        parent_offset = parents[:, :1, :1, :1]
        location = self.x * 0.5 + parent_offset
        return location, torch.ones_like(location)


class _StubRefiner:
    def __init__(self):
        self.model = _StubHVAE()

    @staticmethod
    def _expand_parents(clinical):
        return clinical[..., None, None].repeat(1, 1, 2, 2)


def test_null_intervention_returns_factual_refined_pet() -> None:
    dscm = MAGRINDSCM(_StubRefiner())
    pseudo_pet = torch.tensor([[[[-0.5, 0.2], [0.8, -0.1]]]])
    clinical = torch.zeros(1, 1)
    output = dscm.counterfactual_decode(pseudo_pet, clinical, clinical)
    assert torch.equal(output["counterfactual_pet"], output["factual_pet"])


def test_conditional_prior_refines_with_posterior_latents() -> None:
    config = CausalConfig(
        input_res=4,
        enc_arch="4b1d4,1b1",
        dec_arch="1b1,4b1",
        widths=(8, 8),
        z_dim=2,
        cond_prior=True,
    )
    model = ConditionalHVAERefiner(config, DataConfig(image_size=4)).eval()
    pseudo_pet = torch.zeros(1, 1, 4, 4)
    with torch.no_grad():
        refined = model.refine(pseudo_pet, torch.zeros(1, 5))
    assert refined.shape == pseudo_pet.shape
    assert torch.isfinite(refined).all()
