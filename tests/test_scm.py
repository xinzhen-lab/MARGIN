import json
import math
import runpy
import sys
from pathlib import Path

import pyro
import torch
from PIL import Image

from margin.checkpointing import (
    capture_rng_state,
    config_from_payload,
    config_to_dict,
    load_checkpoint,
    load_module_state,
)
from margin.config import MAGRINConfig
from margin.models.clinical_predictor import ImageClinicalPredictor
from margin.models.scm import ClinicalSCM


def _observations():
    return {
        "sex": torch.tensor([[0.0], [1.0], [0.0], [1.0]]),
        "age": torch.tensor([[-1.0], [-0.3], [0.4], [1.0]]),
        "hb": torch.tensor([[-0.8], [-0.2], [0.3], [0.9]]),
        "wbc": torch.tensor([[-0.6], [0.1], [0.5], [0.7]]),
        "plt": torch.tensor([[-0.9], [-0.1], [0.2], [0.8]]),
    }


def test_scm_preserves_non_descendants_exactly() -> None:
    pyro.clear_param_store()
    model = ClinicalSCM(MAGRINConfig().scm).to(torch.device("cpu"))
    observations = _observations()

    null = model.counterfactual(observations, {}, num_particles=1)
    for name, value in observations.items():
        torch.testing.assert_close(null[name], value, rtol=0.0, atol=0.0)

    do_wbc = torch.zeros_like(observations["wbc"])
    counterfactual = model.counterfactual(
        observations, {"wbc": do_wbc}, num_particles=1
    )
    for name in ("sex", "age", "hb"):
        torch.testing.assert_close(
            counterfactual[name], observations[name], rtol=0.0, atol=0.0
        )
    torch.testing.assert_close(counterfactual["wbc"], do_wbc)
    assert torch.isfinite(counterfactual["plt"]).all()


def test_scm_svi_and_checkpoint_roundtrip(tmp_path) -> None:
    pyro.clear_param_store()
    config = MAGRINConfig()
    model = ClinicalSCM(config.scm)
    optimizer = pyro.optim.Adam({"lr": config.scm.lr})
    svi = pyro.infer.SVI(
        model.svi_model,
        model.guide_pass,
        optimizer,
        loss=pyro.infer.Trace_ELBO(),
    )
    loss = svi.step(**_observations())
    assert math.isfinite(float(loss))

    checkpoint_path = tmp_path / "scm.pt"
    torch.save(
        {
            "stage": "scm",
            "config": config_to_dict(config),
            "scm_state": model.state_dict(),
            "optimizer_state": optimizer.get_state(),
            "rng_state": capture_rng_state(),
        },
        checkpoint_path,
    )
    checkpoint = load_checkpoint(checkpoint_path)
    restored_config = config_from_payload(checkpoint["config"])
    restored_model = ClinicalSCM(restored_config.scm)
    load_module_state(restored_model, checkpoint, "scm")
    for expected, restored in zip(model.parameters(), restored_model.parameters()):
        torch.testing.assert_close(expected, restored)

    pyro.clear_param_store()
    restored_optimizer = pyro.optim.Adam({"lr": restored_config.scm.lr})
    restored_optimizer.set_state(checkpoint["optimizer_state"])
    restored_svi = pyro.infer.SVI(
        restored_model.svi_model,
        restored_model.guide_pass,
        restored_optimizer,
        loss=pyro.infer.Trace_ELBO(),
    )
    before = [parameter.detach().clone() for parameter in restored_model.parameters()]
    restored_svi.step(**_observations())
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, restored_model.parameters())
    )


def test_view_case_estimates_conditions_from_ct_and_pet(tmp_path, monkeypatch) -> None:
    config = MAGRINConfig()
    config.data.image_size = 8
    config_payload = config_to_dict(config)
    full_checkpoint = tmp_path / "full.pt"
    predictor_checkpoint = tmp_path / "predictor.pt"
    stats = {
        "binary_clinical": ["sex"],
        "stats": {name: {"mean": 0, "std": 1} for name in config.data.clinical_order[:-1]},
    }
    torch.save(
        {"stage": "full", "config": config_payload, "model_state": {}, "clinical_stats": stats},
        full_checkpoint,
    )
    torch.save(
        {
            "stage": "clinical_predictor",
            "config": config_payload,
            "model_state": ImageClinicalPredictor(config.data).state_dict(),
            "clinical_stats": stats,
        },
        predictor_checkpoint,
    )
    Image.new("L", (8, 8)).save(tmp_path / "ct.png")
    Image.new("L", (8, 8), color=255).save(tmp_path / "pet.png")
    manifest = tmp_path / "public.jsonl"
    manifest.write_text('{"id":"CASE001","ct":"ct.png","pet":"pet.png"}\n', encoding="utf-8")
    output = tmp_path / "output"
    script = Path(__file__).resolve().parents[1] / "scripts" / "view_case.py"
    monkeypatch.syspath_prepend(str(script.parent))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script), "--mode", "abm", "--checkpoint", str(full_checkpoint),
            "--manifest", str(manifest), "--sample-id", "CASE001",
            "--clinical-predictor-checkpoint", str(predictor_checkpoint),
            "--device", "cpu", "--seed", "11", "--output-dir", str(output),
        ],
    )

    class RecordingABM(torch.nn.Module):
        def __init__(self, config):
            super().__init__()

        def predict_abm(self, ct, clinical):
            assert clinical.shape == (1, 5)
            assert torch.isfinite(clinical).all()
            return {"pseudo_pet": ct, "refined_pet": ct, "abm_logits": ct}

    main = runpy.run_path(str(script))["main"]
    monkeypatch.setitem(main.__globals__, "MAGRINModel", RecordingABM)
    main()
    summary_path = output / "CASE001_estimated_conditions.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["clinical_source"] == "ct_pet_predictor"
    assert summary["seed"] == 11
    assert list(summary["clinical_model_inputs"]) == list(config.data.clinical_order)
    assert summary["estimated_clinical_values"]["sex"] in (0.0, 1.0)
    assert (output / "CASE001_imputed_abm_prob.png").is_file()
    main()
    assert json.loads(summary_path.read_text(encoding="utf-8")) == summary
