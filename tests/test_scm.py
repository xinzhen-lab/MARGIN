import math

import pyro
import torch

from margin.checkpointing import (
    capture_rng_state,
    config_from_payload,
    config_to_dict,
    load_checkpoint,
    load_module_state,
)
from margin.config import MAGRINConfig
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
