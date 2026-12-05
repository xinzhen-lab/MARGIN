import random
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import torch
import torch.nn as nn

from margin.config import (
    CausalConfig,
    DataConfig,
    DisentanglementConfig,
    MAGRINConfig,
    ObjectiveConfig,
    OptimConfig,
    SCMConfig,
    SynthesisConfig,
)


def config_to_dict(config: MAGRINConfig) -> Dict[str, Any]:
    return asdict(config)


def config_from_payload(payload: Any) -> MAGRINConfig:
    if isinstance(payload, MAGRINConfig):
        payload = asdict(payload)
    if not isinstance(payload, dict):
        raise TypeError("Checkpoint config must be a MAGRINConfig or a dictionary.")

    def build(section_type, section_name):
        values = payload.get(section_name, {})
        valid_names = {field.name for field in fields(section_type)}
        return section_type(
            **{key: value for key, value in values.items() if key in valid_names}
        )

    return MAGRINConfig(
        data=build(DataConfig, "data"),
        synthesis=build(SynthesisConfig, "synthesis"),
        causal=build(CausalConfig, "causal"),
        scm=build(SCMConfig, "scm"),
        disentanglement=build(DisentanglementConfig, "disentanglement"),
        objective=build(ObjectiveConfig, "objective"),
        optim=build(OptimConfig, "optim"),
    )


def load_checkpoint(
    path: Union[str, Path], map_location: Union[str, torch.device] = "cpu"
) -> Dict[str, Any]:
    path = str(path)
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def extract_module_state(
    checkpoint: Dict[str, Any], module_key: str
) -> Dict[str, torch.Tensor]:
    direct_key = f"{module_key}_state"
    if direct_key in checkpoint:
        return checkpoint[direct_key]

    state_dict = checkpoint.get("model_state", checkpoint)
    if module_key == "model":
        return state_dict

    prefix = module_key + "."
    prefixed = {
        key[len(prefix) :]: value
        for key, value in state_dict.items()
        if key.startswith(prefix)
    }
    return prefixed if prefixed else state_dict


def load_module_state(
    module: nn.Module, checkpoint: Dict[str, Any], module_key: str
) -> None:
    module.load_state_dict(extract_module_state(checkpoint, module_key), strict=True)


def capture_rng_state(
    loader_generator: torch.Generator | None = None,
) -> Dict[str, Any]:
    numpy_state = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": numpy_state[0],
            "keys": torch.from_numpy(numpy_state[1].astype(np.int64, copy=True)),
            "position": numpy_state[2],
            "has_gauss": numpy_state[3],
            "cached_gaussian": numpy_state[4],
        },
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if loader_generator is not None:
        state["loader_generator"] = loader_generator.get_state()
    return state


def restore_rng_state(
    state: Dict[str, Any], loader_generator: torch.Generator | None = None
) -> None:
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state(
        (
            numpy_state["bit_generator"],
            numpy_state["keys"].cpu().numpy().astype(np.uint32, copy=False),
            int(numpy_state["position"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    if loader_generator is not None and "loader_generator" in state:
        loader_generator.set_state(state["loader_generator"].cpu())
