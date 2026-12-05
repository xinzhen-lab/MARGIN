from copy import deepcopy

import torch
import torch.nn as nn


class ModelEMA:
    def __init__(self, module: nn.Module, decay: float):
        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must be in [0, 1).")
        self.decay = decay
        self.module = deepcopy(module).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, module: nn.Module) -> None:
        source = module.state_dict()
        for name, ema_value in self.module.state_dict().items():
            source_value = source[name].detach()
            if torch.is_floating_point(ema_value):
                ema_value.lerp_(source_value, 1.0 - self.decay)
            else:
                ema_value.copy_(source_value)
