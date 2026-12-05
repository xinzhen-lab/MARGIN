import argparse
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from infer_counterfactual import _resolve_device
from margin.checkpointing import config_from_payload, config_to_dict, load_checkpoint
from margin.data import MAGRINDataset, validate_compatible_datasets
from margin.models.clinical_predictor import ImageClinicalPredictor


def run_epoch(model, loader, device, optimizer=None) -> float:
    model.train(optimizer is not None)
    total = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            clinical = batch["clinical"].to(device)
            output = model(batch["ct"].to(device), batch["pet"].to(device))
            loss = model.loss(output, clinical)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite clinical predictor loss.")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += loss.item() * clinical.size(0)
    return total / len(loader.dataset)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--abm-checkpoint", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--valid-manifest", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("epochs, batch size, and learning rate must be positive")

    device = _resolve_device(args.device)
    torch.manual_seed(args.seed)
    checkpoint = load_checkpoint(args.abm_checkpoint)
    if checkpoint.get("stage") != "full":
        parser.error("--abm-checkpoint must be a full-stage checkpoint")
    config = config_from_payload(checkpoint["config"])
    abm_clinical_stats = checkpoint.get("clinical_stats")
    del checkpoint

    train = MAGRINDataset(args.train_manifest, config.data, with_masks=False)
    valid = MAGRINDataset(args.valid_manifest, config.data, with_masks=False)
    validate_compatible_datasets(train, valid)
    if abm_clinical_stats is not None and train.clinical_stats != abm_clinical_stats:
        parser.error("training statistics must match the full ABM checkpoint")
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid, batch_size=args.batch_size)
    model = ImageClinicalPredictor(config.data).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, device, optimizer)
        valid_loss = run_epoch(model, valid_loader, device)
        print(f"epoch={epoch} train_loss={train_loss:.4f} valid_loss={valid_loss:.4f}")
        if valid_loss < best:
            best = valid_loss
            torch.save(
                {
                    "stage": "clinical_predictor",
                    "config": config_to_dict(config),
                    "model_state": model.state_dict(),
                    "clinical_stats": train.clinical_stats,
                    "epoch": epoch,
                    "valid_loss": best,
                },
                args.output,
            )


if __name__ == "__main__":
    main()
