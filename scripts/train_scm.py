import argparse
import math
from pathlib import Path
import random
import sys

import numpy as np
import pyro
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from margin.config import MAGRINConfig
from margin.checkpointing import (
    capture_rng_state,
    config_from_payload,
    config_to_dict,
    load_checkpoint,
    load_module_state,
    restore_rng_state,
)
from margin.data import MAGRINDataset, validate_compatible_datasets
from margin.models.scm import ClinicalSCM, clinical_batch_to_dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--valid-manifest", default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-dir", default="outputs/scm")
    parser.add_argument("--resume", default=None)
    return parser.parse_args()


def evaluate(svi, model, loader, device):
    model.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            batch = {
                k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()
            }
            obs = clinical_batch_to_dict(batch)
            loss = svi.evaluate_loss(**obs)
            if not math.isfinite(float(loss)):
                raise FloatingPointError("Non-finite SCM validation loss.")
            total += float(loss)
            n += obs["sex"].shape[0]
    return total / max(n, 1)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    loader_generator = torch.Generator().manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resume_checkpoint = None
    if args.resume:
        resume_checkpoint = load_checkpoint(args.resume, map_location=device)
        if resume_checkpoint.get("stage") != "scm":
            raise ValueError("--resume requires an SCM-stage checkpoint.")
        config = config_from_payload(resume_checkpoint["config"])
    else:
        config = MAGRINConfig()
    config.scm.epochs = args.epochs
    config.scm.batch_size = args.batch_size
    config.scm.lr = args.lr

    train_dataset = MAGRINDataset(
        args.train_manifest,
        config.data,
        with_ct=False,
        with_pet=False,
        with_masks=False,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        generator=loader_generator,
    )

    valid_loader = None
    if args.valid_manifest:
        valid_dataset = MAGRINDataset(
            args.valid_manifest,
            config.data,
            with_ct=False,
            with_pet=False,
            with_masks=False,
        )
        validate_compatible_datasets(train_dataset, valid_dataset)
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            generator=loader_generator,
        )

    model = ClinicalSCM(config.scm).to(device)
    pyro.clear_param_store()
    if resume_checkpoint is not None:
        load_module_state(model, resume_checkpoint, "model")
    optimizer = pyro.optim.Adam({"lr": args.lr})
    if resume_checkpoint is not None:
        if "optimizer_state" not in resume_checkpoint:
            raise ValueError("Resume checkpoint has no optimizer_state.")
        optimizer_state = resume_checkpoint["optimizer_state"]
        for parameter_state in optimizer_state.values():
            for parameter_group in parameter_state.get("param_groups", []):
                parameter_group["lr"] = args.lr
        optimizer.set_state(optimizer_state)
    elbo = pyro.infer.Trace_ELBO()
    svi = pyro.infer.SVI(model.svi_model, model.guide_pass, optimizer, loss=elbo)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    best_valid = (
        float(resume_checkpoint.get("best_metric", float("inf")))
        if resume_checkpoint is not None
        else float("inf")
    )
    start_epoch = (
        int(resume_checkpoint.get("epoch", 0)) if resume_checkpoint is not None else 0
    )
    if resume_checkpoint is not None and "rng_state" in resume_checkpoint:
        restore_rng_state(resume_checkpoint["rng_state"], loader_generator)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        total = 0.0
        n = 0
        for batch in train_loader:
            batch = {
                k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()
            }
            obs = clinical_batch_to_dict(batch)
            loss = svi.step(**obs)
            if not math.isfinite(float(loss)):
                raise FloatingPointError("Non-finite SCM training loss.")
            total += float(loss)
            n += obs["sex"].shape[0]
        train_loss = total / max(n, 1)

        if valid_loader is not None:
            valid_loss = evaluate(svi, model, valid_loader, device)
            metric_str = f"train_nelbo={train_loss:.6f} valid_nelbo={valid_loss:.6f}"
        else:
            valid_loss = train_loss
            metric_str = f"train_nelbo={train_loss:.6f}"
        print(f"epoch={epoch + 1} {metric_str}")

        checkpoint = {
            "epoch": epoch + 1,
            "stage": "scm",
            "config": config_to_dict(config),
            "model_state": model.state_dict(),
            "scm_state": model.state_dict(),
            "optimizer_state": optimizer.get_state(),
            "best_metric": min(best_valid, valid_loss),
            "rng_state": capture_rng_state(loader_generator),
        }
        torch.save(checkpoint, save_dir / f"scm_epoch_{epoch + 1}.pt")
        torch.save(checkpoint, save_dir / "scm_latest.pt")
        if valid_loss < best_valid:
            best_valid = valid_loss
            checkpoint["best_metric"] = best_valid
            torch.save(checkpoint, save_dir / "scm_best.pt")


if __name__ == "__main__":
    main()
