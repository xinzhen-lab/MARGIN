import argparse
import math
from pathlib import Path
import random
import sys
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from margin import MAGRINConfig, MAGRINModel
from margin.checkpointing import (
    capture_rng_state,
    config_from_payload,
    config_to_dict,
    load_checkpoint,
    load_module_state,
    restore_rng_state,
)
from margin.data import MAGRINDataset, validate_compatible_datasets
from margin.training import ModelEMA, build_optimizers, run_train_step


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="Path to the JSONL manifest.")
    parser.add_argument(
        "--valid-manifest", default=None, help="Optional validation JSONL manifest."
    )
    parser.add_argument(
        "--stage",
        choices=["synthesis", "hvae", "causal", "full"],
        default="full",
        help="Training stage.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--save-dir", default="outputs")
    parser.add_argument("--load-synthesis", default=None)
    parser.add_argument("--load-hvae", default=None)
    parser.add_argument("--load-full", default=None)
    parser.add_argument("--resume", default=None)
    return parser.parse_args()


def _load_checkpoint_into(
    module,
    checkpoint_path: str,
    module_key: str,
    allowed_stages,
) -> None:
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    checkpoint_stage = checkpoint.get("stage")
    if checkpoint_stage not in set(allowed_stages):
        raise ValueError(
            f"Checkpoint {checkpoint_path} has stage {checkpoint_stage!r}; "
            f"expected one of {sorted(allowed_stages)}."
        )
    load_module_state(module, checkpoint, module_key)


def _validate_samples(dataset: MAGRINDataset, stage: str) -> None:
    required = ["ct"]
    if stage in {"synthesis", "hvae", "causal", "full"}:
        required.append("pet")
    if stage == "full":
        required.append("abm_mask")

    missing = []
    for sample in dataset.samples:
        missing_keys = [key for key in required if not sample.get(key)]
        if missing_keys:
            missing.append((sample["id"], missing_keys))
        if len(missing) >= 5:
            break
    if missing:
        details = "; ".join(
            f"{sample_id}: {','.join(keys)}" for sample_id, keys in missing
        )
        raise ValueError(
            f"Manifest is missing required paths for stage '{stage}': {details}"
        )


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _run_loader(
    model: MAGRINModel,
    loader: DataLoader,
    stage: str,
    device: torch.device,
    optimizers: Dict[str, torch.optim.Optimizer] | None,
    causal_ema: ModelEMA | None = None,
) -> Dict[str, float]:
    is_train = optimizers is not None
    model.train(is_train)
    running: Dict[str, float] = {}
    sample_count = 0

    for batch in loader:
        batch_size = int(batch["clinical"].shape[0])
        if is_train:
            metrics = run_train_step(model, batch, optimizers, stage, device)
            if causal_ema is not None:
                causal_ema.update(model.causal)
        else:
            batch = {
                key: value.to(device) if hasattr(value, "to") else value
                for key, value in batch.items()
            }
            if stage == "synthesis":
                with torch.no_grad():
                    out = model.synthesis_losses(batch["ct"], batch["pet"])
                metrics = {
                    "loss_g": float(out["loss_g"].detach().item()),
                    "loss_d": float(out["loss_d"].detach().item()),
                    "loss_cycle_ct": float(out["loss_cycle_ct"].detach().item()),
                    "loss_cycle_pet": float(out["loss_cycle_pet"].detach().item()),
                }
            elif stage in {"causal", "hvae"}:
                with torch.no_grad():
                    pseudo_pet = model.synthesis.translate_ct_to_pet(
                        batch["ct"]
                    ).detach()
                    causal_model = (
                        causal_ema.module if causal_ema is not None else model.causal
                    )
                    out = causal_model(
                        pseudo_pet,
                        batch["clinical"],
                        batch["pet"],
                    )
                metrics = {
                    "loss_total": float(out["loss_total"].detach().item()),
                    "loss_recon": float(out["loss_recon"].detach().item()),
                    "loss_kl": float(out["loss_kl"].detach().item()),
                }
            elif stage == "full":
                with torch.no_grad():
                    out = model.full_losses(
                        batch["ct"],
                        batch["pet"],
                        batch["clinical"],
                        batch["abm_mask"],
                    )
                    synthesis_out = model.synthesis_losses(
                        batch["ct"], batch["pet"], use_pool=False
                    )
                with torch.enable_grad():
                    critic_out = model.disentangler.critic_losses(
                        out["refined_pet"].detach(), batch["abm_mask"]
                    )
                metrics = {
                    "loss_generator_total": float(
                        out["loss_generator_total"].detach().item()
                    ),
                    "loss_d": float(synthesis_out["loss_d"].detach().item()),
                    "critic_loss": float(critic_out["critic_loss"].detach().item()),
                    "loss_recon": float(out["loss_recon"].detach().item()),
                    "loss_kl": float(out["loss_kl"].detach().item()),
                    "loss_seg": float(out["loss_seg"].detach().item()),
                    "loss_abm_aux": float(out["loss_abm_aux"].detach().item()),
                    "loss_ibm_reconstruction": float(
                        out["loss_ibm_reconstruction"].detach().item()
                    ),
                    "loss_contrast": float(out["loss_contrast"].detach().item()),
                }
            else:
                raise ValueError(f"Unsupported stage: {stage}")

        for key, value in metrics.items():
            if not math.isfinite(value):
                raise FloatingPointError(
                    f"Non-finite metric {key!r} encountered during stage {stage!r}."
                )
            running[key] = running.get(key, 0.0) + value * batch_size
        sample_count += batch_size

    return {key: value / max(sample_count, 1) for key, value in running.items()}


def main() -> None:
    args = parse_args()
    stage = "hvae" if args.stage == "causal" else args.stage
    preload_args = [args.load_synthesis, args.load_hvae, args.load_full]
    if args.resume and any(preload_args):
        raise ValueError("--resume cannot be combined with --load-* arguments.")
    if args.load_full and (args.load_synthesis or args.load_hvae):
        raise ValueError("--load-full cannot be combined with partial checkpoints.")
    if stage == "hvae" and not args.resume and not args.load_synthesis:
        raise ValueError("HVAE training requires --load-synthesis.")
    if (
        stage == "full"
        and not args.resume
        and not args.load_full
        and (not args.load_synthesis or not args.load_hvae)
    ):
        raise ValueError(
            "Full training requires both --load-synthesis and --load-hvae, "
            "or one --load-full checkpoint."
        )
    resume_checkpoint = None
    if args.resume:
        resume_checkpoint = load_checkpoint(args.resume, map_location="cpu")
        config = config_from_payload(resume_checkpoint["config"])
        if resume_checkpoint.get("stage") != stage:
            raise ValueError(
                f"Resume checkpoint stage is {resume_checkpoint.get('stage')}, "
                f"but requested stage is {stage}."
            )
    else:
        config = MAGRINConfig()

    if args.epochs is not None:
        config.optim.epochs = args.epochs
    if args.batch_size is not None:
        config.optim.batch_size = args.batch_size
    if args.lr is not None:
        if stage == "synthesis":
            config.optim.synthesis_lr = args.lr
        elif stage == "hvae":
            config.optim.hvae_lr = args.lr
        else:
            config.optim.full_lr = args.lr
    if args.num_workers is not None:
        config.optim.num_workers = args.num_workers
    if args.seed is not None:
        config.optim.seed = args.seed
    _seed_everything(config.optim.seed)
    loader_generator = torch.Generator().manual_seed(config.optim.seed)

    dataset = MAGRINDataset(
        args.manifest,
        config.data,
        with_ct=True,
        with_pet=True,
        with_masks=stage == "full",
    )
    _validate_samples(dataset, stage)
    loader = DataLoader(
        dataset,
        batch_size=config.optim.batch_size,
        shuffle=True,
        num_workers=config.optim.num_workers,
        worker_init_fn=_seed_worker,
        generator=loader_generator,
    )
    valid_loader = None
    if args.valid_manifest:
        valid_dataset = MAGRINDataset(
            args.valid_manifest,
            config.data,
            with_ct=True,
            with_pet=True,
            with_masks=stage == "full",
        )
        _validate_samples(valid_dataset, stage)
        validate_compatible_datasets(dataset, valid_dataset)
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=config.optim.batch_size,
            shuffle=False,
            num_workers=config.optim.num_workers,
            worker_init_fn=_seed_worker,
            generator=loader_generator,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MAGRINModel(config)
    if stage == "synthesis":
        model.synthesis.to(device)
    elif stage == "hvae":
        model.synthesis.to(device)
        model.causal.to(device)
    else:
        model.to(device)
    if resume_checkpoint is not None:
        if stage == "synthesis":
            load_module_state(model.synthesis, resume_checkpoint, "synthesis")
        elif stage == "hvae":
            load_module_state(model.synthesis, resume_checkpoint, "synthesis")
            causal_training_state = resume_checkpoint.get("causal_training_state")
            if causal_training_state is None:
                load_module_state(model.causal, resume_checkpoint, "causal")
            else:
                model.causal.load_state_dict(causal_training_state, strict=True)
        else:
            load_module_state(model, resume_checkpoint, "model")
    elif args.load_full:
        _load_checkpoint_into(model, args.load_full, "model", {"full"})
    if args.load_synthesis:
        _load_checkpoint_into(
            model.synthesis,
            args.load_synthesis,
            "synthesis",
            {"synthesis", "hvae", "full"},
        )
    if args.load_hvae:
        _load_checkpoint_into(model.causal, args.load_hvae, "causal", {"hvae", "full"})

    causal_ema = None
    if stage == "hvae":
        causal_ema = ModelEMA(model.causal, config.optim.hvae_ema_decay)
        if resume_checkpoint is not None and "causal_state" in resume_checkpoint:
            causal_ema.module.load_state_dict(
                resume_checkpoint["causal_state"], strict=True
            )

    optimizers = build_optimizers(model, config, stage)
    start_epoch = 0
    best_metric = float("inf")
    if resume_checkpoint is not None:
        optimizer_states = resume_checkpoint.get("optimizer_states")
        if optimizer_states is None:
            raise ValueError("Resume checkpoint has no optimizer_states.")
        for name, optimizer in optimizers.items():
            if name not in optimizer_states:
                raise ValueError(f"Resume checkpoint is missing optimizer: {name}")
            optimizer.load_state_dict(optimizer_states[name])
        if args.lr is not None:
            for optimizer in optimizers.values():
                for parameter_group in optimizer.param_groups:
                    parameter_group["lr"] = args.lr
        start_epoch = int(resume_checkpoint.get("epoch", 0))
        best_metric = float(resume_checkpoint.get("best_metric", float("inf")))
        if "rng_state" in resume_checkpoint:
            restore_rng_state(resume_checkpoint["rng_state"], loader_generator)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if stage in {"causal", "hvae"}:
        best_key = "loss_total"
    elif stage == "synthesis":
        best_key = "loss_g"
    else:
        best_key = "loss_seg"
    for epoch in range(start_epoch, config.optim.epochs):
        train_metrics = _run_loader(
            model,
            loader,
            stage,
            device,
            optimizers,
            causal_ema=causal_ema,
        )
        train_str = " ".join(
            f"train_{k}={v:.4f}" for k, v in sorted(train_metrics.items())
        )

        if valid_loader is not None:
            valid_metrics = _run_loader(
                model,
                valid_loader,
                stage,
                device,
                None,
                causal_ema=causal_ema,
            )
            valid_str = " ".join(
                f"valid_{k}={v:.4f}" for k, v in sorted(valid_metrics.items())
            )
            print(f"epoch={epoch + 1} stage={stage} {train_str} {valid_str}")
            current_metric = valid_metrics[best_key]
        else:
            valid_metrics = None
            print(f"epoch={epoch + 1} stage={stage} {train_str}")
            current_metric = train_metrics[best_key]

        checkpoint = {
            "epoch": epoch + 1,
            "stage": stage,
            "config": config_to_dict(config),
            "optimizer_states": {
                name: optimizer.state_dict() for name, optimizer in optimizers.items()
            },
            "best_metric": min(best_metric, current_metric),
            "train_metrics": train_metrics,
            "valid_metrics": valid_metrics,
            "rng_state": capture_rng_state(loader_generator),
        }
        checkpoint["synthesis_state"] = model.synthesis.state_dict()
        if stage in {"hvae", "full"}:
            checkpoint["causal_state"] = (
                causal_ema.module.state_dict()
                if causal_ema is not None
                else model.causal.state_dict()
            )
        if stage == "hvae":
            checkpoint["causal_training_state"] = model.causal.state_dict()
        if stage == "full":
            checkpoint["model_state"] = model.state_dict()
            checkpoint["disentanglement_state"] = model.disentangler.state_dict()
        epoch_path = save_dir / f"{stage}_epoch_{epoch + 1}.pt"
        latest_path = save_dir / f"{stage}_latest.pt"
        best_path = save_dir / f"{stage}_best.pt"
        torch.save(checkpoint, epoch_path)
        torch.save(checkpoint, latest_path)
        if current_metric < best_metric:
            best_metric = current_metric
            checkpoint["best_metric"] = best_metric
            torch.save(checkpoint, best_path)


if __name__ == "__main__":
    main()
