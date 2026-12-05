import argparse
import json
from pathlib import Path
import sys
from typing import Dict

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from margin import MAGRINModel
from margin.checkpointing import (
    config_from_payload,
    load_checkpoint,
    load_module_state,
)
from margin.data.datasets import MAGRINDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--scm-checkpoint", default=None)
    parser.add_argument("--use-scm", action="store_true")
    parser.add_argument("--wbc-scale", type=float, default=1.0)
    parser.add_argument("--hb-scale", type=float, default=1.0)
    parser.add_argument("--plt-scale", type=float, default=1.0)
    parser.add_argument("--wbc-value", type=float, default=None)
    parser.add_argument("--hb-value", type=float, default=None)
    parser.add_argument("--plt-value", type=float, default=None)
    parser.add_argument("--age-value", type=float, default=None)
    parser.add_argument("--sex-value", type=float, default=None)
    parser.add_argument("--output-dir", default="counterfactual_output")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def _resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def _load_checkpoint_into(
    module, checkpoint_path: str, module_key: str, device: torch.device
) -> None:
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    if module_key == "scm" and checkpoint.get("stage") != "scm":
        raise ValueError(f"Checkpoint {checkpoint_path} is not an SCM checkpoint.")
    if module_key == "scm":
        import pyro

        pyro.clear_param_store()
    load_module_state(module, checkpoint, module_key)


def _apply_raw_intervention(
    raw_clinical: torch.Tensor,
    order: Dict[str, int],
    args: argparse.Namespace,
) -> torch.Tensor:
    cf = raw_clinical.clone()
    for key, scale in {
        "wbc": args.wbc_scale,
        "hb": args.hb_scale,
        "plt": args.plt_scale,
    }.items():
        cf[:, order[key]] = cf[:, order[key]] * scale
    overrides = {
        "wbc": args.wbc_value,
        "hb": args.hb_value,
        "plt": args.plt_value,
        "age": args.age_value,
        "sex": args.sex_value,
    }
    for key, value in overrides.items():
        if value is not None:
            cf[:, order[key]] = float(value)
    if not torch.isfinite(cf).all():
        raise ValueError("Counterfactual clinical values must all be finite.")
    for key in ("wbc", "hb", "plt", "age"):
        if torch.any(cf[:, order[key]] < 0):
            raise ValueError(f"Counterfactual {key} must be non-negative.")
    if torch.any((cf[:, order["sex"]] != 0) & (cf[:, order["sex"]] != 1)):
        raise ValueError("Counterfactual sex must be encoded as 0 or 1.")
    return cf


def _normalize_clinical(
    raw_clinical: torch.Tensor, order_names, stats_payload
) -> torch.Tensor:
    normalized = raw_clinical.clone()
    binary = set(stats_payload.get("binary_clinical", []))
    stats = stats_payload.get("stats", {})
    for idx, name in enumerate(order_names):
        if name in binary:
            normalized[:, idx] = raw_clinical[:, idx]
        else:
            mean = stats[name]["mean"]
            std = stats[name]["std"] if stats[name]["std"] not in (0, 0.0) else 1.0
            normalized[:, idx] = (raw_clinical[:, idx] - mean) / std
    return normalized


def _denormalize_clinical(
    normalized_clinical: torch.Tensor, order_names, stats_payload
) -> torch.Tensor:
    raw = normalized_clinical.clone()
    binary = set(stats_payload.get("binary_clinical", []))
    stats = stats_payload.get("stats", {})
    for idx, name in enumerate(order_names):
        if name in binary:
            raw[:, idx] = normalized_clinical[:, idx]
        else:
            mean = stats[name]["mean"]
            std = stats[name]["std"] if stats[name]["std"] not in (0, 0.0) else 1.0
            raw[:, idx] = normalized_clinical[:, idx] * std + mean
    return raw


def _save_tensor_png(
    tensor: torch.Tensor, path: Path, unit_interval: bool = False
) -> None:
    x = tensor.detach().cpu()
    if x.ndim == 3:
        x = x.squeeze(0)
    if unit_interval:
        x = x.clamp(0, 1) * 255.0
    else:
        x = ((x + 1.0) / 2.0).clamp(0, 1) * 255.0
    Image.fromarray(x.numpy().astype("uint8")).save(path)


def main() -> None:
    args = parse_args()
    device = _resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, map_location=device)
    if checkpoint.get("stage") != "full":
        raise ValueError("Counterfactual inference requires a full-stage checkpoint.")
    config = config_from_payload(checkpoint["config"])
    seed = config.optim.seed if args.seed is None else args.seed
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = MAGRINModel(config).to(device)
    load_module_state(model, checkpoint, "model")
    model.eval()

    dataset = MAGRINDataset(
        args.manifest,
        config.data,
        with_pet=False,
        with_masks=False,
    )
    target_sample = None
    for sample in dataset:
        if sample["sample_id"] == args.sample_id:
            target_sample = sample
            break
    if target_sample is None:
        raise ValueError(f"Sample id not found: {args.sample_id}")

    ct = target_sample["ct"].unsqueeze(0).to(device)
    clinical = target_sample["clinical"].unsqueeze(0).to(device)
    clinical_raw = target_sample["clinical_raw"].unsqueeze(0).to(device)
    order_names = list(config.data.clinical_order)
    order = {name: idx for idx, name in enumerate(order_names)}

    if args.use_scm:
        if not args.scm_checkpoint:
            raise ValueError("--use-scm requires --scm-checkpoint")
        from margin.models.scm import ClinicalSCM

        scm = ClinicalSCM(config.scm).to(device)
        _load_checkpoint_into(scm, args.scm_checkpoint, "scm", device)
        scm.eval()
        obs = {name: clinical[:, idx : idx + 1] for idx, name in enumerate(order_names)}
        raw_cf = _apply_raw_intervention(clinical_raw, order, args)
        cf_norm = _normalize_clinical(raw_cf, order_names, dataset.clinical_stats)
        intervention = {}
        for idx, name in enumerate(order_names):
            if not torch.allclose(cf_norm[:, idx], clinical[:, idx]):
                intervention[name] = cf_norm[:, idx : idx + 1]
        cf_dict = scm.counterfactual(
            obs=obs, intervention=intervention, num_particles=1
        )
        cf_clinical = torch.cat([cf_dict[name] for name in order_names], dim=1)
        cf_clinical_raw = _denormalize_clinical(
            cf_clinical, order_names, dataset.clinical_stats
        )
    else:
        cf_clinical_raw = _apply_raw_intervention(clinical_raw, order, args)
        if torch.equal(cf_clinical_raw, clinical_raw):
            cf_clinical = clinical.clone()
        else:
            cf_clinical = _normalize_clinical(
                cf_clinical_raw, order_names, dataset.clinical_stats
            )

    cf_out = model.predict_counterfactual_abm(ct, clinical, cf_clinical)
    pseudo_pet = cf_out["pseudo_pet"]
    refined_pet = cf_out["refined_pet"]
    factual_abm = cf_out["factual_abm_logits"]
    cf_pet = cf_out["counterfactual_pet"]
    cf_logits = cf_out["counterfactual_abm_logits"]

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_tensor_png(ct.squeeze(0), output_dir / f"{args.sample_id}_ct.png")
    _save_tensor_png(
        pseudo_pet.squeeze(0), output_dir / f"{args.sample_id}_pseudo_pet.png"
    )
    _save_tensor_png(
        refined_pet.squeeze(0), output_dir / f"{args.sample_id}_refined_pet.png"
    )
    _save_tensor_png(
        factual_abm.sigmoid().squeeze(0),
        output_dir / f"{args.sample_id}_factual_abm_prob.png",
        unit_interval=True,
    )
    _save_tensor_png(
        cf_pet.squeeze(0), output_dir / f"{args.sample_id}_counterfactual_pet.png"
    )
    _save_tensor_png(
        cf_logits.sigmoid().squeeze(0),
        output_dir / f"{args.sample_id}_counterfactual_abm_prob.png",
        unit_interval=True,
    )

    payload = {
        "sample_id": args.sample_id,
        "clinical": clinical.squeeze(0).detach().cpu(),
        "clinical_raw": clinical_raw.squeeze(0).detach().cpu(),
        "counterfactual_clinical": cf_clinical.squeeze(0).detach().cpu(),
        "counterfactual_clinical_raw": cf_clinical_raw.squeeze(0).detach().cpu(),
        "pseudo_pet": pseudo_pet.squeeze(0).detach().cpu(),
        "refined_pet": refined_pet.squeeze(0).detach().cpu(),
        "factual_abm_logits": factual_abm.squeeze(0).detach().cpu(),
        "counterfactual_pet": cf_pet.squeeze(0).detach().cpu(),
        "counterfactual_abm_logits": cf_logits.squeeze(0).detach().cpu(),
    }
    torch.save(payload, output_dir / "counterfactual.pt")
    with (output_dir / "counterfactual_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                "sample_id": args.sample_id,
                "used_scm": args.use_scm,
                "clinical_order": order_names,
                "factual_raw": clinical_raw.squeeze(0).tolist(),
                "counterfactual_raw": cf_clinical_raw.squeeze(0).tolist(),
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    print(json.dumps({"output_dir": str(output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
