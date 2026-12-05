import argparse
import json
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from infer_counterfactual import (
    _apply_raw_intervention,
    _denormalize_clinical,
    _load_checkpoint_into,
    _normalize_clinical,
    _resolve_device,
    _save_tensor_png,
)
from margin import MAGRINModel
from margin.checkpointing import config_from_payload, load_checkpoint, load_module_state
from margin.data.datasets import MAGRINDataset
from margin.models.synthesis import CycleSynthesisModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument(
        "--mode",
        choices=["synthesis", "abm", "counterfactual", "all"],
        default="all",
    )
    parser.add_argument("--scm-checkpoint", default=None)
    parser.add_argument("--use-scm", action="store_true")
    parser.add_argument(
        "--clinical-predictor-checkpoint",
        help="With --mode abm, estimate missing clinical conditions from paired CT and PET.",
    )
    parser.add_argument("--wbc-scale", type=float, default=1.0)
    parser.add_argument("--hb-scale", type=float, default=1.0)
    parser.add_argument("--plt-scale", type=float, default=1.0)
    parser.add_argument("--wbc-value", type=float, default=None)
    parser.add_argument("--hb-value", type=float, default=None)
    parser.add_argument("--plt-value", type=float, default=None)
    parser.add_argument("--age-value", type=float, default=None)
    parser.add_argument("--sex-value", type=float, default=None)
    parser.add_argument("--output-dir", default="view_case_output")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.clinical_predictor_checkpoint and args.mode != "abm":
        raise ValueError("--clinical-predictor-checkpoint requires --mode abm.")
    if args.use_scm and args.mode not in {"counterfactual", "all"}:
        raise ValueError("--use-scm is only valid for counterfactual or all mode.")
    device = _resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, map_location=device)
    checkpoint_stage = checkpoint.get("stage")
    if args.mode == "synthesis":
        allowed_stages = {"synthesis", "hvae", "full"}
    else:
        allowed_stages = {"full"}
    if checkpoint_stage not in allowed_stages:
        raise ValueError(
            f"View mode {args.mode!r} requires checkpoint stage "
            f"{sorted(allowed_stages)}, got {checkpoint_stage!r}."
        )
    config = config_from_payload(checkpoint["config"])
    abm_clinical_stats = checkpoint.get("clinical_stats")
    seed = config.optim.seed if args.seed is None else args.seed
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if args.mode == "synthesis":
        model = CycleSynthesisModel(config.synthesis).to(device)
        load_module_state(model, checkpoint, "synthesis")
    else:
        model = MAGRINModel(config).to(device)
        load_module_state(model, checkpoint, "model")
    model.eval()

    impute_clinical = args.clinical_predictor_checkpoint is not None
    dataset = MAGRINDataset(
        args.manifest,
        config.data,
        with_pet=impute_clinical,
        with_masks=False,
        with_clinical=not impute_clinical,
    )
    target_sample = dataset.get_by_id(args.sample_id)

    ct = target_sample["ct"].unsqueeze(0).to(device)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cf_out = None
    estimated_conditions = None
    if args.mode in {"counterfactual", "all"}:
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
            obs = {
                name: clinical[:, idx : idx + 1] for idx, name in enumerate(order_names)
            }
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
        else:
            raw_cf = _apply_raw_intervention(clinical_raw, order, args)
            if torch.equal(raw_cf, clinical_raw):
                cf_clinical = clinical.clone()
            else:
                cf_clinical = _normalize_clinical(
                    raw_cf, order_names, dataset.clinical_stats
                )

        cf_out = model.predict_counterfactual_abm(ct, clinical, cf_clinical)

        factual = {
            "pseudo_pet": cf_out["pseudo_pet"],
            "refined_pet": cf_out["refined_pet"],
            "abm_logits": cf_out["factual_abm_logits"],
        }
    elif args.mode == "synthesis":
        with torch.no_grad():
            factual = {"pseudo_pet": model.translate_ct_to_pet(ct)}
    else:
        if impute_clinical:
            from margin.models.clinical_predictor import ImageClinicalPredictor

            predictor_checkpoint = load_checkpoint(args.clinical_predictor_checkpoint)
            if predictor_checkpoint.get("stage") != "clinical_predictor":
                raise ValueError("Expected a clinical predictor checkpoint.")
            predictor_config = config_from_payload(predictor_checkpoint["config"])
            if predictor_config.data != config.data:
                raise ValueError("Predictor and ABM checkpoints use different data configurations.")
            stats = predictor_checkpoint["clinical_stats"]
            if abm_clinical_stats is not None and stats != abm_clinical_stats:
                raise ValueError("Predictor and ABM checkpoints use different clinical statistics.")
            predictor = ImageClinicalPredictor(config.data).to(device).eval()
            load_module_state(predictor, predictor_checkpoint, "model")
            clinical = predictor.estimate(ct, target_sample["pet"].unsqueeze(0).to(device))
            order_names = list(config.data.clinical_order)
            if not torch.isfinite(clinical).all():
                raise ValueError("The clinical predictor produced non-finite conditions.")
            clinical_raw = _denormalize_clinical(clinical, order_names, stats)
            estimated_conditions = {
                "sample_id": args.sample_id,
                "clinical_source": "ct_pet_predictor",
                "clinical_predictor_checkpoint": args.clinical_predictor_checkpoint,
                "seed": seed,
                "clinical_model_inputs": dict(zip(order_names, clinical[0].tolist())),
                "estimated_clinical_values": dict(zip(order_names, clinical_raw[0].tolist())),
            }
        else:
            clinical = target_sample["clinical"].unsqueeze(0).to(device)
        factual = model.predict_abm(ct, clinical)

    _save_tensor_png(ct.squeeze(0), output_dir / f"{args.sample_id}_ct.png")

    _save_tensor_png(
        factual["pseudo_pet"].squeeze(0),
        output_dir / f"{args.sample_id}_pseudo_pet.png",
    )
    if args.mode in {"abm", "all", "counterfactual"}:
        _save_tensor_png(
            factual["refined_pet"].squeeze(0),
            output_dir / f"{args.sample_id}_refined_pet.png",
        )
        suffix = "imputed" if estimated_conditions is not None else "factual"
        _save_tensor_png(
            factual["abm_logits"].sigmoid().squeeze(0),
            output_dir / f"{args.sample_id}_{suffix}_abm_prob.png",
            unit_interval=True,
        )

    if estimated_conditions is not None:
        summary_path = output_dir / f"{args.sample_id}_estimated_conditions.json"
        summary_path.write_text(json.dumps(estimated_conditions, indent=2), encoding="utf-8")

    if cf_out is not None:
        _save_tensor_png(
            cf_out["counterfactual_pet"].squeeze(0),
            output_dir / f"{args.sample_id}_counterfactual_pet.png",
        )
        _save_tensor_png(
            cf_out["counterfactual_abm_logits"].sigmoid().squeeze(0),
            output_dir / f"{args.sample_id}_counterfactual_abm_prob.png",
            unit_interval=True,
        )

    print(output_dir)


if __name__ == "__main__":
    main()
