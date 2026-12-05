# MARGIN — PET-free Mapping of Active Pelvic Bone Marrow from CT and Blood Tests

MARGIN (Marrow Active Region Generative Identification Network) estimates pelvic active bone marrow (ABM) from planning CT, routine blood counts, age, and sex. The `margin` Python package uses paired CT/PET data during training. Inference uses CT and clinical variables. Counterfactual PET and ABM maps are model predictions for research use. They do not measure marrow function or establish treatment effects.

The model contains four components:

1. A CycleGAN with ResNet generators and PatchGAN discriminators maps CT to pseudo-PET.
2. A UKBB-192 hierarchical VAE (HVAE) refines pseudo-PET using `pa_x = [WBC, Hb, PLT, Age, Sex]`.
3. An ABM disentanglement module separates ABM-sensitive and inactive-marrow features and predicts the ABM mask.
4. An optional clinical structural causal model (SCM) propagates interventions through the configured clinical graph.

Counterfactual generation abducts the factual hierarchical latents and pixel-level residual once, then decodes factual and counterfactual PET with the same exogenous information and different `pa_x` values.

## Study overview

The study developed MARGIN on one cohort and evaluated it on four external cohorts.

| Cohort | Source | Studies | Cancer types |
| --- | --- | ---: | --- |
| DEV#1 | Sun Yat-sen University Cancer Center, YueXiu campus | 1,076 | NPC, CRC |
| EX#1 | Sun Yat-sen University Cancer Center, HuangPu campus | 540 | NPC |
| EX#2 | Jiangmen Central Hospital | 203 | NPC |
| EX#3 | Soft-tissue-Sarcoma (public) | 25 | STS |
| EX#4 | FDG-PET-CT-Lesions (public) | 734 | NSCLC, melanoma |

The study reported a mean regional Dice of 83.2% on DEV#1 and 73.5–81.0% across the external cohorts.

<img width="539" height="684" alt="MARGIN study framework" src="https://github.com/user-attachments/assets/7f96f75f-36be-4d4d-8dd7-337d9dae9f29" />

**Figure 1. MARGIN study framework.** (a) Planning CT, blood counts and demographics support PET-free ABM mapping at inference. (b) CycleGAN learns CT-to-PET and PET-to-CT mappings. (c) A conditional HVAE refines pseudo-PET and generates counterfactual PET by changing clinical inputs while reusing the inferred patient-specific representation. (d) The clinical structural causal model can propagate interventions along the configured graph. (e) Feature disentanglement uses full and ABM-suppressed refined PET to learn active and inactive marrow representations. (f) Changes to WBC, PLT or Hb produce model-predicted differences in ABM maps.

The model is intended for research use and has yet to undergo prospective validation.

## Installation

Python 3.10 or newer is recommended. Run the commands below from the repository root.

```bash
git clone https://github.com/xinzhen-lab/MARGIN.git
cd MARGIN
pip install -r requirements.txt
```

For development and tests:

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check .
```

## Data

The default dataset layout is:

```text
dataset/
  ct_png/
    CASE001.png
  pet_png/
    CASE001.png
  abm_mask_png/
    CASE001.png
  clinical.xlsx
```

The Excel workbook uses these columns:

| Column | Description |
| --- | --- |
| `sample_id` | Unique image/sample identifier |
| `WBC` | White blood cell count |
| `Hb` | Hemoglobin |
| `PLT` | Platelet count |
| `Age` | Age |
| `Sex` | Binary numeric value, `0` or `1` |
| `Split` | Optional `train`, `valid`, or `test` assignment |

CT and PET inputs must be single-channel PNG files with values in `[0, 255]`. ABM masks may use any zero/background and positive/foreground integer scale. Images are resized to `192 x 192`; masks use nearest-neighbor resizing. All slices from one patient must remain in the same data split.

For datasets with multiple slices per patient, assign `Split` at the patient level in the workbook. When `Split` is absent, the preparation script randomly partitions individual samples using `--valid-ratio` and `--test-ratio` (both default to `0.15`) and `--seed` (default `7`).

## Manifest Preparation

```bash
python scripts/prepare_manifest.py --excel dataset/clinical.xlsx --output-dir dataset/manifests --ct-dir dataset/ct_png --pet-dir dataset/pet_png --abm-dir dataset/abm_mask_png
```

This creates `train.jsonl`, `valid.jsonl`, `test.jsonl`, and `clinical_stats.json`. The statistics file is calculated from the training split and must remain in the same directory as all three manifests.

If paths are stored in Excel, pass `--ct-col`, `--pet-col`, and `--abm-col`. Relative path values are resolved from the workbook directory unless the corresponding image directory is supplied. Custom column names can be supplied with the corresponding `--*-col` arguments.

## Training

Train synthesis, then HVAE refinement, then the full ABM model. The optional clinical SCM trains separately. Each stage writes `*_epoch_N.pt`, `*_latest.pt`, and `*_best.pt` checkpoints.

### 1. CT-to-PET synthesis

```bash
python scripts/train.py --stage synthesis --manifest dataset/manifests/train.jsonl --valid-manifest dataset/manifests/valid.jsonl --epochs 100 --batch-size 8 --save-dir runs/synthesis
```

### 2. HVAE refinement

HVAE training requires the trained synthesis checkpoint.
Validation and the exported `causal_state` use an exponential moving average of the HVAE parameters; raw training parameters and EMA parameters are both retained for exact resume behavior.

```bash
python scripts/train.py --stage hvae --manifest dataset/manifests/train.jsonl --valid-manifest dataset/manifests/valid.jsonl --load-synthesis runs/synthesis/synthesis_best.pt --epochs 100 --batch-size 8 --save-dir runs/hvae
```

### 3. Clinical SCM (optional)

The SCM is required only for graph-propagated interventions. Direct single-variable interventions do not require it.

```bash
python scripts/train_scm.py --train-manifest dataset/manifests/train.jsonl --valid-manifest dataset/manifests/valid.jsonl --epochs 200 --batch-size 32 --save-dir runs/scm
```

### 4. Full ABM model

Full training requires both synthesis and HVAE checkpoints.

```bash
python scripts/train.py --stage full --manifest dataset/manifests/train.jsonl --valid-manifest dataset/manifests/valid.jsonl --load-synthesis runs/synthesis/synthesis_best.pt --load-hvae runs/hvae/hvae_best.pt --epochs 100 --batch-size 8 --save-dir runs/full
```

The disentanglement stage uses full refined PET as the positive input and `refined_pet * (1 - abm_mask)` as the ABM-suppressed input. The ABM branch has auxiliary mask supervision; the inactive-marrow branch is constrained by spatial Wasserstein alignment and ABM-suppressed image reconstruction. The final segmentation decoder receives CT and ABM features only.

Resume any interrupted stage with its latest checkpoint. `--epochs` is the total target epoch count.

```bash
python scripts/train.py --stage full --manifest dataset/manifests/train.jsonl --valid-manifest dataset/manifests/valid.jsonl --resume runs/full/full_latest.pt --epochs 100 --save-dir runs/full
python scripts/train_scm.py --train-manifest dataset/manifests/train.jsonl --valid-manifest dataset/manifests/valid.jsonl --resume runs/scm/scm_latest.pt --epochs 200 --save-dir runs/scm
```

## Inference

A full-stage checkpoint is required for ABM and counterfactual output. Factual inference needs CT and clinical values; PET and ABM masks are not required.

### Direct intervention

Direct intervention changes the selected raw clinical value while keeping all other parent values fixed. Values are normalized with `clinical_stats.json` before HVAE decoding.

```bash
python scripts/infer_counterfactual.py --checkpoint runs/full/full_best.pt --manifest dataset/manifests/test.jsonl --sample-id CASE001 --wbc-scale 1.2 --output-dir runs/counterfactual_CASE001
```

Absolute values can be set with `--wbc-value`, `--hb-value`, `--plt-value`, `--age-value`, and `--sex-value`. Multiplicative changes are available through `--wbc-scale`, `--hb-scale`, and `--plt-scale`.

### SCM intervention

```bash
python scripts/infer_counterfactual.py --checkpoint runs/full/full_best.pt --manifest dataset/manifests/test.jsonl --sample-id CASE001 --use-scm --scm-checkpoint runs/scm/scm_best.pt --wbc-scale 1.2 --output-dir runs/counterfactual_CASE001_scm
```

SCM mode applies the intervention through the graph defined in `ClinicalSCM`; direct intervention is the default.

The inference command saves the input CT, pseudo-PET, factual refined PET, counterfactual PET, and both ABM probability maps as PNGs. It also writes `counterfactual.pt` with the output tensors and `counterfactual_summary.json` with the factual and counterfactual clinical values. Use `--device auto`, `--device cpu`, or `--device cuda` to select the device, and `--seed` to override the seed stored in the checkpoint configuration.

## Case Viewer

```bash
python scripts/view_case.py --checkpoint runs/full/full_best.pt --manifest dataset/manifests/test.jsonl --sample-id CASE001 --mode all --output-dir runs/view_CASE001
```

Available modes are:

- `synthesis`: CT and pseudo-PET only; accepts synthesis, HVAE, or full checkpoints.
- `abm`: pseudo-PET, refined PET, and factual ABM probability.
- `counterfactual`: factual and counterfactual PET/ABM outputs.
- `all`: all available outputs.

Use `--device auto`, `--device cpu`, or `--device cuda` to select the inference device.

## License

MARGIN is released under the [BSD 3-Clause License](LICENSE). Attribution for third-party code appears in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Data availability

Patient data from DEV#1, EX#1 and EX#2 are subject to ethics restrictions. De-identified data may be made available to qualified researchers on reasonable request to the corresponding authors, subject to ethics approval and a data use agreement. EX#3 (Soft-tissue-Sarcoma) and EX#4 (FDG-PET-CT-Lesions) are public datasets.
