# MARGIN

**PET-free mapping of active pelvic bone marrow from CT and blood tests**

MARGIN estimates pelvic active bone marrow (ABM) from planning CT, blood counts, age, and sex. It uses paired CT/PET data during training and predicts ABM from CT and clinical values at inference.

[Study overview](#study-overview) · [Quick start](#quick-start) · [Training](#training) · [Inference](#inference)

## Study overview

<p align="center">
  <img width="470" alt="MARGIN study framework" src="https://github.com/user-attachments/assets/7f96f75f-36be-4d4d-8dd7-337d9dae9f29" />
</p>

A CycleGAN generates pseudo-PET from CT. A conditional hierarchical VAE refines it using blood counts and demographics. The segmentation model combines CT with active marrow features to predict ABM. An optional clinical structural causal model (SCM) propagates interventions through a configured graph.

The study reported a mean regional Dice of **83.2%** on the development cohort and **73.5–81.0%** across four external cohorts.

| Cohort | Source | Studies | Cancer types |
| --- | --- | ---: | --- |
| DEV#1 | Sun Yat-sen University Cancer Center, YueXiu | 1,076 | NPC, CRC |
| EX#1 | Sun Yat-sen University Cancer Center, HuangPu | 540 | NPC |
| EX#2 | Jiangmen Central Hospital | 203 | NPC |
| EX#3 | Soft-tissue-Sarcoma (public) | 25 | STS |
| EX#4 | FDG-PET-CT-Lesions (public) | 734 | NSCLC, melanoma |

MARGIN is for research use. Counterfactual maps show model predictions under specified inputs. The model has yet to undergo prospective validation.

## Quick start

Python 3.10 or newer is recommended. The examples use your own data and training checkpoints.

```bash
git clone https://github.com/xinzhen-lab/MARGIN.git
cd MARGIN
python -m pip install -r requirements.txt
python scripts/view_case.py --help
```

### Prepare data

Place paired single-channel CT and PET PNGs and ABM masks in `dataset/ct_png/`, `dataset/pet_png/`, and `dataset/abm_mask_png/`. Name each file after its `sample_id`. In `dataset/clinical.xlsx`, use columns `sample_id`, `WBC`, `Hb`, `PLT`, `Age`, `Sex` (0 or 1), and `Split` (`train`, `valid`, or `test`). Keep all slices from the same patient in one split.

```bash
python scripts/prepare_manifest.py --excel dataset/clinical.xlsx --output-dir dataset/manifests \
  --ct-dir dataset/ct_png --pet-dir dataset/pet_png --abm-dir dataset/abm_mask_png
```

Keep the generated `clinical_stats.json` from the training split beside the manifests. Reuse it for new inference cohorts.

## Training

Run synthesis, HVAE refinement, and full ABM training in order. The clinical SCM trains separately and is only needed for graph-propagated interventions.

```bash
python scripts/train.py --stage synthesis --manifest dataset/manifests/train.jsonl \
  --valid-manifest dataset/manifests/valid.jsonl --save-dir runs/synthesis

python scripts/train.py --stage hvae --manifest dataset/manifests/train.jsonl \
  --valid-manifest dataset/manifests/valid.jsonl \
  --load-synthesis runs/synthesis/synthesis_best.pt --save-dir runs/hvae

python scripts/train.py --stage full --manifest dataset/manifests/train.jsonl \
  --valid-manifest dataset/manifests/valid.jsonl \
  --load-synthesis runs/synthesis/synthesis_best.pt --load-hvae runs/hvae/hvae_best.pt \
  --save-dir runs/full

# Optional clinical SCM
python scripts/train_scm.py --train-manifest dataset/manifests/train.jsonl \
  --valid-manifest dataset/manifests/valid.jsonl --save-dir runs/scm
```

Use `--resume` with the latest checkpoint to continue an interrupted run. See each script’s `--help` for options.

## Inference

Use a full-stage checkpoint, CT images, and clinical values in the same units and coding as training. An inference manifest can contain just these fields, one record per line:

```json
{"id":"CASE001","ct":"../ct_png/CASE001.png","clinical":{"wbc":6.5,"hb":130,"plt":250,"age":60,"sex":0}}
```

**Predict ABM for one case**

```bash
python scripts/view_case.py --mode abm --checkpoint runs/full/full_best.pt \
  --manifest dataset/manifests/test.jsonl --sample-id CASE001 --output-dir runs/abm_CASE001
```

**Predict ABM from paired CT/PET without measured clinical variables**

Train the clinical predictor on the development cohort using paired CT/PET, measured clinical values, and the full ABM model's training statistics. For PET-assisted inference, each manifest record needs `id`, `ct`, and `pet`.

```bash
python scripts/train_clinical_predictor.py --abm-checkpoint runs/full/full_best.pt \
  --train-manifest dataset/manifests/train.jsonl --valid-manifest dataset/manifests/valid.jsonl \
  --output runs/clinical_predictor/best.pt

python scripts/view_case.py --mode abm --checkpoint runs/full/full_best.pt \
  --manifest dataset/manifests/public_ct_pet.jsonl --sample-id CASE001 \
  --clinical-predictor-checkpoint runs/clinical_predictor/best.pt --output-dir runs/public_CASE001
```

**Compare with a 20% increase in WBC**

```bash
python scripts/infer_counterfactual.py --checkpoint runs/full/full_best.pt \
  --manifest dataset/manifests/test.jsonl --sample-id CASE001 \
  --wbc-scale 1.2 --output-dir runs/counterfactual_CASE001
```

The example holds the other clinical values fixed. Add `--use-scm --scm-checkpoint runs/scm/scm_best.pt` to propagate the change through the clinical graph. The script saves PET and ABM probability maps, tensors in `counterfactual.pt`, and the clinical values in `counterfactual_summary.json`.

## Data and license

The three hospital cohorts are subject to ethics and data-use restrictions. The Soft-tissue-Sarcoma and FDG-PET-CT-Lesions cohorts are public.

Code is available under the [BSD 3-Clause License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution.

For development, install `requirements-dev.txt` and run `python -m pytest -q`.
