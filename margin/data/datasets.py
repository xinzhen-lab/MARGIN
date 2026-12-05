import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from margin.config import DataConfig

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _load_array(path: Path) -> Tensor:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
        tensor = torch.from_numpy(arr)
    elif suffix == ".pt":
        try:
            tensor = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            tensor = torch.load(path, map_location="cpu")
    elif suffix in IMAGE_SUFFIXES:
        with Image.open(path) as image:
            tensor = torch.from_numpy(np.array(image))
    else:
        raise ValueError(f"Unsupported file type: {path}")

    if not isinstance(tensor, Tensor):
        raise TypeError(f"Expected a tensor in {path}, got {type(tensor).__name__}.")
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim == 3 and tensor.shape[0] not in (1, 3):
        tensor = tensor.permute(2, 0, 1)
    return tensor.float()


def _resize(image: Tensor, size: int, mode: str) -> Tensor:
    image = image.unsqueeze(0)
    kwargs = {}
    if mode in {"linear", "bilinear", "bicubic", "trilinear"}:
        kwargs["align_corners"] = False
    image = F.interpolate(image, size=(size, size), mode=mode, **kwargs)
    return image.squeeze(0)


def _scale_to_unit(x: Tensor, min_value: float, max_value: float) -> Tensor:
    x = x.clamp(min=min_value, max=max_value)
    x = (x - min_value) / (max_value - min_value)
    return x * 2.0 - 1.0


def _normalize_png_tensor(x: Tensor) -> Tensor:
    if x.min() < 0.0 or x.max() > 255.0:
        raise ValueError("png_255 input values must be within [0, 255].")
    x = x / 255.0
    return x * 2.0 - 1.0


class MAGRINDataset(Dataset):
    def __init__(
        self,
        manifest_path: str,
        data_config: DataConfig,
        with_ct: bool = True,
        with_pet: bool = True,
        with_masks: bool = True,
        *,
        with_clinical: bool = True,
    ):
        self.manifest_path = Path(manifest_path)
        self.root = self.manifest_path.parent
        self.data_config = data_config
        if data_config.image_size <= 0:
            raise ValueError("image_size must be positive.")
        if data_config.image_channels <= 0:
            raise ValueError("image_channels must be positive.")
        if data_config.image_normalization not in {"png_255", "modality_clip"}:
            raise ValueError(
                "image_normalization must be 'png_255' or 'modality_clip'."
            )
        if data_config.ct_clip[0] >= data_config.ct_clip[1]:
            raise ValueError("ct_clip must have increasing bounds.")
        if data_config.pet_clip[0] >= data_config.pet_clip[1]:
            raise ValueError("pet_clip must have increasing bounds.")
        self.with_ct = with_ct
        self.with_pet = with_pet
        self.with_masks = with_masks
        self.with_clinical = with_clinical
        self.samples = self._load_manifest()
        if not self.samples:
            raise ValueError(f"Manifest contains no samples: {self.manifest_path}")
        self._validate_manifest_samples()
        self.clinical_stats = self._load_clinical_stats() if with_clinical else {}

    def _load_manifest(self) -> List[Dict[str, Any]]:
        samples: List[Dict[str, Any]] = []
        with self.manifest_path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if line:
                    try:
                        sample = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(
                            f"Invalid JSON in {self.manifest_path}:{line_number}: {error.msg}"
                        ) from error
                    if not isinstance(sample, dict):
                        raise ValueError(
                            f"Expected a JSON object in {self.manifest_path}:{line_number}."
                        )
                    samples.append(sample)
        return samples

    def _load_clinical_stats(self) -> Dict[str, Any]:
        stats_path = self.root / "clinical_stats.json"
        if not stats_path.exists():
            raise FileNotFoundError(
                f"Missing clinical normalization file: {stats_path}. "
                "Build manifests with scripts/prepare_manifest.py."
            )
        payload = json.loads(stats_path.read_text(encoding="utf-8-sig"))
        if payload.get("clinical_order") != list(self.data_config.clinical_order):
            raise ValueError(
                "clinical_stats.json clinical_order does not match the model configuration."
            )
        binary_vars = set(payload.get("binary_clinical", []))
        if binary_vars != set(self.data_config.binary_clinical):
            raise ValueError(
                "clinical_stats.json binary_clinical does not match the model configuration."
            )
        missing_stats = [
            name
            for name in self.data_config.clinical_order
            if name not in binary_vars and name not in payload.get("stats", {})
        ]
        if missing_stats:
            raise ValueError(
                f"clinical_stats.json is missing statistics for: {missing_stats}"
            )
        invalid_stats = []
        for name in self.data_config.clinical_order:
            if name in binary_vars:
                continue
            stat = payload["stats"][name]
            mean = float(stat["mean"])
            std = float(stat["std"])
            if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
                invalid_stats.append(name)
        if invalid_stats:
            raise ValueError(
                f"clinical_stats.json has invalid statistics for: {invalid_stats}"
            )
        return payload

    def _validate_manifest_samples(self) -> None:
        seen_ids = set()
        required_paths = []
        if self.with_ct:
            required_paths.append("ct")
        if self.with_pet:
            required_paths.append("pet")
        if self.with_masks:
            required_paths.append("abm_mask")

        for sample in self.samples:
            raw_id = sample.get("id")
            sample_id = str(raw_id).strip() if raw_id is not None else ""
            if not sample_id:
                raise ValueError("Every manifest record must have a non-empty id.")
            if sample_id in seen_ids:
                raise ValueError(f"Duplicate sample id in manifest: {sample_id}")
            seen_ids.add(sample_id)
            sample["id"] = sample_id

            if self.with_clinical:
                clinical = sample.get("clinical")
                if not isinstance(clinical, dict):
                    raise ValueError(f"Sample {sample_id} is missing clinical data.")
                missing_clinical = [
                    name for name in self.data_config.clinical_order if name not in clinical
                ]
                if missing_clinical:
                    raise ValueError(
                        f"Sample {sample_id} is missing clinical values: {missing_clinical}"
                    )
                try:
                    clinical_values = {
                        name: float(clinical[name])
                        for name in self.data_config.clinical_order
                    }
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Sample {sample_id} has non-numeric clinical values."
                    ) from error
                if not all(math.isfinite(value) for value in clinical_values.values()):
                    raise ValueError(
                        f"Sample {sample_id} has non-finite clinical values."
                    )
                if clinical_values.get("sex") not in {0.0, 1.0}:
                    raise ValueError(
                        f"Sample {sample_id} sex must be encoded as 0 or 1."
                    )

            for key in required_paths:
                raw_path = sample.get(key)
                if not raw_path:
                    raise ValueError(f"Sample {sample_id} is missing {key}.")
                path = self._resolve(str(raw_path))
                if not path.is_file():
                    raise FileNotFoundError(
                        f"Sample {sample_id} {key} file does not exist: {path}"
                    )

    def __len__(self) -> int:
        return len(self.samples)

    def get_by_id(self, sample_id: str) -> Dict[str, Any]:
        for index, sample in enumerate(self.samples):
            if sample["id"] == sample_id:
                return self[index]
        raise ValueError(f"Sample id not found: {sample_id}")

    def _resolve(self, raw_path: str) -> Path:
        path = Path(raw_path)
        return path if path.is_absolute() else self.root / path

    def _normalize_image(self, image: Tensor, kind: str) -> Tensor:
        if self.data_config.image_normalization == "png_255":
            return _normalize_png_tensor(image)
        if kind == "ct":
            return _scale_to_unit(image, *self.data_config.ct_clip)
        if kind == "pet":
            return _scale_to_unit(image, *self.data_config.pet_clip)
        return image

    def _validate_image(self, image: Tensor, path: Path) -> None:
        if image.ndim != 3:
            raise ValueError(
                f"Expected an image with shape [channels, height, width] in {path}, "
                f"got {tuple(image.shape)}."
            )
        if image.shape[0] != self.data_config.image_channels:
            raise ValueError(
                f"Expected {self.data_config.image_channels} channel(s), got "
                f"{image.shape[0]} in {path}."
            )
        if not torch.isfinite(image).all():
            raise ValueError(f"Image contains NaN or Inf values: {path}")

    def _load_clinical(self, clinical: Dict[str, float]) -> Dict[str, Tensor]:
        raw_values = [float(clinical[name]) for name in self.data_config.clinical_order]
        if not all(math.isfinite(value) for value in raw_values):
            raise ValueError("Clinical values must all be finite.")
        normalized_values: List[float] = []
        stats_map = self.clinical_stats.get("stats", {})
        binary_vars = set(self.clinical_stats.get("binary_clinical", self.data_config.binary_clinical))
        for name, raw_value in zip(self.data_config.clinical_order, raw_values):
            if name in binary_vars:
                if name == "sex" and raw_value not in {0.0, 1.0}:
                    raise ValueError("Clinical variable sex must be encoded as 0 or 1.")
                normalized_values.append(raw_value)
            else:
                stat = stats_map[name]
                std = stat["std"]
                normalized_values.append((raw_value - stat["mean"]) / std)
        return {
            "clinical": torch.tensor(normalized_values, dtype=torch.float32),
            "clinical_raw": torch.tensor(raw_values, dtype=torch.float32),
        }

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.samples[index]
        output: Dict[str, Any] = {"sample_id": sample["id"]}
        if self.with_clinical:
            clinical = self._load_clinical(sample["clinical"])
            output.update(clinical)
            for index, name in enumerate(self.data_config.clinical_order):
                output[name] = clinical["clinical"][index].unsqueeze(0)
                output[f"raw_{name}"] = clinical["clinical_raw"][index].unsqueeze(0)

        if self.with_ct:
            ct_path = self._resolve(sample["ct"])
            ct = _load_array(ct_path)
            self._validate_image(ct, ct_path)
            ct = _resize(ct, self.data_config.image_size, mode="bilinear")
            output["ct"] = self._normalize_image(ct, kind="ct")

        if self.with_pet:
            pet_path = self._resolve(sample["pet"])
            pet = _load_array(pet_path)
            self._validate_image(pet, pet_path)
            pet = _resize(pet, self.data_config.image_size, mode="bilinear")
            output["pet"] = self._normalize_image(pet, kind="pet")

        if self.with_masks:
            if not sample.get("abm_mask"):
                raise ValueError(
                    f"Sample {sample['id']} is missing abm_mask, but masks are required."
                )
            abm_path = self._resolve(sample["abm_mask"])
            abm = _load_array(abm_path)
            self._validate_image(abm, abm_path)
            abm = _resize(abm, self.data_config.image_size, mode="nearest")
            mask_max = abm.max()
            if mask_max > 1.0:
                abm = abm / mask_max
            output["abm_mask"] = (abm > 0.5).float()

        return output


def validate_compatible_datasets(
    train_dataset: MAGRINDataset, valid_dataset: MAGRINDataset
) -> None:
    if train_dataset.clinical_stats != valid_dataset.clinical_stats:
        raise ValueError(
            "Training and validation manifests must use identical clinical statistics."
        )
    train_ids = {str(sample["id"]) for sample in train_dataset.samples}
    valid_ids = {str(sample["id"]) for sample in valid_dataset.samples}
    overlap = sorted(train_ids & valid_ids)
    if overlap:
        preview = overlap[:10]
        raise ValueError(
            f"Training and validation manifests share sample ids: {preview}"
        )
