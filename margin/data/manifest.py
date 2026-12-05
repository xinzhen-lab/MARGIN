import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd


CLINICAL_COLUMNS = ("wbc", "hb", "plt", "age", "sex")


def _resolve_record_path(base_dir: Optional[Path], raw_value: Optional[str], sample_id: str, suffix: str) -> Optional[str]:
    if raw_value is None or str(raw_value).strip() == "" or str(raw_value).strip().lower() == "nan":
        if base_dir is None:
            return None
        return str((base_dir / f"{sample_id}{suffix}").resolve())
    path = Path(str(raw_value))
    if path.is_absolute():
        return str(path)
    if base_dir is not None:
        return str((base_dir / path).resolve())
    return str(path)


def _compute_stats(records: List[Dict], continuous_keys: Sequence[str], binary_keys: Sequence[str]) -> Dict[str, Dict[str, float]]:
    if not records:
        raise ValueError("The training split is empty; clinical statistics cannot be computed.")
    stats: Dict[str, Dict[str, float]] = {}
    for key in continuous_keys:
        values = [float(record["clinical"][key]) for record in records]
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        stats[key] = {"mean": mean, "std": variance**0.5 if variance > 0 else 1.0}
    for key in binary_keys:
        stats[key] = {"mean": 0.0, "std": 1.0}
    return stats


def _split_records(
    records: List[Dict],
    split_column: Optional[str],
    valid_ratio: float,
    test_ratio: float,
    seed: int,
) -> Dict[str, List[Dict]]:
    if split_column:
        buckets = {"train": [], "valid": [], "test": []}
        for record in records:
            split = str(record.pop("_split")).strip().lower()
            if split in {"train", "tr", "training"}:
                buckets["train"].append(record)
            elif split in {"valid", "val", "validation", "dev"}:
                buckets["valid"].append(record)
            elif split in {"test", "te"}:
                buckets["test"].append(record)
            else:
                raise ValueError(f"Unsupported split value: {split}")
        return buckets

    records = list(records)
    rng = random.Random(seed)
    rng.shuffle(records)
    n_total = len(records)
    n_test = int(round(n_total * test_ratio))
    n_valid = int(round(n_total * valid_ratio))
    n_train = max(n_total - n_valid - n_test, 0)
    return {
        "train": records[:n_train],
        "valid": records[n_train : n_train + n_valid],
        "test": records[n_train + n_valid :],
    }


def build_manifests_from_excel(
    excel_path: str,
    output_dir: str,
    sheet_name: Optional[str],
    column_map: Dict[str, Optional[str]],
    ct_dir: Optional[str],
    pet_dir: Optional[str],
    abm_dir: Optional[str],
    ct_suffix: str,
    pet_suffix: str,
    abm_suffix: str,
    valid_ratio: float,
    test_ratio: float,
    seed: int,
    binary_keys: Sequence[str],
) -> Dict[str, str]:
    if not (0 <= valid_ratio and 0 <= test_ratio and valid_ratio + test_ratio < 1):
        raise ValueError("valid_ratio and test_ratio must be non-negative and sum to less than 1.")
    excel_file = Path(excel_path).resolve()
    output_path = Path(output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(excel_file, sheet_name=0 if sheet_name is None else sheet_name)

    split_key = column_map.get("split")
    if split_key and split_key not in df.columns:
        column_map = dict(column_map)
        column_map["split"] = None

    for required_key in ("id", *CLINICAL_COLUMNS):
        if not column_map.get(required_key):
            raise ValueError(f"Missing required column mapping for: {required_key}")
    missing_columns = sorted(
        {column for column in column_map.values() if column and column not in df.columns}
    )
    if missing_columns:
        raise ValueError(f"Excel workbook is missing columns: {', '.join(missing_columns)}")

    records: List[Dict] = []
    seen_ids = set()
    path_bases = {
        "ct": Path(ct_dir).resolve()
        if ct_dir
        else (excel_file.parent if column_map.get("ct") else None),
        "pet": Path(pet_dir).resolve()
        if pet_dir
        else (excel_file.parent if column_map.get("pet") else None),
        "abm_mask": Path(abm_dir).resolve()
        if abm_dir
        else (excel_file.parent if column_map.get("abm_mask") else None),
    }
    for _, row in df.iterrows():
        sample_id = str(row[column_map["id"]]).strip()
        if not sample_id or sample_id.lower() == "nan":
            continue
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id in Excel: {sample_id}")
        seen_ids.add(sample_id)

        clinical = {}
        for key in CLINICAL_COLUMNS:
            column = column_map[key]
            try:
                clinical[key] = float(row[column])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Sample {sample_id} has a non-numeric value in column {column!r}."
                ) from error
        non_finite = [key for key, value in clinical.items() if not math.isfinite(value)]
        if non_finite:
            raise ValueError(
                f"Sample {sample_id} has non-finite clinical values: {non_finite}"
            )
        if clinical["sex"] not in {0.0, 1.0}:
            raise ValueError(
                f"Sample {sample_id} has sex={clinical['sex']}; expected numeric 0 or 1."
            )

        record = {
            "id": sample_id,
            "ct": _resolve_record_path(
                path_bases["ct"],
                None if not column_map.get("ct") else row[column_map["ct"]],
                sample_id,
                ct_suffix,
            ),
            "pet": _resolve_record_path(
                path_bases["pet"],
                None if not column_map.get("pet") else row[column_map["pet"]],
                sample_id,
                pet_suffix,
            ),
            "abm_mask": _resolve_record_path(
                path_bases["abm_mask"],
                None if not column_map.get("abm_mask") else row[column_map["abm_mask"]],
                sample_id,
                abm_suffix,
            ),
            "clinical": clinical,
        }
        active_split_key = column_map.get("split")
        if active_split_key:
            record["_split"] = row[active_split_key]
        records.append(record)

    if not records:
        raise ValueError("No valid records were found in the Excel workbook.")

    missing_files = []
    for record in records:
        for key in ("ct", "pet", "abm_mask"):
            path = record.get(key)
            resolved_path = Path(path) if path else None
            if resolved_path is not None and not resolved_path.is_absolute():
                resolved_path = output_path / resolved_path
            if resolved_path is not None and not resolved_path.is_file():
                missing_files.append(f"{record['id']}:{key}={path}")
            if len(missing_files) >= 10:
                break
        if len(missing_files) >= 10:
            break
    if missing_files:
        raise FileNotFoundError(
            "Manifest source files do not exist: " + "; ".join(missing_files)
        )

    splits = _split_records(
        records=records,
        split_column=column_map.get("split"),
        valid_ratio=valid_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    continuous_keys = [key for key in CLINICAL_COLUMNS if key not in binary_keys]
    stats = _compute_stats(splits["train"], continuous_keys=continuous_keys, binary_keys=binary_keys)
    stats_payload = {
        "clinical_order": list(CLINICAL_COLUMNS),
        "binary_clinical": list(binary_keys),
        "stats": stats,
    }
    stats_path = output_path / "clinical_stats.json"
    stats_path.write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")

    manifest_paths: Dict[str, str] = {"clinical_stats": str(stats_path)}
    for split_name, split_records in splits.items():
        split_path = output_path / f"{split_name}.jsonl"
        with split_path.open("w", encoding="utf-8") as handle:
            for record in split_records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        manifest_paths[split_name] = str(split_path)
    return manifest_paths
