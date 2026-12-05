import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from margin.data import build_manifests_from_excel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--excel", required=True, help="Clinical Excel workbook.")
    parser.add_argument("--sheet", default=None, help="Optional sheet name.")
    parser.add_argument(
        "--output-dir", required=True, help="Directory for train/valid/test manifests."
    )

    parser.add_argument("--id-col", default="sample_id")
    parser.add_argument("--wbc-col", default="WBC")
    parser.add_argument("--hb-col", default="Hb")
    parser.add_argument("--plt-col", default="PLT")
    parser.add_argument("--age-col", default="Age")
    parser.add_argument("--sex-col", default="Sex")
    parser.add_argument("--split-col", default="Split")

    parser.add_argument("--ct-col", default=None)
    parser.add_argument("--pet-col", default=None)
    parser.add_argument("--abm-col", default=None)

    parser.add_argument("--ct-dir", default=None)
    parser.add_argument("--pet-dir", default=None)
    parser.add_argument("--abm-dir", default=None)

    parser.add_argument("--ct-suffix", default=".png")
    parser.add_argument("--pet-suffix", default=".png")
    parser.add_argument("--abm-suffix", default=".png")

    parser.add_argument("--valid-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = build_manifests_from_excel(
        excel_path=args.excel,
        output_dir=args.output_dir,
        sheet_name=args.sheet,
        column_map={
            "id": args.id_col,
            "ct": args.ct_col,
            "pet": args.pet_col,
            "abm_mask": args.abm_col,
            "wbc": args.wbc_col,
            "hb": args.hb_col,
            "plt": args.plt_col,
            "age": args.age_col,
            "sex": args.sex_col,
            "split": args.split_col,
        },
        ct_dir=args.ct_dir,
        pet_dir=args.pet_dir,
        abm_dir=args.abm_dir,
        ct_suffix=args.ct_suffix,
        pet_suffix=args.pet_suffix,
        abm_suffix=args.abm_suffix,
        valid_ratio=args.valid_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        binary_keys=("sex",),
    )
    for key, value in outputs.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
