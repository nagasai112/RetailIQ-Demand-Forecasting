"""Run from the repository root: python train.py --source m5."""
import argparse
from retailiq.data import load_m5
from retailiq.forecast import MODELS
from retailiq.pipeline import run


def main():
    parser = argparse.ArgumentParser(description="RetailIQ 28-day demand forecasting")
    parser.add_argument("--source", choices=["m5"], default="m5")
    parser.add_argument("--data-dir", default="data/m5")
    parser.add_argument("--max-series", type=int, default=30)
    parser.add_argument("--days", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=28)
    parser.add_argument("--output", default="outputs/run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    df = load_m5(args.data_dir, args.max_series, args.days or 730, args.seed)
    name = "Walmart M5 (sample)"
    run(df, args.output, name, args.horizon, args.models, args.seed)


if __name__ == "__main__":
    main()
