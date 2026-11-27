"""Recommend a crop from the command line.

Example:
    python -m src.predict --N 90 --P 42 --K 43 --temperature 21 --humidity 82 --ph 6.5 --rainfall 203
"""
import argparse

import joblib
import pandas as pd

from . import config


def load_model():
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Train it first: python -m src.train")
    return joblib.load(config.MODEL_PATH)


def recommend(bundle, values, top_k=3):
    """values: dict with the 7 feature names. Returns [(crop, probability), ...]."""
    X = pd.DataFrame([values], columns=config.FEATURES)
    model = bundle["model"]
    probs = model.predict_proba(X)[0]
    order = probs.argsort()[::-1][:top_k]
    return [(str(model.classes_[i]), float(probs[i])) for i in order]


def main():
    parser = argparse.ArgumentParser()
    for f in config.FEATURES:
        parser.add_argument(f"--{f}", type=float, required=True, help=config.UNITS[f])
    args = parser.parse_args()
    values = {f: getattr(args, f) for f in config.FEATURES}
    for crop, p in recommend(load_model(), values):
        print(f"{p * 100:6.2f}%  {crop}")


if __name__ == "__main__":
    main()
