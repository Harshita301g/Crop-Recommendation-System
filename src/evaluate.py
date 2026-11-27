"""Re-evaluate the saved model on the held-out test set.  Usage: python -m src.evaluate"""
import joblib
from sklearn.metrics import accuracy_score, classification_report

from . import config
from .data import get_split


def main():
    bundle = joblib.load(config.MODEL_PATH)
    _, X_test, _, y_test = get_split()
    pred = bundle["model"].predict(X_test)
    print(f"Model: {bundle['name']}")
    print(f"Test accuracy: {accuracy_score(y_test, pred):.4f}\n")
    print(classification_report(y_test, pred, digits=4, zero_division=0))


if __name__ == "__main__":
    main()
