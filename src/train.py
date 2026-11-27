"""Compare several models, keep the best one, evaluate it and save everything.

Usage:  python -m src.train
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import config
from .data import get_split, load_data


def candidate_models():
    s = config.SEED
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Decision Tree": DecisionTreeClassifier(random_state=s),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=s, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=s),
    }


def plot_confusion(cm, classes, path):
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=90, fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test set)")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    config.MODEL_DIR.mkdir(exist_ok=True)
    config.RESULTS_DIR.mkdir(exist_ok=True)

    df = load_data()
    print(f"Loaded {len(df)} rows, {df[config.TARGET].nunique()} crops")
    X_train, X_test, y_train, y_test = get_split(df)
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows\n")

    # 1) Compare models with cross-validation on the training data only
    cv = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    rows = []
    for name, model in candidate_models().items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, n_jobs=-1)
        rows.append({"model": name, "cv_mean_accuracy": scores.mean(), "cv_std": scores.std()})
        print(f"{name:20s} CV accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")
    comp = pd.DataFrame(rows).sort_values("cv_mean_accuracy", ascending=False)
    comp.to_csv(config.RESULTS_DIR / "model_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(comp["model"][::-1], comp["cv_mean_accuracy"][::-1],
            xerr=comp["cv_std"][::-1], color="#4c9f70")
    ax.set_xlabel("5-fold CV accuracy"); ax.set_title("Model comparison")
    ax.set_xlim(max(0, comp["cv_mean_accuracy"].min() - 0.05), 1.0)
    fig.tight_layout(); fig.savefig(config.RESULTS_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 2) Fit the best model and evaluate once on the untouched test set
    best_name = comp.iloc[0]["model"]
    best = candidate_models()[best_name]
    best.fit(X_train, y_train)
    pred = best.predict(X_test)
    acc = accuracy_score(y_test, pred)
    report = classification_report(y_test, pred, digits=4, zero_division=0)
    print(f"\nBest model: {best_name}\nTest accuracy: {acc:.4f}\n\n{report}")
    (config.RESULTS_DIR / "classification_report.txt").write_text(
        f"Best model: {best_name}\nTest accuracy: {acc:.4f}\n\n{report}")

    classes = list(best.classes_)
    plot_confusion(confusion_matrix(y_test, pred, labels=classes), classes,
                   config.RESULTS_DIR / "confusion_matrix.png")

    # 3) Which inputs matter most?
    imp = permutation_importance(best, X_test, y_test, n_repeats=10,
                                 random_state=config.SEED, n_jobs=-1)
    order = np.argsort(imp.importances_mean)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(np.array(config.FEATURES)[order], imp.importances_mean[order], color="#d08a3c")
    ax.set_xlabel("Drop in accuracy when shuffled"); ax.set_title("Feature importance")
    fig.tight_layout(); fig.savefig(config.RESULTS_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    # 4) Save the model trained on the training split
    joblib.dump({"model": best, "name": best_name, "features": config.FEATURES,
                 "test_accuracy": float(acc)}, config.MODEL_PATH)
    print(f"Saved model to {config.MODEL_PATH}")
    print(f"Saved charts and reports to {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
