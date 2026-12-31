from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "landmarks_dataset.csv"
MODEL_OUT_PATH = PROJECT_ROOT / "backend" / "ai" / "asl_rf_model.joblib"
CM_OUT_PATH = PROJECT_ROOT / "artifacts" / "confusion_matrix.png"


def main() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_PATH}. Run collect_landmarks.py first."
        )

    df = pd.read_csv(DATASET_PATH)
    if df.empty or "label" not in df.columns:
        raise ValueError("Dataset is empty or missing the 'label' column.")

    feature_cols = [f"f{i}" for i in range(63)]
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected feature columns: {missing_cols[:5]}")

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["label"].astype(str).str.strip().to_numpy()

    unique_labels = np.unique(y)
    if len(unique_labels) < 2:
        raise ValueError(
            f"Need at least 2 ASL classes to train; found {unique_labels.tolist()}."
        )

    class_counts = pd.Series(y).value_counts()
    print("Samples per class:")
    print(class_counts.to_string())

    # Guard against tiny classes breaking stratified splitting
    test_size = 0.2
    stratify_arg = y if class_counts.min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=stratify_arg,
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\nTest Accuracy: {acc * 100:.2f}% ({len(y_test)} test samples)")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    labels_sorted = sorted(unique_labels.tolist())
    cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)

    CM_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels_sorted)))
    ax.set_yticks(range(len(labels_sorted)))
    ax.set_xticklabels(labels_sorted)
    ax.set_yticklabels(labels_sorted)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("ASL Landmark Confusion Matrix")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(CM_OUT_PATH, dpi=150)
    plt.close(fig)

    payload = {
        "model": clf,
        "classes": labels_sorted,
        "feature_dim": 63,
        "test_accuracy": float(acc),
    }
    MODEL_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, MODEL_OUT_PATH)
    print(f"Saved model bundle to: {MODEL_OUT_PATH}")
    print(f"Saved confusion matrix to: {CM_OUT_PATH}")


if __name__ == "__main__":
    main()