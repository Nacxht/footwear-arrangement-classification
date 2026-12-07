"""Latih dan evaluasi klasifikasi kerapian ruangan dengan fitur citra klasik.

Contoh:
    python src/tugas-9/app/classifier.py
    python src/tugas-9/app/classifier.py --predict path/ke/foto.jpg
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skimage.color import rgb2hsv
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "dataset"
DEFAULT_OUTPUT = ROOT / "output"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
CLASS_NAMES = ("BERANTAKAN", "RAPI")
RANDOM_STATE = 42


def load_image(image_path: Path) -> np.ndarray:
    """Load every image at one fixed size so features are comparable."""
    with Image.open(image_path) as image:
        return np.asarray(image.convert("RGB").resize((160, 120), Image.Resampling.LANCZOS))


def color_features(image: np.ndarray) -> np.ndarray:
    hsv = rgb2hsv(image)
    values: list[float] = []
    for channel in range(3):
        pixels = hsv[:, :, channel]
        values.extend((float(pixels.mean()), float(pixels.std())))
        # Colour distribution is more robust to object position than raw pixels.
        values.extend(np.histogram(pixels, bins=16, range=(0, 1), density=True)[0])
    return np.asarray(values, dtype=np.float32)


def texture_features(image: np.ndarray) -> np.ndarray:
    gray = np.dot(image[..., :3], (0.299, 0.587, 0.114)).astype(np.uint8)
    glcm = graycomatrix(
        gray,
        distances=(1, 3),
        angles=(0, np.pi / 4, np.pi / 2, 3 * np.pi / 4),
        levels=256,
        symmetric=True,
        normed=True,
    )
    glcm_values: list[float] = []
    for property_name in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation"):
        values = graycoprops(glcm, property_name).ravel()
        glcm_values.extend((float(values.mean()), float(values.std())))

    lbp = local_binary_pattern(gray, P=16, R=2, method="uniform")
    lbp_histogram = np.histogram(lbp, bins=np.arange(19), range=(0, 18), density=True)[0]
    return np.concatenate((np.asarray(glcm_values, dtype=np.float32), lbp_histogram.astype(np.float32)))


def extract_features(image_path: Path) -> np.ndarray:
    """Extract compact hand-crafted colour and texture descriptors."""
    image = load_image(image_path)
    return extract_features_from_array(image)


def extract_features_from_array(image: np.ndarray) -> np.ndarray:
    """Extract the training feature vector from an already loaded RGB image."""
    resized = np.asarray(Image.fromarray(image).resize((160, 120), Image.Resampling.LANCZOS))
    return np.concatenate((color_features(resized), texture_features(resized)))


def collect_dataset(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, "pd.DataFrame"]:
    import pandas as pd

    rows: list[dict[str, str]] = []
    features: list[np.ndarray] = []
    for label in CLASS_NAMES:
        class_dir = dataset_dir / label
        for group_dir in sorted((path for path in class_dir.iterdir() if path.is_dir()), key=lambda path: path.name.lower()):
            # The same group submits both classes; keep that whole capture session in one fold.
            group_id = group_dir.name.lower()
            for image_path in sorted((path for path in group_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES), key=lambda path: path.name.lower()):
                try:
                    features.append(extract_features(image_path))
                    rows.append({"path": str(image_path), "filename": image_path.name, "kelas": label, "kelompok": group_dir.name, "group_id": group_id})
                except (OSError, ValueError) as error:
                    warnings.warn(f"Melewati {image_path}: {error}", stacklevel=2)
    metadata = pd.DataFrame(rows)
    if metadata.empty:
        raise ValueError(f"Tidak ada gambar yang dapat dibaca di {dataset_dir}")
    return np.vstack(features), metadata["kelas"].to_numpy(), metadata["group_id"].to_numpy(), metadata


def make_candidates() -> dict[str, Pipeline]:
    # C values are deliberately conservative for this small dataset.
    return {
        "svm_linear_c0.01": Pipeline([("scale", StandardScaler()), ("model", SVC(C=0.01, kernel="linear", class_weight="balanced"))]),
        "svm_linear_c0.1": Pipeline([("scale", StandardScaler()), ("model", SVC(C=0.1, kernel="linear", class_weight="balanced"))]),
        "svm_linear_c1": Pipeline([("scale", StandardScaler()), ("model", SVC(C=1.0, kernel="linear", class_weight="balanced"))]),
    }


def evaluate_candidates(features: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> tuple[str, Pipeline, pd.DataFrame, np.ndarray]:
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results: list[dict[str, float | str]] = []
    predictions_by_name: dict[str, np.ndarray] = {}
    for name, candidate in make_candidates().items():
        predictions = cross_val_predict(candidate, features, labels, groups=groups, cv=splitter)
        predictions_by_name[name] = predictions
        results.append({
            "model": name,
            "accuracy": accuracy_score(labels, predictions),
            "macro_f1": f1_score(labels, predictions, average="macro"),
        })
    scores = pd.DataFrame(results).sort_values(["macro_f1", "accuracy", "model"], ascending=[False, False, True]).reset_index(drop=True)
    selected_name = str(scores.loc[0, "model"])
    return selected_name, make_candidates()[selected_name], scores, predictions_by_name[selected_name]


def train(dataset_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    features, labels, groups, metadata = collect_dataset(dataset_dir)
    selected_name, model, scores, predictions = evaluate_candidates(features, labels, groups)

    metadata["prediksi_cv"] = predictions
    metadata["benar_cv"] = metadata["kelas"] == metadata["prediksi_cv"]
    metadata.to_csv(output_dir / "prediksi_validasi_silang.csv", index=False)
    scores.to_csv(output_dir / "perbandingan_model.csv", index=False)

    report = classification_report(labels, predictions, labels=list(CLASS_NAMES), output_dict=True, zero_division=0)
    evaluation = {
        "evaluation": "5-fold StratifiedGroupKFold; seluruh foto dalam satu kelas/kelompok hanya berada pada satu fold.",
        "n_images": int(len(labels)),
        "class_distribution": dict(Counter(labels)),
        "n_capture_groups": int(len(np.unique(groups))),
        "selected_model": selected_name,
        "cross_validated_accuracy": float(accuracy_score(labels, predictions)),
        "cross_validated_macro_f1": float(f1_score(labels, predictions, average="macro")),
        "confusion_matrix_labels": list(CLASS_NAMES),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=list(CLASS_NAMES)).tolist(),
        "classification_report": report,
    }
    (output_dir / "evaluasi_model.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")

    # Refit only after validation is complete, so the saved model benefits from all labelled images.
    model.fit(features, labels)
    artifact = {
        "model": model,
        "class_names": CLASS_NAMES,
        "feature_description": "HSV statistics/histograms, GLCM, and uniform LBP; 160x120 input.",
    }
    joblib.dump(artifact, output_dir / "model_klasifikasi_kerapian.joblib")
    print(json.dumps(evaluation, indent=2))
    print(f"\nModel tersimpan: {output_dir / 'model_klasifikasi_kerapian.joblib'}")


def predict(image_path: Path, output_dir: Path) -> None:
    artifact = joblib.load(output_dir / "model_klasifikasi_kerapian.joblib")
    model: Pipeline = artifact["model"]
    vector = extract_features(image_path).reshape(1, -1)
    scores = np.atleast_1d(model.decision_function(vector)[0])
    if len(model.classes_) == 2 and scores.size == 1:
        scores = np.array([-scores[0], scores[0]])
    label = str(model.predict(vector)[0])
    print(json.dumps({"file": str(image_path), "prediction": label, "decision_scores": dict(zip(model.classes_, map(float, scores)))} , indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Klasifikasi kerapian ruangan dengan machine learning klasik.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--predict", type=Path, help="Prediksi satu gambar menggunakan model tersimpan.")
    args = parser.parse_args()
    if args.predict:
        predict(args.predict, args.output)
    else:
        train(args.dataset, args.output)


if __name__ == "__main__":
    main()
