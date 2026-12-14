"""Latih dan evaluasi klasifikasi kerapian ruangan dengan fitur citra klasik.

Contoh:
    python src/tugas-9/app/src/classifier.py
    python src/tugas-9/app/src/classifier.py --predict path/ke/foto.jpg
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skimage.color import rgb2hsv, rgb2lab
from skimage.exposure import equalize_adapthist
from skimage.feature import canny, graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.filters import sobel_h, sobel_v


ROOT = Path(__file__).resolve().parents[2]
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


def extract_upgrade_features_from_array(
    image: np.ndarray,
    image_size: tuple[int, int] = (224, 168),
) -> np.ndarray:
    """Extract the 161-dim upgrade feature vector (HSV, Lab, CLAHE GLCM, LBP, Edge, Grid, HOG)."""
    resized = np.asarray(Image.fromarray(image).resize(image_size, Image.Resampling.LANCZOS))
    features: list[float] = []

    hsv = rgb2hsv(resized)
    for channel in range(3):
        pixels = hsv[:, :, channel]
        mean = float(pixels.mean())
        std = float(pixels.std())
        skew = float(np.mean(((pixels - mean) / (std + 1e-8)) ** 3))
        hist, _ = np.histogram(pixels, bins=12, range=(0, 1), density=True)
        features.extend([mean, std, skew])
        features.extend(hist.tolist())

    lab = rgb2lab(resized)
    for channel in range(3):
        pixels = lab[:, :, channel]
        mean = float(pixels.mean())
        std = float(pixels.std())
        skew = float(np.mean(((pixels - mean) / (std + 1e-8)) ** 3))
        features.extend([mean, std, skew])

    gray_float = np.dot(resized[..., :3], (0.299, 0.587, 0.114)) / 255.0
    gray_clahe = equalize_adapthist(gray_float, clip_limit=0.03)
    gray_u8 = (gray_clahe * 255).astype(np.uint8)
    gray_q64 = (gray_u8 // 4).astype(np.uint8)

    glcm = graycomatrix(
        gray_q64,
        distances=(1, 3, 5),
        angles=(0, np.pi / 4, np.pi / 2, 3 * np.pi / 4),
        levels=64,
        symmetric=True,
        normed=True,
    )
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation"):
        vals = graycoprops(glcm, prop).ravel()
        features.extend([float(vals.mean()), float(vals.std())])

    lbp_small = local_binary_pattern(gray_u8, P=8, R=1, method="uniform")
    hist_lbp1, _ = np.histogram(lbp_small, bins=np.arange(11), range=(0, 10), density=True)
    features.extend(hist_lbp1.tolist())

    lbp_large = local_binary_pattern(gray_u8, P=16, R=2, method="uniform")
    hist_lbp2, _ = np.histogram(lbp_large, bins=np.arange(19), range=(0, 18), density=True)
    features.extend(hist_lbp2.tolist())

    gx = sobel_h(gray_clahe)
    gy = sobel_v(gray_clahe)
    mag = np.hypot(gx, gy)
    angle = np.arctan2(gy, gx)
    edges = canny(gray_clahe, sigma=1.5)

    weight = mag + 1e-8
    cos2 = np.sum(weight * np.cos(2 * angle)) / np.sum(weight)
    sin2 = np.sum(weight * np.sin(2 * angle)) / np.sum(weight)
    global_anisotropy = float(np.hypot(cos2, sin2))
    hist_dir, _ = np.histogram(angle, bins=18, range=(-np.pi, np.pi), weights=mag)
    prob_dir = hist_dir / (hist_dir.sum() + 1e-8)
    dir_entropy = float(-np.sum(prob_dir * np.log2(prob_dir + 1e-12)))
    features.extend([global_anisotropy, dir_entropy, float(edges.mean()), float(mag.mean())])

    h, w = gray_clahe.shape
    sh, sw = h // 3, w // 3
    edge_per_cell: list[float] = []
    for r in range(3):
        for c in range(3):
            r0, r1 = r * sh, (r + 1) * sh
            c0, c1 = c * sw, (c + 1) * sw
            cell_edges = edges[r0:r1, c0:c1]
            cell_mag = mag[r0:r1, c0:c1]
            cell_angle = angle[r0:r1, c0:c1]
            cell_weight = cell_mag + 1e-8
            cell_aniso = float(
                np.hypot(
                    np.sum(cell_weight * np.cos(2 * cell_angle)) / np.sum(cell_weight),
                    np.sum(cell_weight * np.sin(2 * cell_angle)) / np.sum(cell_weight),
                )
            )
            dens = float(cell_edges.mean())
            edge_per_cell.append(dens)
            features.extend([dens, float(cell_mag.mean()), cell_aniso])

    arr_edge = np.asarray(edge_per_cell, dtype=np.float32)
    features.extend([float(arr_edge.std()), float(arr_edge.max() / (arr_edge.mean() + 1e-8))])

    hog_cell = hog(
        gray_clahe,
        orientations=9,
        pixels_per_cell=(28, 28),
        cells_per_block=(1, 1),
        feature_vector=False,
    )
    hog_map = hog_cell[:, :, 0, 0, :]
    my, mx = hog_map.shape[0] // 2, hog_map.shape[1] // 2
    for qr in range(2):
        for qc in range(2):
            block = hog_map[qr * my:(qr + 1) * my, qc * mx:(qc + 1) * mx, :]
            features.extend(block.mean(axis=(0, 1)).tolist())

    return np.asarray(features, dtype=np.float32)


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
