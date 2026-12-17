"""
model.py
========
Step 8 of the pipeline: classification.

The module is responsible for

    * reading the labelled images from  dataset/normal and dataset/cataract
    * converting every image into a feature vector (preprocessing + features)
    * training a Scikit-learn classifier (StandardScaler + Random Forest)
    * evaluating it (hold-out test set + stratified cross validation)
    * saving / loading the trained model together with its metadata
    * predicting a single image and returning a confidence score

The model is a *feature based* classifier: it is trained only on the hand
crafted Digital Image Processing features, never on the raw pixels.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from features import FEATURE_NAMES, extract_features
from preprocessing import ImageValidationError, run_pipeline


class ModelNotFoundError(Exception):
    """Raised when the trained model file is missing or unreadable."""


# --------------------------------------------------------------------------- #
# Dataset handling
# --------------------------------------------------------------------------- #
def class_folders(dataset_dir: str | Path | None = None) -> dict[int, Path]:
    """Return {class id: folder} for the dataset root that is being used."""
    base = Path(dataset_dir) if dataset_dir else config.DATASET_DIR
    return {
        config.CLASS_NORMAL: base / "normal",
        config.CLASS_CATARACT: base / "cataract",
    }


def list_class_images(folder: str | Path) -> list[Path]:
    """All usable image files inside one class folder."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in config.VALID_EXTENSIONS
    )


def dataset_summary(dataset_dir: str | Path | None = None) -> dict[int, int]:
    """Number of images available for each class."""
    return {
        class_id: len(list_class_images(folder))
        for class_id, folder in class_folders(dataset_dir).items()
    }


def dataset_status(dataset_dir: str | Path | None = None) -> tuple[bool, str]:
    """Human readable check of the dataset before training."""
    folders = class_folders(dataset_dir)
    counts = dataset_summary(dataset_dir)

    missing_folders = [str(f) for f in folders.values() if not Path(f).is_dir()]
    if missing_folders:
        return False, "Missing dataset folder(s):\n  " + "\n  ".join(missing_folders)

    too_small = [
        f"{config.CLASS_LABELS[class_id]}: {counts[class_id]} image(s)"
        for class_id in folders
        if counts[class_id] < config.MIN_IMAGES_PER_CLASS
    ]
    if too_small:
        return False, (
            f"At least {config.MIN_IMAGES_PER_CLASS} images per class are required "
            "to train a meaningful model, but only:\n  " + "\n  ".join(too_small)
        )

    return True, (
        f"{config.CLASS_LABELS[config.CLASS_NORMAL]}: {counts[config.CLASS_NORMAL]} image(s), "
        f"{config.CLASS_LABELS[config.CLASS_CATARACT]}: {counts[config.CLASS_CATARACT]} image(s)"
    )


def build_feature_matrix(dataset_dir: str | Path | None = None, verbose: bool = True):
    """Run the whole DIP pipeline on every dataset image.

    Returns
    -------
    X : (n_samples, n_features) float array
    y : (n_samples,) int array
    paths : list of the files that were used
    skipped : list of (path, reason) for files that could not be processed
    """
    rows, labels, paths, skipped = [], [], [], []

    for class_id, folder in class_folders(dataset_dir).items():
        for image_path in list_class_images(folder):
            try:
                processed = run_pipeline(image_path)
                rows.append(extract_features(processed))
                labels.append(class_id)
                paths.append(image_path)
            except ImageValidationError as error:
                skipped.append((image_path, str(error).replace("\n", " ")))
            except Exception as error:                      # noqa: BLE001 - report and continue
                skipped.append((image_path, f"{type(error).__name__}: {error}"))

        if verbose:
            used = sum(1 for label in labels if label == class_id)
            print(f"   {config.CLASS_LABELS[class_id]:<20} {used} image(s) processed")

    if not rows:
        raise RuntimeError("Not a single image could be processed from the dataset.")

    return np.asarray(rows, dtype=np.float64), np.asarray(labels, dtype=np.int64), paths, skipped


# --------------------------------------------------------------------------- #
# Model definition
# --------------------------------------------------------------------------- #
def build_estimator() -> Pipeline:
    """StandardScaler + Random Forest.

    The scaler makes the different feature ranges comparable, the Random
    Forest handles the non-linear relation between the features and the two
    classes and gives a probability (confidence) for every prediction.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=400,
            random_state=config.RANDOM_STATE,
            class_weight="balanced_subsample",
            n_jobs=-1,
        )),
    ])


# --------------------------------------------------------------------------- #
# Training / evaluation
# --------------------------------------------------------------------------- #
def train(dataset_dir=None, model_path=None, test_size: float = config.TEST_SIZE,
          cv_folds: int = config.CV_FOLDS, verbose: bool = True) -> dict:
    """Train, evaluate and store the classifier. Returns the results dict."""
    model_path = Path(model_path) if model_path else config.MODEL_PATH

    ready, message = dataset_status(dataset_dir)
    if not ready:
        raise RuntimeError(message)

    if verbose:
        print("\n[1/5] Reading dataset and computing features ...")
    X, y, paths, skipped = build_feature_matrix(dataset_dir, verbose=verbose)

    if verbose and skipped:
        print(f"\n   Skipped {len(skipped)} unreadable file(s):")
        for path, reason in skipped[:5]:
            print(f"     - {Path(path).name}: {reason}")

    # require both classes and enough samples for the split
    unique, counts = np.unique(y, return_counts=True)
    if unique.size < 2:
        raise RuntimeError(
            "Only one class is present in the dataset. Both "
            "'dataset/normal' and 'dataset/cataract' need labelled images."
        )
    if int(counts.min()) < 2:
        raise RuntimeError("Each class needs at least 2 usable images.")

    if verbose:
        print(f"\n[2/5] Splitting {X.shape[0]} samples "
              f"(test size = {test_size:.0%}, stratified) ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=config.RANDOM_STATE, stratify=y
    )

    if verbose:
        print(f"[3/5] Training Random Forest on {X_train.shape[0]} samples "
              f"({X.shape[1]} features) ...")
    estimator = build_estimator()
    estimator.fit(X_train, y_train)

    if verbose:
        print("[4/5] Evaluating ...")
    predictions = estimator.predict(X_test)
    accuracy = float(accuracy_score(y_test, predictions))
    report = classification_report(
        y_test, predictions, labels=[config.CLASS_NORMAL, config.CLASS_CATARACT],
        target_names=["normal", "cataract"], digits=3, zero_division=0,
    )
    matrix = confusion_matrix(
        y_test, predictions, labels=[config.CLASS_NORMAL, config.CLASS_CATARACT]
    ).tolist()

    # stratified cross validation on the full dataset (more reliable estimate
    # when the dataset is small)
    folds = max(2, min(int(cv_folds), int(counts.min())))
    cv_scores = cross_val_score(
        build_estimator(), X, y,
        cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.RANDOM_STATE),
        scoring="accuracy",
    )

    classifier = estimator.named_steps["classifier"]
    importances = sorted(
        zip(FEATURE_NAMES, classifier.feature_importances_.tolist()),
        key=lambda item: item[1], reverse=True,
    )

    metrics = {
        "accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": matrix,
        "cv_folds": folds,
        "cv_accuracy_mean": float(cv_scores.mean()),
        "cv_accuracy_std": float(cv_scores.std()),
        "n_samples": int(X.shape[0]),
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "n_features": int(X.shape[1]),
        "skipped_files": len(skipped),
        "feature_importance": importances,
    }

    bundle = {
        "model": estimator,
        "feature_names": list(FEATURE_NAMES),
        "class_labels": dict(config.CLASS_LABELS),
        "image_size": list(config.IMAGE_SIZE),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_counts": dataset_summary(dataset_dir),
        "metrics": metrics,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)

    if verbose:
        print(f"\n[5/5] Model saved to: {model_path}")
        print(f"      Test accuracy      : {accuracy:.2%}")
        print(f"      {folds}-fold CV accuracy : {cv_scores.mean():.2%} "
              f"(+/- {cv_scores.std():.2%})")

    return {"bundle": bundle, "metrics": metrics, "model_path": model_path,
            "paths": paths, "skipped": skipped, "X": X, "y": y}


# --------------------------------------------------------------------------- #
# Persistence / inference
# --------------------------------------------------------------------------- #
def save_bundle(bundle: dict, model_path: str | Path | None = None) -> Path:
    """Write a model bundle to disk."""
    model_path = Path(model_path) if model_path else config.MODEL_PATH
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return model_path


def load_bundle(model_path: str | Path | None = None) -> dict:
    """Load the trained model bundle, with a clear error if it is missing."""
    model_path = Path(model_path) if model_path else config.MODEL_PATH
    if not model_path.is_file():
        raise ModelNotFoundError(
            "No trained model was found at:\n"
            f"  {model_path}\n\n"
            "Please prepare the dataset first:\n"
            "  dataset/normal/    <- normal eye images\n"
            "  dataset/cataract/  <- cataract eye images\n\n"
            "and then train the model with:\n"
            "  python train_model.py"
        )
    try:
        return joblib.load(model_path)
    except Exception as error:                              # noqa: BLE001
        raise ModelNotFoundError(
            f"The model file could not be read:\n  {model_path}\n\n"
            f"Details: {type(error).__name__}: {error}\n"
            "Run 'python train_model.py' again to rebuild it."
        ) from error


def predict(bundle: dict, processed) -> dict:
    """Classify one ProcessedImage. Returns label, confidence and probabilities."""
    from features import extract_feature_dict     # local import keeps the API tidy

    estimator = bundle.get("model")
    expected = list(bundle.get("feature_names", FEATURE_NAMES))
    if estimator is None:
        raise ModelNotFoundError("The loaded model file does not contain a classifier.")

    values = extract_feature_dict(processed)
    feature_vector = np.array([[values[name] for name in expected]], dtype=np.float64)

    if feature_vector.shape[1] != estimator.n_features_in_:
        raise RuntimeError(
            "The trained model expects "
            f"{estimator.n_features_in_} features but {feature_vector.shape[1]} were "
            "extracted. Delete 'models/cataract_model.joblib' and train again."
        )

    class_id = int(estimator.predict(feature_vector)[0])

    confidence = None
    probabilities: dict[int, float] = {}
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(feature_vector)[0]
        probabilities = {
            int(label): float(value)
            for label, value in zip(estimator.classes_, proba)
        }
        confidence = float(probabilities.get(class_id, max(probabilities.values(), default=0.0)))

    labels = bundle.get("class_labels", config.CLASS_LABELS)
    return {
        "class_id": class_id,
        "label": labels.get(class_id, str(class_id)),
        "confidence": confidence,
        "probabilities": probabilities,
        "features": values,
    }


def model_status(model_path: str | Path | None = None) -> tuple[bool, str]:
    """Short description of the model file, used by the GUI status bar."""
    path = Path(model_path) if model_path else config.MODEL_PATH
    if not path.is_file():
        return False, "Model: not trained yet - run  python train_model.py"

    try:
        bundle = load_bundle(path)
    except ModelNotFoundError as error:
        return False, f"Model: unreadable ({error.__class__.__name__})"

    metrics = bundle.get("metrics", {})
    accuracy = metrics.get("accuracy")
    trained_at = bundle.get("trained_at", "unknown")
    accuracy_text = f"{accuracy:.1%} test accuracy" if isinstance(accuracy, float) else "accuracy unknown"
    return True, f"Model: ready ({accuracy_text}, trained {trained_at})"
