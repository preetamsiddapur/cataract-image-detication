"""
train_model.py
==============
Command line script that trains the cataract classifier.

Usage (run from the project folder):

    python train_model.py                      # train with the default settings
    python train_model.py --test-size 0.3      # change the hold-out split
    python train_model.py --cv 10              # change the number of CV folds

It reads the labelled images from

    dataset/normal/     (label = 0)
    dataset/cataract/   (label = 1)

and writes

    models/cataract_model.joblib      the trained model + its metadata
    models/training_report.txt        accuracy, report, feature importances
    models/training_report.png        confusion matrix + importance bar chart
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                    # write the report to a file, no window
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402

import config                            # noqa: E402
import model as model_lib                # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the cataract classifier on the labelled eye dataset."
    )
    parser.add_argument("--dataset", type=Path, default=config.DATASET_DIR,
                        help="dataset root folder that contains normal/ and cataract/")
    parser.add_argument("--model-out", type=Path, default=config.MODEL_PATH,
                        help="where the trained model is written")
    parser.add_argument("--test-size", type=float, default=config.TEST_SIZE,
                        help="fraction of images used for testing (default: 0.25)")
    parser.add_argument("--cv", type=int, default=config.CV_FOLDS,
                        help="number of stratified cross validation folds (default: 5)")
    parser.add_argument("--no-report", action="store_true",
                        help="do not write the training report files")
    return parser.parse_args()


# --------------------------------------------------------------------------- #
# Report files
# --------------------------------------------------------------------------- #
def write_text_report(result: dict, path: Path) -> None:
    metrics = result["metrics"]
    lines = [
        "=" * 70,
        "Cataract Detection from Eye Images - training report",
        "=" * 70,
        f"Model file      : {result['model_path']}",
        f"Trained at      : {result['bundle']['trained_at']}",
        f"Images used     : {metrics['n_samples']} "
        f"(train {metrics['n_train']} / test {metrics['n_test']})",
        f"Features        : {metrics['n_features']}",
        f"Skipped files   : {metrics['skipped_files']}",
        "",
        f"Test accuracy   : {metrics['accuracy']:.2%}",
        f"CV accuracy     : {metrics['cv_accuracy_mean']:.2%} "
        f"(+/- {metrics['cv_accuracy_std']:.2%}, {metrics['cv_folds']} folds)",
        "",
        "Classification report (test set)",
        "-" * 70,
        metrics["classification_report"],
        "Confusion matrix  [rows = actual, columns = predicted]",
        "-" * 70,
        "                 pred normal   pred cataract",
        f"actual normal    {metrics['confusion_matrix'][0][0]:>11}   "
        f"{metrics['confusion_matrix'][0][1]:>13}",
        f"actual cataract  {metrics['confusion_matrix'][1][0]:>11}   "
        f"{metrics['confusion_matrix'][1][1]:>13}",
        "",
        "Feature importances (most important first)",
        "-" * 70,
    ]
    lines += [f"{name:<24} {value:.4f}" for name, value in metrics["feature_importance"]]
    lines += [
        "",
        "Note: this is an educational prototype, not a medical diagnostic tool.",
        "=" * 70,
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_figure_report(result: dict, path: Path) -> None:
    metrics = result["metrics"]
    matrix = np.asarray(metrics["confusion_matrix"])
    names = ["normal", "cataract"]

    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 5))

    # --- confusion matrix -------------------------------------------------
    image = left.imshow(matrix, cmap="Blues")
    left.set_title(f"Confusion matrix\n(test accuracy {metrics['accuracy']:.1%})")
    left.set_xticks([0, 1], labels=names)
    left.set_yticks([0, 1], labels=names)
    left.set_xlabel("predicted")
    left.set_ylabel("actual")
    for row in range(2):
        for column in range(2):
            left.text(column, row, str(matrix[row][column]),
                      ha="center", va="center",
                      color="white" if matrix[row][column] > matrix.max() / 2 else "black")
    figure.colorbar(image, ax=left, shrink=0.8)

    # --- feature importances ---------------------------------------------
    top = metrics["feature_importance"][:12][::-1]
    right.barh([name for name, _ in top], [value for _, value in top], color="#2f6f9f")
    right.set_title("Feature importances (top 12)")
    right.set_xlabel("importance")
    right.tick_params(axis="y", labelsize=8)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    args = parse_args()

    print("=" * 70)
    print(" Cataract Detection from Eye Images - model training")
    print("=" * 70)

    folders = model_lib.class_folders(args.dataset)
    counts = model_lib.dataset_summary(args.dataset)
    print(f"Dataset folder : {args.dataset}")
    print(f"  normal       : {counts[config.CLASS_NORMAL]} image(s)  ({folders[config.CLASS_NORMAL]})")
    print(f"  cataract     : {counts[config.CLASS_CATARACT]} image(s)  ({folders[config.CLASS_CATARACT]})")

    ready, message = model_lib.dataset_status(args.dataset)
    if not ready:
        print("\n[ERROR] The dataset is not ready:\n  " + message.replace("\n", "\n  "))
        print("\nAdd your labelled eye images to the two folders and run the script again.")
        print("See README.md for links to public cataract eye datasets.")
        return 1

    try:
        result = model_lib.train(
            dataset_dir=args.dataset,
            model_path=args.model_out,
            test_size=args.test_size,
            cv_folds=args.cv,
        )
    except RuntimeError as error:
        print(f"\n[ERROR] {error}")
        return 1

    metrics = result["metrics"]
    print("\n" + "-" * 70)
    print("Classification report (held-out test set)")
    print("-" * 70)
    print(metrics["classification_report"])
    print("Top 10 features:")
    for name, value in metrics["feature_importance"][:10]:
        print(f"   {name:<24} {value:.4f}")

    if not args.no_report:
        try:
            write_text_report(result, config.REPORT_TEXT_PATH)
            write_figure_report(result, config.REPORT_IMAGE_PATH)
            print("\nReport written to:")
            print(f"   {config.REPORT_TEXT_PATH}")
            print(f"   {config.REPORT_IMAGE_PATH}")
        except Exception as error:                          # noqa: BLE001
            print(f"\n[WARNING] Could not write the report files: {error}")

    print("\nTraining finished.")
    print("Start the application with:  python main.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
