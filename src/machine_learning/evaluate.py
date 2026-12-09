"""Classification metrics and exportable confusion matrices, with no fitting."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.machine_learning.model_utils import (
    DEFAULT_RESULTS_DIR,
    model_inputs,
    positive_probability,
)

METRIC_COLUMNS = ("accuracy", "precision", "recall", "f1_score", "roc_auc")


def classification_metrics(
    y_true: Any, probabilities: Any, *, threshold: float = 0.5
) -> dict[str, Any]:
    labels = np.asarray(y_true)
    scores = np.asarray(probabilities, dtype=float)
    if (
        labels.ndim != 1
        or scores.ndim != 1
        or len(labels) == 0
        or len(labels) != len(scores)
    ):
        raise ValueError(
            "Labels and probabilities must be nonempty one-dimensional arrays of equal length"
        )
    if (
        not np.isin(labels, [0, 1]).all()
        or not np.isfinite(scores).all()
        or ((scores < 0) | (scores > 1)).any()
    ):
        raise ValueError("Expected binary labels and finite probabilities in [0, 1]")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between zero and one")
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1_score": float(f1_score(labels, predicted, zero_division=0)),
        "roc_auc": (
            float(roc_auc_score(labels, scores))
            if len(np.unique(labels)) == 2
            else None
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "samples": len(labels),
        "threshold": threshold,
    }


def evaluate_model(
    model: Any, frame: pd.DataFrame, *, model_name: str, split: str
) -> tuple[dict[str, Any], pd.DataFrame]:
    scores = positive_probability(model, model_inputs(frame))
    metrics = classification_metrics(frame["relevance"].astype(int), scores)
    result = {"model": model_name, "split": split, **metrics}
    predictions = frame.loc[
        :, ["user_id", "destination_id", "rating", "relevance", "data_source"]
    ].copy()
    predictions["model"] = model_name
    predictions["split"] = split
    predictions["probability"] = scores
    predictions["predicted_relevance"] = (scores >= 0.5).astype(int)
    return result, predictions


def save_confusion_matrices(results: pd.DataFrame, output_dir: str | Path) -> None:
    """Render standalone PNGs; no display server or UI required."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib"))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    for record in results.to_dict("records"):
        matrix = np.array(
            [
                [record["true_negative"], record["false_positive"]],
                [record["false_negative"], record["true_positive"]],
            ]
        )
        figure = Figure(figsize=(5.2, 4.5), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots()
        axes.imshow(matrix, cmap="Blues", vmin=0)
        for (row, column), count in np.ndenumerate(matrix):
            axes.text(
                column,
                row,
                str(count),
                ha="center",
                va="center",
                fontsize=15,
                color="white" if count > matrix.max() / 2 else "#172331",
            )
        axes.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Not relevant", "Relevant"],
            yticklabels=["Not relevant", "Relevant"],
            xlabel="Predicted label",
            ylabel="Actual label",
            title=f"{record['model'].replace('_', ' ').title()} — {record['split']}\n{record['data_source']} data | threshold 0.5",
        )
        figure.savefig(
            output_dir / f"{record['model']}_{record['split']}_confusion_matrix.png",
            dpi=160,
        )
        figure.clear()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Display the saved validation/test evaluation results."
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()
    try:
        results = pd.read_csv(args.results_dir / "model_results.csv")
        print(
            results[
                ["model", "split", *METRIC_COLUMNS, "samples", "data_source"]
            ].to_string(index=False)
        )
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Could not read evaluation results: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
