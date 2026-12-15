"""IMDb negation experiment for COMP-672.

Compares unigram TF-IDF with unigram+bigram TF-IDF while holding the
classifier, data splits, tuning grid, and evaluation protocol fixed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import tensorflow_datasets as tfds
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split


SEED = 17
TOKEN_PATTERN = r"(?u)\b\w+(?:['’]\w+)?\b"
NEGATORS = {"no", "not", "never", "neither", "nor", "cannot"}
NEGATION_RE = re.compile(TOKEN_PATTERN)
C_GRID = (0.25, 1.0, 4.0)


def normalize_for_duplicate_check(text: str) -> str:
    return " ".join(text.lower().split())


def text_hash(text: str) -> str:
    normalized = normalize_for_duplicate_check(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def tokens(text: str) -> list[str]:
    return [token.lower().replace("’", "'") for token in NEGATION_RE.findall(text)]


def contains_negation(text: str) -> bool:
    """Predeclared negation rule used before examining test predictions.

    A review is in the subset when tokenization finds no/not/never/neither/
    nor/cannot or a contraction ending in n't (e.g., isn't or didn't).
    """
    return any(token in NEGATORS or token.endswith("n't") for token in tokens(text))


def load_imdb() -> tuple[list[dict], list[dict]]:
    """Load IMDb through TFDS and attach stable source-split identifiers."""
    train_ds = tfds.load(
        "imdb_reviews", split="train", as_supervised=True, shuffle_files=False
    )
    test_ds = tfds.load(
        "imdb_reviews", split="test", as_supervised=True, shuffle_files=False
    )

    def convert(dataset, prefix):
        rows = []
        for index, (text, label) in enumerate(tfds.as_numpy(dataset)):
            decoded = text.decode("utf-8")
            rows.append({
                "id": f"{prefix}_{index:05d}",
                "text": decoded,
                "label": int(label),
                "hash": text_hash(decoded),
            })
        return rows

    return convert(train_ds, "train"), convert(test_ds, "test")


def remove_duplicates(train_rows: list[dict], test_rows: list[dict]):
    """Keep first training occurrence and remove train-overlapping test rows."""
    seen = set()
    unique_train = []
    within_train_removed = 0
    for row in train_rows:
        if row["hash"] in seen:
            within_train_removed += 1
            continue
        seen.add(row["hash"])
        unique_train.append(row)

    unique_test = []
    within_test_seen = set()
    within_test_removed = 0
    cross_split_removed = 0
    for row in test_rows:
        if row["hash"] in seen:
            cross_split_removed += 1
            continue
        if row["hash"] in within_test_seen:
            within_test_removed += 1
            continue
        within_test_seen.add(row["hash"])
        unique_test.append(row)

    report = {
        "within_train_duplicates_removed": within_train_removed,
        "within_test_duplicates_removed": within_test_removed,
        "train_test_overlaps_removed_from_test": cross_split_removed,
    }
    return unique_train, unique_test, report


def split_data(train_rows: list[dict], dev_fraction: float = 0.2):
    indexes = np.arange(len(train_rows))
    labels = np.array([row["label"] for row in train_rows])
    train_index, dev_index = train_test_split(
        indexes,
        test_size=dev_fraction,
        random_state=SEED,
        stratify=labels,
    )
    return ([train_rows[i] for i in train_index],
            [train_rows[i] for i in dev_index])


def fields(rows: list[dict]):
    return ([row["text"] for row in rows],
            np.array([row["label"] for row in rows], dtype=int))


def fit_system(train_rows, dev_rows, ngram_range):
    train_text, train_y = fields(train_rows)
    dev_text, dev_y = fields(dev_rows)
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        token_pattern=TOKEN_PATTERN,
        stop_words=None,
        ngram_range=ngram_range,
        min_df=2,
        max_df=0.98,
        max_features=100_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    train_x = vectorizer.fit_transform(train_text)
    dev_x = vectorizer.transform(dev_text)

    trials = []
    best = None
    for c_value in C_GRID:
        model = LogisticRegression(
            C=c_value,
            max_iter=1000,
            solver="liblinear",
            random_state=SEED,
        )
        model.fit(train_x, train_y)
        predictions = model.predict(dev_x)
        score = f1_score(dev_y, predictions, average="macro")
        trials.append({"C": c_value, "dev_macro_f1": float(score)})
        candidate = (score, -c_value, model)
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    return vectorizer, best[2], trials


def metrics(y_true, predictions):
    return {
        "macro_f1": float(f1_score(y_true, predictions, average="macro")),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "confusion_matrix": confusion_matrix(y_true, predictions).tolist(),
    }


def paired_bootstrap_accuracy(y, proposed, baseline, iterations=5000, seed=SEED):
    rng = np.random.default_rng(seed)
    indexes = np.arange(len(y))
    differences = np.empty(iterations)
    for iteration in range(iterations):
        sample = rng.choice(indexes, size=len(indexes), replace=True)
        differences[iteration] = (
            np.mean(proposed[sample] == y[sample])
            - np.mean(baseline[sample] == y[sample])
        )
    return {
        "resampling_unit": "test document in the predefined negation subset",
        "iterations": iterations,
        "accuracy_difference": float(np.mean(proposed == y) - np.mean(baseline == y)),
        "percentile_95_ci": [
            float(np.quantile(differences, 0.025)),
            float(np.quantile(differences, 0.975)),
        ],
    }


def save_csv(path: Path, header: list[str], rows: list[list]):
    import csv
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def save_figures(output_dir: Path, result: dict):
    names = ["Unigram", "Unigram + bigram"]
    overall = [result["baseline"]["test_overall"]["macro_f1"],
               result["proposed"]["test_overall"]["macro_f1"]]
    negated = [result["baseline"]["test_negation"]["macro_f1"],
               result["proposed"]["test_negation"]["macro_f1"]]
    x = np.arange(2)
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x - width / 2, overall, width, label="All test reviews")
    ax.bar(x + width / 2, negated, width, label="Negation subset")
    ax.set_ylabel("Macro F1")
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("IMDb sentiment classification")
    fig.tight_layout()
    fig.savefig(output_dir / "macro_f1_comparison.png", dpi=180)
    plt.close(fig)


def main(output_dir: Path):
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_source, test_rows = load_imdb()
    train_source, test_rows, duplicate_report = remove_duplicates(train_source, test_rows)
    train_rows, dev_rows = split_data(train_source)

    train_text, train_y = fields(train_rows)
    dev_text, dev_y = fields(dev_rows)
    test_text, test_y = fields(test_rows)
    negation_mask = np.array([contains_negation(text) for text in test_text])
    if not negation_mask.any():
        raise RuntimeError("The predefined negation subset is unexpectedly empty")

    systems = {
        "baseline": (1, 1),
        "proposed": (1, 2),
    }
    fitted = {}
    result = {
        "experimental_question": (
            "Does unigram+bigram TF-IDF improve logistic-regression sentiment "
            "classification on a predefined IMDb negation subset versus unigram TF-IDF?"
        ),
        "meaningful_effect_threshold": (
            "A negation-subset macro-F1 increase of at least 0.01 is treated as "
            "practically meaningful; improvement is not required for credit."
        ),
        "negation_definition": (
            "Case-insensitive token match for no, not, never, neither, nor, cannot, "
            "or a preserved contraction ending in n't."
        ),
        "split_sizes": {
            "train": len(train_rows), "development": len(dev_rows), "test": len(test_rows),
            "negation_test": int(negation_mask.sum()),
        },
        "duplicate_check": duplicate_report,
        "seed": SEED,
    }

    for name, ngrams in systems.items():
        vectorizer, model, trials = fit_system(train_rows, dev_rows, ngrams)
        dev_predictions = model.predict(vectorizer.transform(dev_text))
        test_predictions = model.predict(vectorizer.transform(test_text))
        result[name] = {
            "ngram_range": list(ngrams),
            "vocabulary_size": len(vectorizer.vocabulary_),
            "development_trials": trials,
            "selected_C": float(model.C),
            "development": metrics(dev_y, dev_predictions),
            "test_overall": metrics(test_y, test_predictions),
            "test_negation": metrics(test_y[negation_mask], test_predictions[negation_mask]),
        }
        fitted[name] = (vectorizer, model, test_predictions)
        joblib.dump(vectorizer, output_dir / f"{name}_vectorizer.joblib")
        joblib.dump(model, output_dir / f"{name}_model.joblib")

    baseline_predictions = fitted["baseline"][2]
    proposed_predictions = fitted["proposed"][2]
    result["negation_macro_f1_difference"] = (
        result["proposed"]["test_negation"]["macro_f1"]
        - result["baseline"]["test_negation"]["macro_f1"]
    )
    result["paired_bootstrap"] = paired_bootstrap_accuracy(
        test_y[negation_mask],
        proposed_predictions[negation_mask],
        baseline_predictions[negation_mask],
    )

    prediction_rows = []
    disagreements = []
    for row, gold, base, proposed, is_negated in zip(
        test_rows, test_y, baseline_predictions, proposed_predictions, negation_mask
    ):
        prediction_rows.append([row["id"], gold, base, proposed, int(is_negated)])
        if base != proposed:
            disagreements.append([
                row["id"], gold, base, proposed, int(is_negated),
                row["text"].replace("\n", " ")[:1000],
            ])

    save_csv(
        output_dir / "predictions.csv",
        ["id", "gold", "baseline_prediction", "proposed_prediction", "negation_subset"],
        prediction_rows,
    )
    save_csv(
        output_dir / "disagreement_examples.csv",
        ["id", "gold", "baseline_prediction", "proposed_prediction", "negation_subset", "text"],
        disagreements,
    )
    (output_dir / "negation_test_ids.txt").write_text(
        "\n".join(row["id"] for row, flag in zip(test_rows, negation_mask) if flag) + "\n",
        encoding="utf-8",
    )

    result["saved_disagreements"] = len(disagreements)
    result["runtime_seconds"] = float(time.perf_counter() - started)
    result["environment"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "platform": platform.platform(),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    save_figures(output_dir, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    main(args.output_dir)

