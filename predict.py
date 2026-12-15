"""Run inference with the saved proposed IMDb sentiment system."""

from pathlib import Path
import argparse
import joblib


def predict_review(text: str, artifacts: Path = Path("results")) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Review text must be a non-empty string")
    vectorizer = joblib.load(artifacts / "proposed_vectorizer.joblib")
    model = joblib.load(artifacts / "proposed_model.joblib")
    features = vectorizer.transform([text])
    prediction = int(model.predict(features)[0])
    confidence = float(model.predict_proba(features)[0, prediction])
    return {
        "label": "positive" if prediction == 1 else "negative",
        "confidence": confidence,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("--artifacts", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(predict_review(args.text, args.artifacts))

