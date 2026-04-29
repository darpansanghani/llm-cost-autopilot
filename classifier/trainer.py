"""
Train the classifier on the labeled dataset.
Also exports a retrain() function used by the weekly feedback loop.

Run directly: python -m classifier.trainer
"""
import pickle
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from classifier.dataset import get_seed_dataset
from classifier.extractor import extract_features, features_to_vector


ARTIFACTS_DIR = Path("classifier/artifacts")
MODEL_PATH = ARTIFACTS_DIR / "complexity_classifier.pkl"


def train(extra_examples: list[dict] | None = None) -> dict:
    """
    Train the classifier on the seed dataset + any accumulated feedback examples.
    Returns a dict with accuracy and classification report.
    """
    ARTIFACTS_DIR.mkdir(exist_ok=True, parents=True)

    dataset = get_seed_dataset()
    X = [features_to_vector(extract_features(ex.prompt)) for ex in dataset]
    y = [ex.tier for ex in dataset]

    # Inject feedback-loop examples if provided
    if extra_examples:
        for ex in extra_examples:
            X.append(features_to_vector(extract_features(ex["prompt"])))
            y.append(ex["tier"])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Random forest tends to generalize better than logistic regression here
    # because the relationship between features and tier isn't strictly linear
    clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    accuracy = report["accuracy"]

    print(f"Classifier accuracy: {accuracy:.3f}")
    print(classification_report(y_test, y_pred, target_names=["Tier 1", "Tier 2", "Tier 3"]))

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)

    print(f"Model saved to {MODEL_PATH}")
    return {"accuracy": accuracy, "report": report}


if __name__ == "__main__":
    train()
