import pickle
from pathlib import Path
from functools import lru_cache

from classifier.extractor import extract_features, features_to_vector

MODEL_PATH = Path("classifier/artifacts/complexity_classifier.pkl")


@lru_cache(maxsize=1)
def _load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Classifier model not found at {MODEL_PATH}. "
            "Run 'python -m classifier.trainer' first."
        )
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def predict_tier(prompt: str) -> int:
    """Returns 1, 2, or 3 — the predicted complexity tier for this prompt."""
    model = _load_model()
    features = features_to_vector(extract_features(prompt))
    return int(model.predict([features])[0])


def predict_tier_with_confidence(prompt: str) -> tuple[int, float]:
    """Returns (tier, confidence) where confidence is the max class probability."""
    model = _load_model()
    features = features_to_vector(extract_features(prompt))
    proba = model.predict_proba([features])[0]
    tier = int(model.classes_[proba.argmax()])
    return tier, float(proba.max())
