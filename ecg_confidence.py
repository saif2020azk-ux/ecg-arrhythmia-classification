"""Prediction review flags, not a clinical confidence guarantee."""
import numpy as np

REVIEW_THRESHOLD = 0.8
MINIMUM_MARGIN = 0.2


def review_flags(probabilities):
    values = np.asarray(probabilities)
    if (values.ndim != 2 or values.shape[1] != 5 or not np.isfinite(values).all()
            or np.any(values < 0) or not np.allclose(values.sum(1), 1, atol=1e-5)):
        raise ValueError("Expected finite five-class probability rows.")
    ordered = np.sort(values, axis=1)
    return (ordered[:, -1] < REVIEW_THRESHOLD) | (ordered[:, -1] - ordered[:, -2] < MINIMUM_MARGIN)
