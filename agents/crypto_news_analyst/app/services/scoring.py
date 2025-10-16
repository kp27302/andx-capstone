"""
Hybrid scoring utilities for combining technical and sentiment signals.
"""
from typing import Tuple


def _clip(value: float, min_value: float = -1.0, max_value: float = 1.0) -> float:
    if value is None:
        return 0.0
    if value < min_value:
        return min_value
    if value > max_value:
        return max_value
    return value


def hybrid_sentiment(
    technical_score: float,
    sentiment_score: float,
    weights: Tuple[float, float] = (0.7, 0.3)
) -> float:
    """
    Combine a technical signal and a sentiment signal into a single hybrid score.

    Inputs should be in [-1.0, 1.0], where +1 is strongly bullish and -1 is strongly bearish.
    Weights default to (0.7, 0.3) giving more influence to technicals.

    Returns a float in [-1.0, 1.0].
    """
    w_tech, w_sent = weights
    # Normalize weights to sum to 1 to be robust if custom weights are provided
    total = abs(w_tech) + abs(w_sent)
    if total == 0:
        w_tech, w_sent = 0.5, 0.5
    else:
        w_tech, w_sent = w_tech / total, w_sent / total

    t = _clip(float(technical_score))
    s = _clip(float(sentiment_score))

    combined = (w_tech * t) + (w_sent * s)
    return _clip(combined)


def hybrid_probability(hybrid_score: float) -> float:
    """
    Map a hybrid score in [-1, 1] to a probability in [0, 1] that the
    next price move is up. Linear mapping for simplicity: p = (x + 1)/2.
    """
    x = _clip(hybrid_score)
    return 0.5 * (x + 1.0)
