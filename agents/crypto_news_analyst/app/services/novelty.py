def similarity_max(sim_scores: list[float]) -> float:
    return max(sim_scores) if sim_scores else 0.0

def novelty_weight(sim_max: float, threshold: float) -> float:
    return 1.0 if sim_max < threshold else 0.5
