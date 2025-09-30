def reliability_weight(domain_prior: float, corroboration: float, byline_bonus: float, sensationalism: float) -> float:
    w = 0.6*domain_prior + 0.25*corroboration + 0.1*byline_bonus - 0.15*sensationalism
    return max(0.0, min(1.0, w))
