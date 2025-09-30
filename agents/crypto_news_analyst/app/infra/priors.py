import yaml, os
def load_domain_priors(path: str) -> dict[str,float]:
    if not os.path.exists(path): return {}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or []
    return {row["domain"]: float(row["prior"]) for row in data}
