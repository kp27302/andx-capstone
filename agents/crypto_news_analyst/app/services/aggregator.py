from statistics import median

def ci95(values: list[float]) -> list[float]:
    if not values:
        return [0.0, 0.0]
    vals = sorted(values)
    n = len(vals)
    lo = vals[max(0, int(0.025*n)-1)]
    hi = vals[min(n-1, int(0.975*n)-1)]
    return [float(lo), float(hi)]
