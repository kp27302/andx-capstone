from typing import List
from ..schemas.article import Entity, COINS

def weight(entities: List[Entity], target_coin: COINS) -> float:
    if not entities:
        return 0.5
    maxw = 0.0
    for e in entities:
        if target_coin in e.linked_tickers:
            maxw = max(maxw, float(e.salience))
    return maxw if maxw > 0 else 0.4
