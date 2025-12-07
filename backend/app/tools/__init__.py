"""CrewAI Tools for Xore Agents"""
from .backtest_tool import (
    backtest_btc,
    backtest_eth,
    backtest_both_assets,
    get_trading_signal
)

__all__ = [
    'backtest_btc',
    'backtest_eth',
    'backtest_both_assets',
    'get_trading_signal'
]

