"""User level configurations"""
USER_LEVELS = {
    'beginner': {
        'tone': 'simple',
        'detail_level': 'basic',
        'use_analogies': True,
        'avoid_jargon': True,
        'chart_indicators': ['sma_20', 'sma_50'],
    },
    'intermediate': {
        'tone': 'technical',
        'detail_level': 'moderate',
        'use_analogies': False,
        'avoid_jargon': False,
        'chart_indicators': ['sma_20', 'sma_50', 'rsi', 'macd', 'bb_high', 'bb_low'],
    },
    'expert': {
        'tone': 'advanced',
        'detail_level': 'comprehensive',
        'use_analogies': False,
        'avoid_jargon': False,
        'chart_indicators': ['sma_20', 'sma_50', 'sma_200', 'rsi', 'macd', 'bb_high', 'bb_low', 'atr', 'volume'],
    }
}

