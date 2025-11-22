"""Data quality validation and anomaly detection"""
import pandas as pd
import numpy as np
from typing import Dict, List
from datetime import datetime

class DataValidator:
    """Validate data quality and detect anomalies"""
    
    def __init__(self):
        self.validation_rules = {
            'price_range': (0.01, 1000000),  # Reasonable price range
            'volume_min': 0,
            'change_max_pct': 50,  # Max 50% change in one period
            'missing_threshold': 0.05,  # Max 5% missing data
            'outlier_zscore': 3.0,  # Z-score threshold for outliers
        }
        self.validation_history = []
    
    def validate_market_data(self, df: pd.DataFrame) -> Dict:
        """Comprehensive market data validation"""
        if df.empty:
            return {
                'valid': False,
                'issues': [{'type': 'empty_data', 'severity': 'high'}],
                'warnings': [],
                'quality_score': 0.0
            }
        
        issues = []
        warnings = []
        
        # 1. Check for missing values
        missing_pct = df.isnull().sum() / len(df)
        high_missing = missing_pct[missing_pct > self.validation_rules['missing_threshold']]
        if len(high_missing) > 0:
            issues.append({
                'type': 'high_missing_data',
                'columns': high_missing.to_dict(),
                'severity': 'high',
                'recommendation': 'Consider data imputation or source verification'
            })
        
        # 2. Check price ranges
        if 'close' in df.columns:
            price_min, price_max = df['close'].min(), df['close'].max()
            price_range = self.validation_rules['price_range']
            
            if price_min < price_range[0]:
                issues.append({
                    'type': 'price_too_low',
                    'value': price_min,
                    'threshold': price_range[0],
                    'severity': 'high'
                })
            
            if price_max > price_range[1]:
                issues.append({
                    'type': 'price_too_high',
                    'value': price_max,
                    'threshold': price_range[1],
                    'severity': 'high'
                })
        
        # 3. Check for extreme price changes (potential data errors)
        if 'close' in df.columns:
            pct_change = df['close'].pct_change().abs()
            extreme_changes = pct_change[pct_change > self.validation_rules['change_max_pct'] / 100]
            
            if len(extreme_changes) > 0:
                warnings.append({
                    'type': 'extreme_price_changes',
                    'count': len(extreme_changes),
                    'max_change_pct': pct_change.max() * 100,
                    'threshold_pct': self.validation_rules['change_max_pct'],
                    'severity': 'medium',
                    'indices': extreme_changes.index.tolist()[:10]  # First 10
                })
        
        # 4. Check for duplicates
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            warnings.append({
                'type': 'duplicate_rows',
                'count': duplicates,
                'severity': 'low',
                'recommendation': 'Remove duplicate entries'
            })
        
        # 5. Check data continuity (gaps in time series)
        if isinstance(df.index, pd.DatetimeIndex) and len(df) > 1:
            time_diffs = df.index.to_series().diff().dropna()
            if len(time_diffs) > 0:
                expected_freq = time_diffs.mode()[0] if len(time_diffs.mode()) > 0 else time_diffs.median()
                gaps = time_diffs[time_diffs > expected_freq * 2]  # Gaps > 2x expected
                
                if len(gaps) > 0:
                    warnings.append({
                        'type': 'time_gaps',
                        'count': len(gaps),
                        'expected_freq': str(expected_freq),
                        'severity': 'medium',
                        'gap_times': gaps.index.tolist()[:5]  # First 5
                    })
        
        # 6. Check for outliers using Z-score
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col in ['close', 'high', 'low', 'open']:
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                outliers = z_scores[z_scores > self.validation_rules['outlier_zscore']]
                
                if len(outliers) > len(df) * 0.01:  # More than 1% outliers
                    warnings.append({
                        'type': 'outliers_detected',
                        'column': col,
                        'count': len(outliers),
                        'severity': 'medium',
                        'indices': outliers.index.tolist()[:10]  # First 10
                    })
        
        # 7. Check volume consistency
        if 'volume' in df.columns:
            zero_volume = (df['volume'] == 0).sum()
            if zero_volume > len(df) * 0.1:  # More than 10% zero volume
                warnings.append({
                    'type': 'high_zero_volume',
                    'count': zero_volume,
                    'percentage': (zero_volume / len(df)) * 100,
                    'severity': 'low'
                })
        
        quality_score = self._calculate_quality_score(issues, warnings, len(df))
        
        validation_result = {
            'valid': len(issues) == 0,
            'issues': issues,
            'warnings': warnings,
            'quality_score': quality_score,
            'data_points': len(df),
            'columns': list(df.columns),
            'date_range': {
                'start': df.index[0].isoformat() if isinstance(df.index, pd.DatetimeIndex) else None,
                'end': df.index[-1].isoformat() if isinstance(df.index, pd.DatetimeIndex) else None
            }
        }
        
        # Store validation history
        self.validation_history.append({
            'timestamp': datetime.now().isoformat(),
            'result': validation_result
        })
        
        return validation_result
    
    def _calculate_quality_score(self, issues: List, warnings: List, data_points: int) -> float:
        """Calculate data quality score (0-1)"""
        if data_points == 0:
            return 0.0
        
        score = 1.0
        
        # Penalize issues (high severity)
        for issue in issues:
            if issue['severity'] == 'high':
                score -= 0.2
            elif issue['severity'] == 'medium':
                score -= 0.1
        
        # Penalize warnings (lower severity)
        for warning in warnings:
            if warning['severity'] == 'medium':
                score -= 0.05
            elif warning['severity'] == 'low':
                score -= 0.02
        
        # Bonus for large datasets
        if data_points > 1000:
            score += 0.05
        
        return max(0.0, min(1.0, score))
    
    def clean_data(self, df: pd.DataFrame, validation_result: Dict) -> tuple:
        """Clean data based on validation results"""
        cleaned_df = df.copy()
        cleaning_actions = []
        
        # 1. Remove duplicates
        initial_len = len(cleaned_df)
        cleaned_df = cleaned_df.drop_duplicates()
        if len(cleaned_df) < initial_len:
            cleaning_actions.append(f'Removed {initial_len - len(cleaned_df)} duplicate rows')
        
        # 2. Handle extreme outliers (cap instead of remove to preserve data)
        if 'close' in cleaned_df.columns:
            q1 = cleaned_df['close'].quantile(0.25)
            q3 = cleaned_df['close'].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 3 * iqr
            upper_bound = q3 + 3 * iqr
            
            outliers_before = ((cleaned_df['close'] < lower_bound) | (cleaned_df['close'] > upper_bound)).sum()
            cleaned_df['close'] = cleaned_df['close'].clip(lower_bound, upper_bound)
            if outliers_before > 0:
                cleaning_actions.append(f'Capped {outliers_before} price outliers')
        
        # 3. Forward fill small gaps (max 3 periods)
        missing_before = cleaned_df.isnull().sum().sum()
        cleaned_df = cleaned_df.fillna(method='ffill', limit=3)
        missing_after = cleaned_df.isnull().sum().sum()
        if missing_before > missing_after:
            cleaning_actions.append(f'Forward filled {missing_before - missing_after} missing values')
        
        # 4. Remove rows with critical missing data
        critical_cols = ['close', 'open', 'high', 'low']
        if all(col in cleaned_df.columns for col in critical_cols):
            before = len(cleaned_df)
            cleaned_df = cleaned_df.dropna(subset=critical_cols)
            if len(cleaned_df) < before:
                cleaning_actions.append(f'Removed {before - len(cleaned_df)} rows with missing critical data')
        
        return cleaned_df, cleaning_actions
    
    def get_validation_summary(self) -> Dict:
        """Get summary of validation history"""
        if not self.validation_history:
            return {'total_validations': 0}
        
        recent = self.validation_history[-10:]  # Last 10 validations
        avg_quality = np.mean([v['result']['quality_score'] for v in recent])
        
        return {
            'total_validations': len(self.validation_history),
            'recent_avg_quality_score': avg_quality,
            'last_validation': self.validation_history[-1] if self.validation_history else None
        }

