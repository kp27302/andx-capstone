"""Statistical Feature Selection for Transformer-GRU Model
Robust feature selection using multiple statistical tests and validation methods.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import (
    mutual_info_regression,
    f_regression,
    SelectKBest
)
from sklearn.preprocessing import StandardScaler
from typing import List, Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class FeatureSelector:
    """
    Statistical feature selector for time series data.
    Tests features for significance before adding to model.
    """
    
    def __init__(
        self,
        min_correlation: float = 0.1,
        min_mutual_info: float = 0.05,
        max_pvalue: float = 0.05,
        min_features: int = 0,
        max_features: Optional[int] = None
    ):
        """
        Args:
            min_correlation: Minimum absolute correlation with target
            min_mutual_info: Minimum mutual information score
            max_pvalue: Maximum p-value for statistical significance
            min_features: Minimum number of features to select
            max_features: Maximum number of features to select (None = no limit)
        """
        self.min_correlation = min_correlation
        self.min_mutual_info = min_mutual_info
        self.max_pvalue = max_pvalue
        self.min_features = min_features
        self.max_features = max_features
        self.selected_features_ = []
        self.feature_scores_ = {}
    
    def _test_correlation(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Test Pearson correlation between features and target"""
        correlations = {}
        for col in X.columns:
            try:
                # Remove NaN values for correlation calculation
                mask = ~(X[col].isna() | y.isna())
                if mask.sum() < 10:  # Need at least 10 samples
                    correlations[col] = 0.0
                    continue
                
                x_vals = X[col].values[mask]
                y_vals = y.values[mask]
                
                # Calculate correlation and p-value
                corr, pvalue = stats.pearsonr(x_vals, y_vals)
                
                # Store absolute correlation (we care about strength, not direction)
                correlations[col] = abs(corr) if not np.isnan(corr) else 0.0
            except Exception as e:
                correlations[col] = 0.0
        
        return correlations
    
    def _test_mutual_information(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Test mutual information between features and target"""
        mi_scores = {}
        
        for col in X.columns:
            try:
                # Remove NaN values
                mask = ~(X[col].isna() | y.isna())
                if mask.sum() < 10:  # Need at least 10 samples
                    mi_scores[col] = 0.0
                    continue
                
                x_vals = X[col].values[mask].reshape(-1, 1)
                y_vals = y.values[mask]
                
                # Check for constant values (variance = 0)
                if np.var(x_vals) == 0 or np.var(y_vals) == 0:
                    mi_scores[col] = 0.0
                    continue
                
                # Calculate mutual information for single feature
                mi = mutual_info_regression(x_vals, y_vals, random_state=42)
                mi_scores[col] = mi[0] if not np.isnan(mi[0]) else 0.0
            except Exception as e:
                # If MI calculation fails for this feature, set to 0
                mi_scores[col] = 0.0
        
        return mi_scores
    
    def _test_f_statistic(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Tuple[float, float]]:
        """Test F-statistic and p-values for features"""
        f_stats = {}
        
        for col in X.columns:
            try:
                # Remove NaN values
                mask = ~(X[col].isna() | y.isna())
                if mask.sum() < 10:  # Need at least 10 samples
                    f_stats[col] = (0.0, 1.0)
                    continue
                
                x_vals = X[col].values[mask].reshape(-1, 1)
                y_vals = y.values[mask]
                
                # Check for constant values (variance = 0)
                if np.var(x_vals) == 0:
                    f_stats[col] = (0.0, 1.0)
                    continue
                
                # Calculate F-statistics for single feature
                f_scores, p_values = f_regression(x_vals, y_vals)
                
                f_stat = f_scores[0] if not np.isnan(f_scores[0]) else 0.0
                p_val = p_values[0] if not np.isnan(p_values[0]) else 1.0
                f_stats[col] = (f_stat, p_val)
            except Exception as e:
                # If F-test fails for this feature, return zeros and high p-value
                f_stats[col] = (0.0, 1.0)
        
        return f_stats
    
    def _test_stationarity(self, X: pd.DataFrame) -> Dict[str, bool]:
        """Test if features are stationary (ADF test)"""
        stationarity = {}
        
        # Try to import statsmodels, fallback to simple variance test if not available
        try:
            from statsmodels.tsa.stattools import adfuller
            use_adf = True
        except ImportError:
            use_adf = False
        
        for col in X.columns:
            try:
                series = X[col].dropna()
                if len(series) < 10:
                    stationarity[col] = False
                    continue
                
                if use_adf:
                    # Augmented Dickey-Fuller test
                    result = adfuller(series)
                    p_value = result[1]
                    # Feature is stationary if p-value < 0.05
                    stationarity[col] = p_value < 0.05
                else:
                    # Fallback: simple variance-based test (less robust but doesn't require statsmodels)
                    # Check if variance is relatively stable (coefficient of variation < threshold)
                    if series.std() > 0:
                        cv = series.std() / abs(series.mean()) if series.mean() != 0 else series.std()
                        stationarity[col] = cv < 2.0  # Arbitrary threshold
                    else:
                        stationarity[col] = False
            except Exception:
                stationarity[col] = False
        
        return stationarity
    
    def _calculate_composite_score(
        self,
        correlations: Dict[str, float],
        mi_scores: Dict[str, float],
        f_stats: Dict[str, Tuple[float, float]],
        stationarity: Dict[str, bool]
    ) -> Dict[str, float]:
        """Calculate composite score for feature ranking"""
        composite_scores = {}
        
        for col in correlations.keys():
            # Normalize scores to [0, 1]
            corr_norm = min(correlations[col], 1.0)
            mi_norm = min(mi_scores[col] / 0.5, 1.0) if mi_scores[col] > 0 else 0.0
            f_stat, p_val = f_stats[col]
            f_norm = min(f_stat / 100.0, 1.0) if f_stat > 0 else 0.0
            
            # P-value penalty (lower p-value = better)
            p_penalty = 1.0 - min(p_val / self.max_pvalue, 1.0)
            
            # Stationarity bonus
            stat_bonus = 0.1 if stationarity.get(col, False) else 0.0
            
            # Composite score: weighted combination
            composite = (
                0.3 * corr_norm +      # Correlation weight
                0.3 * mi_norm +        # Mutual information weight
                0.2 * f_norm +         # F-statistic weight
                0.15 * p_penalty +     # P-value weight
                0.05 * stat_bonus      # Stationarity bonus
            )
            
            composite_scores[col] = composite
        
        return composite_scores
    
    def _remove_redundant_features(
        self,
        X: pd.DataFrame,
        correlations: Dict[str, float],
        max_correlation: float = 0.99
    ) -> List[str]:
        """
        Remove redundant features with very high correlation to target or to each other.
        
        Args:
            X: Feature dataframe
            correlations: Correlation scores with target
            max_correlation: Maximum allowed correlation (features with higher correlation are removed)
        
        Returns:
            List of non-redundant feature names
        """
        # Remove features with perfect/near-perfect correlation to target (likely data leakage)
        # These are features that are essentially the same as the target
        non_redundant = []
        removed_perfect = []
        
        for col in X.columns:
            corr = correlations.get(col, 0.0)
            if corr >= max_correlation:
                removed_perfect.append(col)
            else:
                non_redundant.append(col)
        
        if removed_perfect:
            print(f"\nRemoved {len(removed_perfect)} features with correlation ≥ {max_correlation} (likely redundant/leakage):")
            for feat in removed_perfect[:10]:  # Show first 10
                print(f"  - {feat} (corr={correlations.get(feat, 0):.3f})")
            if len(removed_perfect) > 10:
                print(f"  ... and {len(removed_perfect) - 10} more")
        
        # Remove features with high inter-correlation (multicollinearity)
        # Keep the feature with highest correlation to target
        to_remove = set()
        if len(non_redundant) > 1:
            # Filter to only numeric columns for correlation calculation
            # Check both dtype and if values can be converted to float
            numeric_features = []
            for f in non_redundant:
                try:
                    if pd.api.types.is_numeric_dtype(X[f]):
                        # Try to convert to float to ensure it's truly numeric
                        pd.to_numeric(X[f], errors='raise')
                        numeric_features.append(f)
                except (ValueError, TypeError):
                    # Skip non-numeric columns
                    continue
            
            if len(numeric_features) > 1:
                try:
                    feature_corr_matrix = X[numeric_features].corr().abs()
                    
                    for i, feat1 in enumerate(numeric_features):
                        if feat1 in to_remove:
                            continue
                        for feat2 in numeric_features[i+1:]:
                            if feat2 in to_remove:
                                continue
                            if feature_corr_matrix.loc[feat1, feat2] >= max_correlation:
                                # Keep the one with higher correlation to target
                                if correlations.get(feat1, 0) >= correlations.get(feat2, 0):
                                    to_remove.add(feat2)
                                else:
                                    to_remove.add(feat1)
                except Exception as e:
                    # If correlation calculation fails, skip multicollinearity check
                    print(f"WARNING: Could not calculate inter-feature correlations: {e}")
                    to_remove = set()
        
        if to_remove:
            # Only remove features that are actually in non_redundant
            to_remove_filtered = [f for f in to_remove if f in non_redundant]
            if to_remove_filtered:
                print(f"\nRemoved {len(to_remove_filtered)} features due to high inter-correlation (multicollinearity):")
                for feat in to_remove_filtered[:10]:  # Show first 10
                    print(f"  - {feat}")
                if len(to_remove_filtered) > 10:
                    print(f"  ... and {len(to_remove_filtered) - 10} more")
                
                non_redundant = [f for f in non_redundant if f not in to_remove_filtered]
        
        return non_redundant
    
    def select_features(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        feature_names: Optional[List[str]] = None,
        remove_redundant: bool = True,
        max_correlation: float = 0.99
    ) -> List[str]:
        """
        Select significant features using multiple statistical tests.
        
        Args:
            X: Feature dataframe
            y: Target series
            feature_names: Optional list of feature names to test
            remove_redundant: Whether to remove redundant features (default: True)
            max_correlation: Maximum allowed correlation for redundancy check (default: 0.99)
        
        Returns:
            List of selected feature names
        """
        if feature_names is None:
            feature_names = list(X.columns)
        
        # Filter to requested features
        X_test = X[feature_names].copy()
        
        print(f"\n{'='*60}")
        print(f"Feature Selection: Testing {len(feature_names)} candidate features")
        print(f"{'='*60}")
        
        # Run statistical tests
        print("Running statistical tests...")
        correlations = self._test_correlation(X_test, y)
        mi_scores = self._test_mutual_information(X_test, y)
        f_stats = self._test_f_statistic(X_test, y)
        stationarity = self._test_stationarity(X_test)
        
        # Debug: Check if tests are working
        mi_nonzero = sum(1 for v in mi_scores.values() if v > 0)
        f_nonzero = sum(1 for (f, p) in f_stats.values() if f > 0)
        if mi_nonzero == 0:
            print("WARNING: All mutual information scores are zero. This may indicate data issues.")
        if f_nonzero == 0:
            print("WARNING: All F-statistics are zero. This may indicate data issues.")
        
        # Remove redundant features (high correlation to target or multicollinearity)
        if remove_redundant:
            print("\nRemoving redundant features...")
            feature_names = self._remove_redundant_features(X_test, correlations, max_correlation)
            X_test = X_test[feature_names]
            # Recalculate correlations after removal
            correlations = {k: v for k, v in correlations.items() if k in feature_names}
            mi_scores = {k: v for k, v in mi_scores.items() if k in feature_names}
            f_stats = {k: v for k, v in f_stats.items() if k in feature_names}
            stationarity = {k: v for k, v in stationarity.items() if k in feature_names}
        
        # Calculate composite scores
        composite_scores = self._calculate_composite_score(
            correlations, mi_scores, f_stats, stationarity
        )
        
        # Filter features by significance criteria
        significant_features = []
        feature_details = []
        
        for col in feature_names:
            if col not in correlations:  # Skip if removed during redundancy check
                continue
            corr = correlations[col]
            mi = mi_scores[col]
            f_stat, p_val = f_stats[col]
            is_stationary = stationarity.get(col, False)
            composite = composite_scores[col]
            
            # Check significance criteria
            is_significant = (
                abs(corr) >= self.min_correlation or
                mi >= self.min_mutual_info or
                (f_stat > 0 and p_val <= self.max_pvalue)
            )
            
            if is_significant:
                significant_features.append(col)
                feature_details.append({
                    'feature': col,
                    'correlation': corr,
                    'mutual_info': mi,
                    'f_statistic': f_stat,
                    'p_value': p_val,
                    'stationary': is_stationary,
                    'composite_score': composite
                })
        
        # Sort by composite score (descending)
        feature_details.sort(key=lambda x: x['composite_score'], reverse=True)
        
        # Apply min/max feature limits
        if self.max_features and len(significant_features) > self.max_features:
            # Take top N by composite score
            significant_features = [
                fd['feature'] for fd in feature_details[:self.max_features]
            ]
        
        if len(significant_features) < self.min_features:
            # If we don't have enough, take top features by score
            all_features_sorted = sorted(
                composite_scores.items(),
                key=lambda x: x[1],
                reverse=True
            )
            significant_features = [
                feat for feat, score in all_features_sorted[:self.min_features]
            ]
        
        # Store results
        self.selected_features_ = significant_features
        self.feature_scores_ = {
            feat: {
                'correlation': correlations[feat],
                'mutual_info': mi_scores[feat],
                'f_statistic': f_stats[feat][0],
                'p_value': f_stats[feat][1],
                'stationary': stationarity.get(feat, False),
                'composite_score': composite_scores[feat]
            }
            for feat in significant_features
        }
        
        # Print results
        print(f"\nSelected {len(significant_features)} significant features:")
        print(f"{'-'*60}")
        print(f"{'Feature':<30} {'Corr':<8} {'MI':<8} {'F-stat':<8} {'P-val':<8} {'Score':<8}")
        print(f"{'-'*60}")
        
        for fd in feature_details[:len(significant_features)]:
            print(
                f"{fd['feature']:<30} "
                f"{fd['correlation']:>6.3f}  "
                f"{fd['mutual_info']:>6.3f}  "
                f"{fd['f_statistic']:>6.2f}  "
                f"{fd['p_value']:>6.4f}  "
                f"{fd['composite_score']:>6.3f}"
            )
        
        print(f"{'='*60}\n")
        
        return significant_features
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance scores as DataFrame"""
        if not self.feature_scores_:
            return pd.DataFrame()
        
        data = []
        for feat, scores in self.feature_scores_.items():
            data.append({
                'feature': feat,
                **scores
            })
        
        return pd.DataFrame(data).sort_values('composite_score', ascending=False)

