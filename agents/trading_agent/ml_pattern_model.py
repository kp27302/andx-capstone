"""
ML Pattern Model for Trading Decisions

Learns patterns from technical indicators, on-chain analytics, and news sentiment
to recommend actions (buy/sell/hold). Designed to complement the LLM by providing
structured, data-driven signals and strategy hints.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional

import requests
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight
import joblib


def _safe_div(a: float, b: float, default: float = 0.0) -> float:
    try:
        return float(a) / float(b) if b not in (0, None) else default
    except Exception:
        return default


class FeatureBuilder:
    """Builds a flat, numeric feature vector from market and news data."""

    TECH_KEYS = [
        "sma_20",
        "sma_50",
        "ema_20",
        "rsi_14",
        "macd_line",
        "macd_signal",
        "macd_histogram",
        "bollinger_upper",
        "bollinger_middle",
        "bollinger_lower",
        "stochastic_k",
        "stochastic_d",
        "williams_r",
        "atr",
        "adx",
    ]

    ONCHAIN_WHALE_OPTS = ["low", "medium", "high", "unknown"]
    ONCHAIN_FLOW_OPTS = ["inflow", "outflow", "neutral", "unknown"]
    TREND_DIR_OPTS = ["bullish", "bearish", "neutral"]
    RISK_LEVEL_OPTS = ["low", "medium", "high"]
    SENTIMENT_OPTS = ["bullish", "bearish", "neutral"]

    @staticmethod
    def build_feature_dict(market_data: Dict[str, Any], news_data: Dict[str, Any]) -> Dict[str, float]:
        td = market_data.get("technical_indicators", {})
        current_price = float(market_data.get("current_price", 0.0) or 0.0)

        # Extract technicals safely
        features: Dict[str, float] = {}

        def get_td(key: str) -> float:
            return float(td.get(key, 0.0) or 0.0)

        for key in FeatureBuilder.TECH_KEYS:
            features[f"tech_{key}"] = get_td(key)

        # Price relative to MAs and Bollinger position
        sma20 = get_td("sma_20")
        sma50 = get_td("sma_50")
        boll_up = get_td("bollinger_upper")
        boll_mid = get_td("bollinger_middle")
        boll_low = get_td("bollinger_lower")

        features["price_over_sma20"] = _safe_div(current_price, sma20)
        features["price_over_sma50"] = _safe_div(current_price, sma50)
        features["sma20_over_sma50"] = _safe_div(sma20, sma50)

        bb_range = max(1e-9, (boll_up - boll_low))
        features["bollinger_pos"] = (current_price - boll_low) / bb_range

        # Trend and risk
        trend = market_data.get("trend_analysis", {})
        risk = market_data.get("risk_assessment", {})
        features.update(
            {
                "trend_confidence": float(trend.get("confidence", 0.0) or 0.0),
                "trend_strength": float(trend.get("strength", 0.0) or 0.0),
                "risk_score": float(risk.get("score", 0.0) or 0.0),
            }
        )

        # One-hot for categorical trend/risk
        dir_cat = (trend.get("direction") or "neutral").lower()
        for opt in FeatureBuilder.TREND_DIR_OPTS:
            features[f"trend_dir_{opt}"] = 1.0 if dir_cat == opt else 0.0

        risk_cat = (risk.get("level") or "medium").lower()
        for opt in FeatureBuilder.RISK_LEVEL_OPTS:
            features[f"risk_level_{opt}"] = 1.0 if risk_cat == opt else 0.0

        # On-chain features
        onchain = market_data.get("onchain_analytics", {})
        whale = (onchain.get("whale_movements", {}).get("whale_activity") or "unknown").lower()
        flow = (onchain.get("exchange_flows", {}).get("net_flow") or "unknown").lower()
        health = float(onchain.get("network_health", {}).get("health_score", 0.0) or 0.0)

        for opt in FeatureBuilder.ONCHAIN_WHALE_OPTS:
            features[f"whales_{opt}"] = 1.0 if whale == opt else 0.0
        for opt in FeatureBuilder.ONCHAIN_FLOW_OPTS:
            features[f"flow_{opt}"] = 1.0 if flow == opt else 0.0
        features["network_health"] = health

        # News sentiment
        sentiment = (news_data.get("sentiment", "neutral") or "neutral").lower()
        for opt in FeatureBuilder.SENTIMENT_OPTS:
            features[f"news_sent_{opt}"] = 1.0 if sentiment == opt else 0.0
        features["news_impact"] = float(news_data.get("impact_score", 50.0) or 50.0)
        features["news_confidence"] = float(news_data.get("confidence", 0.5) or 0.5)
        features["news_reliability"] = float(news_data.get("reliability_score", 0.5) or 0.5)

        # Liquidity/market context
        features["market_cap"] = float(market_data.get("market_cap", 0.0) or 0.0)
        features["volume_24h"] = float(market_data.get("volume_24h", 0.0) or 0.0)
        features["price_change_24h"] = float(market_data.get("price_change_24h", 0.0) or 0.0)

        return features


@dataclass
class PatternPrediction:
    action: str  # buy/sell/hold
    confidence: float  # 0-100
    probabilities: Dict[str, float]
    top_features: List[Tuple[str, float]]
    recommended_strategies: List[str]


class PatternModel:
    """
    Supervised classifier that learns to map engineered features to actions.

    Training uses the Market Agent's ensemble recommendation as a teacher label
    across multiple lookback windows to approximate robust supervision.
    """

    def __init__(
        self,
        market_agent_url: str = "http://localhost:8000",
        news_agent_url: str = "http://localhost:8001",
        model_dir: str = "./model_assets",
        model_name: str = "pattern_model.joblib",
    ):
        self.market_agent_url = market_agent_url.rstrip("/")
        self.news_agent_url = news_agent_url.rstrip("/")
        self.model_dir = model_dir
        self.model_path = os.path.join(self.model_dir, model_name)
        self.model: Optional[RandomForestClassifier] = None
        self.feature_names: List[str] = []
        self.classes_: List[str] = ["sell", "hold", "buy"]
        self.status: Dict[str, Any] = {"trained": False, "last_trained_at": None, "report": None}

        os.makedirs(self.model_dir, exist_ok=True)
        self._maybe_load()

    # -------------------------
    # Persistence
    # -------------------------
    def _maybe_load(self) -> None:
        if os.path.exists(self.model_path):
            try:
                payload = joblib.load(self.model_path)
                self.model = payload["model"]
                self.feature_names = payload["feature_names"]
                self.classes_ = payload.get("classes_", self.classes_)
                self.status.update({"trained": True, "last_trained_at": payload.get("last_trained_at")})
            except Exception:
                # Ignore load failure; caller can retrain
                self.model = None

    def _save(self, report: Optional[str] = None) -> None:
        joblib.dump(
            {
                "model": self.model,
                "feature_names": self.feature_names,
                "classes_": self.classes_,
                "last_trained_at": time.time(),
                "report": report or self.status.get("report"),
            },
            self.model_path,
        )

    # -------------------------
    # Training data collection
    # -------------------------
    def _fetch_news(self, coin: str) -> Dict[str, Any]:
        try:
            resp = requests.get(
                f"{self.news_agent_url}/sentiment",
                params={"coin_type": coin, "time_range": "24h"},
                timeout=30,
            )
            if resp.status_code == 200:
                data = resp.json()
                return {
                    "sentiment": data.get("sentiment", "neutral"),
                    "impact_score": float(data.get("confidence", 0.5) or 0.5) * 100.0,
                    "confidence": float(data.get("confidence", 0.5) or 0.5),
                    "reliability_score": float(data.get("reliability_score", 0.5) or 0.5),
                }
        except Exception:
            pass
        return {"sentiment": "neutral", "impact_score": 50.0, "confidence": 0.5, "reliability_score": 0.5}

    def _fetch_market(self, coin: str, days: int) -> Dict[str, Any]:
        resp = requests.get(f"{self.market_agent_url}/analyze/{coin}", params={"days": days}, timeout=60)
        if resp.status_code == 200:
            return resp.json()
        raise RuntimeError(f"Market analysis failed for {coin} (days={days}): HTTP {resp.status_code}")

    def _build_row(self, coin: str, days: int) -> Tuple[Dict[str, float], str, float]:
        market = self._fetch_market(coin, days)
        news = self._fetch_news(coin)

        features = FeatureBuilder.build_feature_dict(market, news)

        reco = (market.get("recommendation") or {})
        label = str(reco.get("action", "hold")).lower()
        conf = float(reco.get("confidence", 50.0) or 50.0)
        return features, label, conf

    def build_training_data(self, coins: List[str], days_list: List[int]) -> Tuple[pd.DataFrame, pd.Series, np.ndarray]:
        rows: List[Dict[str, float]] = []
        labels: List[str] = []
        weights: List[float] = []

        for coin in coins:
            for days in days_list:
                try:
                    x, y, conf = self._build_row(coin, days)
                    rows.append(x)
                    labels.append(y)
                    weights.append(max(0.1, conf / 100.0))
                except Exception:
                    # Skip failures to keep training robust
                    continue

        if not rows:
            raise RuntimeError("No training data could be collected")

        df = pd.DataFrame(rows)
        # Ensure stable column order
        df = df.reindex(sorted(df.columns), axis=1)
        y = pd.Series(labels)
        w = np.asarray(weights, dtype=float)
        return df, y, w

    # -------------------------
    # Train/Evaluate
    # -------------------------
    def train(
        self,
        coins: List[str],
        days_list: Optional[List[int]] = None,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        days_list = days_list or [30, 60, 90, 120, 180]
        X, y, sample_weights = self.build_training_data(coins, days_list)

        self.feature_names = list(X.columns)

        # Compute class weights to reduce bias
        unique_classes = np.unique(y)
        class_weight = None
        try:
            class_weight_values = compute_class_weight(class_weight="balanced", classes=unique_classes, y=y)
            class_weight = {cls: w for cls, w in zip(unique_classes, class_weight_values)}
        except Exception:
            class_weight = None

        clf = RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=2,
            random_state=random_state,
            class_weight=class_weight,
            n_jobs=-1,
        )

        X_train, X_test, y_train, y_test, w_train, w_test = train_test_split(
            X, y, sample_weights, test_size=test_size, random_state=random_state, stratify=y
        )

        clf.fit(X_train, y_train, sample_weight=w_train)

        # Eval
        y_pred = clf.predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=False)

        self.model = clf
        self.status = {
            "trained": True,
            "last_trained_at": time.time(),
            "report": report,
            "n_train": int(X_train.shape[0]),
            "n_test": int(X_test.shape[0]),
            "feature_count": int(X.shape[1]),
            "class_distribution": y.value_counts().to_dict(),
        }
        self._save(report)

        return {
            "status": "ok",
            "report": report,
            "n_samples": int(X.shape[0]),
            "classes": list(sorted(y.unique())),
        }

    # -------------------------
    # Inference
    # -------------------------
    def is_ready(self) -> bool:
        return self.model is not None and self.status.get("trained", False)

    def _extract_top_features(self, top_k: int = 8) -> List[Tuple[str, float]]:
        if not hasattr(self.model, "feature_importances_"):
            return []
        importances = self.model.feature_importances_
        pairs = list(zip(self.feature_names, importances))
        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs[:top_k]

    def _suggest_strategies(self, features: Dict[str, float]) -> List[str]:
        suggestions: List[str] = []
        rsi = features.get("tech_rsi_14", 50.0)
        adx = features.get("tech_adx", 20.0)
        boll_pos = features.get("bollinger_pos", 0.5)
        sma20_over_sma50 = features.get("sma20_over_sma50", 1.0)
        atr = features.get("tech_atr", 0.0)
        price_over_sma20 = features.get("price_over_sma20", 1.0)

        # Mean reversion: extreme RSI or deep into lower/upper band
        if rsi < 30 or boll_pos < 0.2:
            suggestions.append("mean_reversion_buy_dips")
        if rsi > 70 or boll_pos > 0.8:
            suggestions.append("mean_reversion_sell_rips")

        # Trend following: ADX strong and MA alignment
        if adx > 25 and sma20_over_sma50 > 1.0 and price_over_sma20 > 1.0:
            suggestions.append("trend_following_long")
        if adx > 25 and sma20_over_sma50 < 1.0 and price_over_sma20 < 1.0:
            suggestions.append("trend_following_short")

        # Grid trading: elevated ATR suggests range opportunities
        if atr > 0 and (atr / max(1e-9, features.get("market_cap", 1.0))) < 1e-6:
            suggestions.append("grid_trading_range")

        # DCA in uncertain/neutral scenarios
        if not suggestions:
            suggestions.append("dca_accumulate")

        return suggestions[:3]

    def predict(self, market_data: Dict[str, Any], news_data: Dict[str, Any]) -> PatternPrediction:
        features = FeatureBuilder.build_feature_dict(market_data, news_data)

        if not self.is_ready():
            # Cold path: produce a heuristic signal
            rsi = features.get("tech_rsi_14", 50.0)
            if rsi < 35:
                action = "buy"
                conf = 55.0
            elif rsi > 65:
                action = "sell"
                conf = 55.0
            else:
                action = "hold"
                conf = 50.0
            return PatternPrediction(
                action=action,
                confidence=conf,
                probabilities={"buy": 0.33, "hold": 0.34, "sell": 0.33},
                top_features=[],
                recommended_strategies=self._suggest_strategies(features),
            )

        # Align vector to training feature order
        x_vec = np.array([[features.get(name, 0.0) for name in self.feature_names]], dtype=float)

        proba = self.model.predict_proba(x_vec)[0]
        # Map proba to classes returned by classifier
        clf_classes = list(self.model.classes_)
        prob_map = {str(cls): float(proba[idx]) for idx, cls in enumerate(clf_classes)}

        # Determine action and confidence
        action = max(prob_map.items(), key=lambda kv: kv[1])[0]
        confidence = float(prob_map[action]) * 100.0

        top_feats = self._extract_top_features()
        strategies = self._suggest_strategies(features)

        # Normalize to expected class names
        if action not in ("buy", "sell", "hold"):
            # Graceful fallback mapping
            action = (
                "buy"
                if "buy" in prob_map and prob_map.get("buy", 0) >= max(prob_map.values())
                else ("sell" if "sell" in prob_map and prob_map.get("sell", 0) >= max(prob_map.values()) else "hold")
            )

        return PatternPrediction(
            action=action,
            confidence=round(confidence, 2),
            probabilities={k: round(v, 4) for k, v in prob_map.items()},
            top_features=top_feats,
            recommended_strategies=strategies,
        )
