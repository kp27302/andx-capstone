#!/usr/bin/env python3
"""
Advanced Trading Agent
Integrates news analysis, market analysis, and AI reasoning for trading decisions
"""

import os, json, time, asyncio
import requests
import psycopg2
from psycopg2.extras import RealDictCursor
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import Dict, List, Optional, Any, Tuple
import warnings
warnings.filterwarnings("ignore")

# DeepSeek imports
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# ==============================
# CONFIGURATION
# ==============================
DEEPSEEK_MODEL_PATH = "/home/ubuntu/andx-capstone/models/DeepSeek-R1-Distill-Llama-8B"
MARKET_AGENT_URL = "http://localhost:8000"
NEWS_AGENT_URL = "http://localhost:8001"  # News agent URL

# Database configuration
DB_CONFIG = {
    "host": "127.0.0.1",
    "database": "andx",
    "user": "kartik",
    "password": "test",
    "port": 5433
}

# Trading parameters
TRADING_PARAMS = {
    "min_confidence": 60,  # Minimum confidence for trading decisions
    "max_risk_tolerance": "medium",  # Maximum risk level to accept
    "position_size_multiplier": {
        "high": 0.1,    # 10% of portfolio for high confidence
        "medium": 0.05, # 5% for medium confidence
        "low": 0.02     # 2% for low confidence
    },
    "supported_coins": ["BTC", "ETH", "SOL", "ADA", "DOGE", "DOT", "MATIC", "AVAX", "LINK", "UNI", "ATOM", "USDT"],
    "auto_analyze_coins": ["BTC", "ETH", "DOGE", "SOL", "ADA", "LINK", "USDT"]  # Coins to analyze on startup
}

# ==============================
# DATABASE SETUP
# ==============================
class DatabaseManager:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.connection = None
        self._init_database()
        self._create_tables()
    
    def _init_database(self):
        """Initialize database connection"""
        try:
            self.connection = psycopg2.connect(**self.config)
            print("✅ Database connection established")
        except Exception as e:
            print(f"❌ Database connection failed: {e}")
            # Try to create database if it doesn't exist
            try:
                conn = psycopg2.connect(
                    host=self.config["host"],
                    user=self.config["user"],
                    password=self.config["password"],
                    port=self.config["port"]
                )
                conn.autocommit = True
                cursor = conn.cursor()
                cursor.execute(f"CREATE DATABASE {self.config['database']}")
                cursor.close()
                conn.close()
                
                # Now connect to the created database
                self.connection = psycopg2.connect(**self.config)
                print("✅ Database created and connection established")
            except Exception as e2:
                print(f"❌ Failed to create database: {e2}")
                raise
    
    def _create_tables(self):
        """Create necessary tables"""
        cursor = self.connection.cursor()
        
        # Trading decisions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trading_decisions (
                id SERIAL PRIMARY KEY,
                coin VARCHAR(10) NOT NULL,
                decision VARCHAR(10) NOT NULL, -- buy, sell, hold
                confidence DECIMAL(5,2) NOT NULL,
                reasoning TEXT NOT NULL,
                news_sentiment VARCHAR(20),
                market_analysis JSONB,
                news_analysis JSONB,
                risk_level VARCHAR(20),
                position_size DECIMAL(5,4),
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                executed BOOLEAN DEFAULT FALSE,
                execution_price DECIMAL(20,8),
                execution_timestamp TIMESTAMP
            )
        """)
        
        # Portfolio tracking table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS portfolio (
                id SERIAL PRIMARY KEY,
                coin VARCHAR(10) NOT NULL,
                amount DECIMAL(20,8) NOT NULL,
                avg_cost DECIMAL(20,8) NOT NULL,
                current_price DECIMAL(20,8),
                current_value DECIMAL(20,8),
                profit_loss DECIMAL(20,8),
                profit_loss_pct DECIMAL(5,2),
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Trading history table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trading_history (
                id SERIAL PRIMARY KEY,
                coin VARCHAR(10) NOT NULL,
                action VARCHAR(10) NOT NULL, -- buy, sell
                amount DECIMAL(20,8) NOT NULL,
                price DECIMAL(20,8) NOT NULL,
                total_value DECIMAL(20,8) NOT NULL,
                decision_id INTEGER REFERENCES trading_decisions(id),
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Performance metrics table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS performance_metrics (
                id SERIAL PRIMARY KEY,
                date DATE NOT NULL,
                total_value DECIMAL(20,8) NOT NULL,
                daily_return DECIMAL(5,4),
                total_return DECIMAL(5,4),
                win_rate DECIMAL(5,2),
                sharpe_ratio DECIMAL(5,4),
                max_drawdown DECIMAL(5,4),
                total_trades INTEGER,
                winning_trades INTEGER,
                losing_trades INTEGER
            )
        """)
        
        self.connection.commit()
        cursor.close()
        print("✅ Database tables created/verified")
    
    def execute_query(self, query: str, params: tuple = None) -> List[Dict]:
        """Execute a query and return results"""
        cursor = self.connection.cursor(cursor_factory=RealDictCursor)
        try:
            cursor.execute(query, params)
            if query.strip().upper().startswith('SELECT'):
                return cursor.fetchall()
            else:
                self.connection.commit()
                return []
        except Exception as e:
            print(f"❌ Query execution failed: {e}")
            self.connection.rollback()
            return []
        finally:
            cursor.close()
    
    def insert_trading_decision(self, decision_data: Dict[str, Any]) -> int:
        """Insert a trading decision and return the ID"""
        query = """
            INSERT INTO trading_decisions 
            (coin, decision, confidence, reasoning, news_sentiment, market_analysis, 
             news_analysis, risk_level, position_size)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
        """
        params = (
            decision_data['coin'],
            decision_data['decision'],
            decision_data['confidence'],
            decision_data['reasoning'],
            decision_data.get('news_sentiment'),
            json.dumps(decision_data.get('market_analysis', {})),
            json.dumps(decision_data.get('news_analysis', {})),
            decision_data.get('risk_level'),
            decision_data.get('position_size')
        )
        result = self.execute_query(query, params)
        return result[0]['id'] if result else None
    
    def update_portfolio(self, coin: str, amount: float, avg_cost: float, current_price: float):
        """Update portfolio for a coin"""
        current_value = amount * current_price
        profit_loss = current_value - (amount * avg_cost)
        profit_loss_pct = (profit_loss / (amount * avg_cost)) * 100 if amount * avg_cost > 0 else 0
        
        # Check if coin exists in portfolio
        existing = self.execute_query(
            "SELECT * FROM portfolio WHERE coin = %s", (coin,)
        )
        
        if existing:
            # Update existing entry
            query = """
                UPDATE portfolio SET 
                amount = %s, avg_cost = %s, current_price = %s, 
                current_value = %s, profit_loss = %s, profit_loss_pct = %s,
                last_updated = CURRENT_TIMESTAMP
                WHERE coin = %s
            """
            params = (amount, avg_cost, current_price, current_value, profit_loss, profit_loss_pct, coin)
        else:
            # Insert new entry
            query = """
                INSERT INTO portfolio 
                (coin, amount, avg_cost, current_price, current_value, profit_loss, profit_loss_pct)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """
            params = (coin, amount, avg_cost, current_price, current_value, profit_loss, profit_loss_pct)
        
        self.execute_query(query, params)
    
    def record_trade(self, trade_data: Dict[str, Any]) -> int:
        """Record a trade execution"""
        query = """
            INSERT INTO trading_history 
            (coin, action, amount, price, total_value, decision_id)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING id
        """
        params = (
            trade_data['coin'],
            trade_data['action'],
            trade_data['amount'],
            trade_data['price'],
            trade_data['total_value'],
            trade_data.get('decision_id')
        )
        result = self.execute_query(query, params)
        return result[0]['id'] if result else None

# ==============================
# DEEPSEEK REASONING ENGINE
# ==============================
class DeepSeekReasoningEngine:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.tokenizer = None
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load DeepSeek model for reasoning"""
        try:
            print("🚀 Loading DeepSeek model for trading reasoning...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            try:
                bnb_config = BitsAndBytesConfig(load_in_8bit=True)
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    device_map="auto",
                    quantization_config=bnb_config
                )
            except:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    device_map="auto"
                )
            
            self.model.eval()
            print("✅ DeepSeek model loaded successfully")
        except Exception as e:
            print(f"❌ Failed to load DeepSeek model: {e}")
            raise
    
    def analyze_trading_opportunity(self, coin: str, market_data: Dict, news_data: Dict) -> Dict[str, Any]:
        """Use DeepSeek to analyze trading opportunity"""
        try:
            prompt = self._build_trading_prompt(coin, market_data, news_data)
            
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(self.model.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=300,
                    do_sample=True,
                    temperature=0.3,  # Lower temperature for more focused output
                    top_p=0.8,
                    top_k=50,
                    repetition_penalty=1.1,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    early_stopping=True
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract decision from response
            decision = self._parse_trading_decision(response)
            return decision
            
        except Exception as e:
            print(f"❌ DeepSeek analysis failed: {e}")
            return {
                "decision": "hold",
                "confidence": 50,
                "reasoning": f"Analysis failed: {str(e)}",
                "risk_level": "high"
            }
    
    def _build_trading_prompt(self, coin: str, market_data: Dict, news_data: Dict) -> str:
        """Build comprehensive trading analysis prompt"""
        
        # Extract key market data
        current_price = market_data.get('current_price', 0)
        price_change = market_data.get('price_change_24h', 0)
        rsi = market_data.get('technical_indicators', {}).get('rsi_14', 50)
        trend = market_data.get('trend_analysis', {}).get('direction', 'neutral')
        risk_level = market_data.get('risk_assessment', {}).get('level', 'medium')
        
        # Extract news sentiment
        news_sentiment = news_data.get('sentiment', 'neutral')
        news_impact = news_data.get('impact_score', 50)
        
        # Extract comprehensive market metrics
        indicators = market_data.get('technical_indicators', {})
        trend_analysis = market_data.get('trend_analysis', {})
        risk_assessment = market_data.get('risk_assessment', {})
        onchain_data = market_data.get('onchain_analytics', {})
        core_pred = market_data.get('core_prediction', {})
        
        prompt = f"""You are an expert cryptocurrency trading analyst. Analyze the following comprehensive data for {coin} and provide a trading recommendation.

=== MARKET PRICE DATA ===
- Current Price: ${current_price:,.2f}
- 24h Change: {price_change:+.2f}%
- Market Cap: ${market_data.get('market_cap', 0):,.0f}
- Volume 24h: ${market_data.get('volume_24h', 0):,.0f}

=== TECHNICAL INDICATORS ===
- RSI (14): {rsi:.1f} {"(Overbought)" if rsi > 70 else "(Oversold)" if rsi < 30 else "(Neutral)"}
- SMA 20: ${indicators.get('sma_20', 0):,.2f}
- SMA 50: ${indicators.get('sma_50', 0):,.2f}
- EMA 20: ${indicators.get('ema_20', 0):,.2f}
- MACD Line: {indicators.get('macd_line', 0):,.2f}
- MACD Signal: {indicators.get('macd_signal', 0):,.2f}
- Bollinger Upper: ${indicators.get('bollinger_upper', 0):,.2f}
- Bollinger Lower: ${indicators.get('bollinger_lower', 0):,.2f}
- Stochastic K: {indicators.get('stochastic_k', 0):.1f}
- Williams %R: {indicators.get('williams_r', 0):.1f}
- ATR: {indicators.get('atr', 0):,.2f}
- ADX: {indicators.get('adx', 0):.1f}

=== TREND ANALYSIS ===
- Direction: {trend}
- Strength: {trend_analysis.get('strength', 0)}
- Signals: {', '.join(trend_analysis.get('signals', []))}
- Confidence: {trend_analysis.get('confidence', 0)}%

=== NEWS SENTIMENT ===
- Sentiment: {news_sentiment.upper()}
- Impact Score: {news_impact}/100
- Confidence: {news_data.get('confidence', 0.5)*100:.1f}%
- Reliability: {news_data.get('reliability_score', 0.5)*100:.1f}%
- Novelty: {news_data.get('novelty_score', 0.5)*100:.1f}%

=== ON-CHAIN ANALYTICS ===
- Whale Activity: {onchain_data.get('whale_movements', {}).get('whale_activity', 'unknown').upper()}
- Exchange Flow: {onchain_data.get('exchange_flows', {}).get('net_flow', 'unknown').upper()}
- Network Health: {onchain_data.get('network_health', {}).get('health_score', 0):.1f}/100
- Volume Spike: {onchain_data.get('whale_movements', {}).get('volume_spike', False)}

=== RISK ASSESSMENT ===
- Risk Level: {risk_level.upper()}
- Risk Score: {risk_assessment.get('score', 0)}/5
- Risk Factors: {', '.join(risk_assessment.get('factors', []))}

=== CORE PREDICTION (Tier-2) ===
- Technical Score: {core_pred.get('technical_score', 0.0)}
- Sentiment Score: {core_pred.get('sentiment_score', 0.0)}
- Weights: Technical={core_pred.get('weights', {}).get('technical', 0.0)}, Sentiment={core_pred.get('weights', {}).get('sentiment', 0.0)}
- Hybrid Score: {core_pred.get('hybrid_score', 0.0)}
- Probability Price Up (next horizon): {core_pred.get('prob_up', 0.5)}

ANALYSIS REQUIREMENTS:
1. PRIORITIZE news sentiment impact on market direction
2. ANALYZE technical indicators for momentum confirmation
3. CONSIDER on-chain metrics for institutional activity
4. ASSESS risk-reward ratio based on volatility
5. WEIGH market cap and volume for liquidity

Provide your trading recommendation in this exact JSON format:

{{
    "decision": "buy",
    "confidence": 75,
    "reasoning": "Strong bullish momentum confirmed by RSI breakout, positive news sentiment driving institutional interest, and healthy on-chain metrics",
    "risk_level": "medium",
    "position_size": "small",
    "timeframe": "short",
    "key_factors": ["News sentiment bullish", "RSI momentum breakout", "Whale accumulation"],
    "stop_loss": {current_price * 0.95:,.2f},
    "take_profit": {current_price * 1.15:,.2f},
    "market_metrics_weight": 0.6,
    "news_sentiment_weight": 0.4
}}

DECISION CRITERIA:
- decision: "buy" (bullish), "sell" (bearish), "hold" (uncertain/neutral)
- confidence: 30-95 (be conservative, prioritize capital preservation)
- reasoning: Focus on news sentiment + key technical confirmations
- risk_level: "low", "medium", "high" based on volatility and news impact
- position_size: "small" (2-5%), "medium" (5-10%), "large" (10-15%)
- timeframe: "short" (1-7 days), "medium" (1-4 weeks), "long" (1-3 months)
- key_factors: 2-3 primary drivers (news sentiment + technical signals)
- stop_loss: Conservative level for risk management
- take_profit: Realistic target based on volatility
- weights: How much to weight market vs news data

Be conservative and prioritize capital preservation. Focus heavily on news sentiment impact."""
        
        return prompt

    def veto_trade(self, coin: str, action: str, core_probability: float, news_sentiment: str, news_confidence: float, risk_level: str) -> Dict[str, Any]:
        """LLM-based veto system. Returns {'veto': 'execute'|'veto', 'reasoning': str}."""
        try:
            prompt = f"""
You are a risk officer. Given a proposed action, core model probability, and current news sentiment, decide whether to EXECUTE or VETO the trade.

CONTEXT:
- Coin: {coin}
- Proposed Action: {action.upper()}
- Core Probability Price Up: {core_probability:.3f}
- News Sentiment: {news_sentiment} (confidence {news_confidence:.2f})
- Risk Level: {risk_level}

Rules:
- If significant negative sentiment with decent confidence and action is BUY, prefer VETO.
- If core probability < 0.55 for BUY or < 0.55 for SELL (directional opposite), prefer VETO.
- If risk level is HIGH and probability < 0.65, prefer VETO.
- Otherwise EXECUTE.

Respond ONLY with JSON:
{{
  "veto": "execute" | "veto",
  "reasoning": "<one-sentence rationale>"
}}
"""
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(self.model.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=120,
                    do_sample=True,
                    temperature=0.2,
                    top_p=0.8,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            import re, json as _json
            m = re.search(r'\{.*\}', response, re.DOTALL)
            if m:
                data = _json.loads(m.group())
                v = str(data.get('veto', 'execute')).lower()
                if v not in ['veto', 'execute']:
                    v = 'execute'
                return {"veto": v, "reasoning": data.get('reasoning', '')}
            return {"veto": "execute", "reasoning": "No structured response; default execute"}
        except Exception as e:
            return {"veto": "execute", "reasoning": f"Veto check failed: {str(e)}"}
    
    def _parse_trading_decision(self, response: str) -> Dict[str, Any]:
        """Parse trading decision from DeepSeek response"""
        try:
            # Clean up the response
            response = response.strip()
            
            # Try to extract JSON from response using multiple patterns
            import re
            
            # Pattern 1: Look for JSON object
            json_patterns = [
                r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}',  # Basic nested braces
                r'\{.*?"decision".*?\}',  # Look for decision field
                r'\{.*?"confidence".*?\}',  # Look for confidence field
            ]
            
            for pattern in json_patterns:
                json_match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
                if json_match:
                    try:
                        json_str = json_match.group()
                        decision = json.loads(json_str)
                        
                        # Validate required fields
                        if "decision" in decision and "confidence" in decision:
                            return {
                                "decision": str(decision.get("decision", "hold")).lower(),
                                "confidence": float(decision.get("confidence", 50)),
                                "reasoning": str(decision.get("reasoning", "AI analysis completed")),
                                "risk_level": str(decision.get("risk_level", "medium")).lower(),
                                "position_size": str(decision.get("position_size", "small")).lower(),
                                "timeframe": str(decision.get("timeframe", "short")).lower(),
                                "key_factors": decision.get("key_factors", []),
                                "stop_loss": decision.get("stop_loss"),
                                "take_profit": decision.get("take_profit"),
                                "market_metrics_weight": decision.get("market_metrics_weight", 0.6),
                                "news_sentiment_weight": decision.get("news_sentiment_weight", 0.4)
                            }
                    except json.JSONDecodeError:
                        continue
            
            # Fallback: Parse from text content
            decision = "hold"
            confidence = 50
            reasoning_parts = []
            
            # Extract decision
            if re.search(r'\b(buy|purchase|long)\b', response, re.IGNORECASE):
                decision = "buy"
                confidence = 65
            elif re.search(r'\b(sell|short|exit)\b', response, re.IGNORECASE):
                decision = "sell"
                confidence = 65
            
            # Extract confidence indicators
            confidence_match = re.search(r'confidence[:\s]*(\d+)', response, re.IGNORECASE)
            if confidence_match:
                confidence = int(confidence_match.group(1))
            
            # Extract risk level
            risk_level = "medium"
            if re.search(r'\b(high|very high|extreme)\b.*risk', response, re.IGNORECASE):
                risk_level = "high"
            elif re.search(r'\b(low|minimal)\b.*risk', response, re.IGNORECASE):
                risk_level = "low"
            
            # Extract reasoning
            if "reasoning" in response.lower():
                reasoning_match = re.search(r'reasoning[:\s]*["\']([^"\']+)["\']', response, re.IGNORECASE)
                if reasoning_match:
                    reasoning_parts.append(reasoning_match.group(1))
            
            # Add context-based reasoning
            if "bullish" in response.lower():
                reasoning_parts.append("Bullish market signals detected")
            if "bearish" in response.lower():
                reasoning_parts.append("Bearish market signals detected")
            if "volatile" in response.lower():
                reasoning_parts.append("High volatility environment")
            
            reasoning = " | ".join(reasoning_parts) if reasoning_parts else "AI analysis based on market data and news sentiment"
            
            return {
                "decision": decision,
                "confidence": min(max(confidence, 30), 95),  # Clamp between 30-95
                "reasoning": reasoning,
                "risk_level": risk_level,
                "position_size": "small" if confidence < 70 else "medium",
                "timeframe": "short"
            }
            
        except Exception as e:
            return {
                "decision": "hold",
                "confidence": 50,
                "reasoning": f"Analysis completed with fallback logic due to parsing complexity",
                "risk_level": "medium",
                "position_size": "small",
                "timeframe": "short"
            }

# ==============================
# EXTERNAL DATA INTEGRATION
# ==============================
class ExternalDataIntegrator:
    def __init__(self, market_url: str, news_url: str):
        self.market_url = market_url
        self.news_url = news_url
    
    def get_market_analysis(self, coin: str, days: int = 7) -> Dict[str, Any]:
        """Get market analysis from market agent"""
        try:
            response = requests.get(f"{self.market_url}/analyze/{coin}?days={days}", timeout=30)
            if response.status_code == 200:
                return response.json()
            else:
                print(f"❌ Market analysis failed for {coin}: HTTP {response.status_code}")
                return {}
        except Exception as e:
            print(f"❌ Market analysis request failed for {coin}: {e}")
            return {}
    
    def get_news_analysis(self, coin: str) -> Dict[str, Any]:
        """Get news analysis from news agent"""
        try:
            # Try the sentiment endpoint with coin parameter
            response = requests.get(f"{self.news_url}/sentiment?coin_type={coin}&time_range=24h", timeout=30)
            if response.status_code == 200:
                data = response.json()
                # New API returns aggregate sentiment + per-item data
                aggregate = data.get("aggregate_sentiment", {})
                results = data.get("data", [])

                dominant = aggregate.get("dominant", "neutral")
                avg_conf = float(aggregate.get("average_confidence", 0.0))

                # Collect recent articles (news only)
                articles = [r for r in results if r.get("type") == "news"]

                # Aggregate reliability and novelty when available
                def _avg(key: str) -> float:
                    vals = [float(r.get(key, 0.0)) for r in results if r.get(key) is not None]
                    return float(sum(vals) / len(vals)) if vals else 0.0

                reliability_avg = _avg("reliability_score")
                novelty_avg = _avg("novelty_score")

                return {
                    "sentiment": dominant,
                    "impact_score": avg_conf * 100.0,
                    "articles": articles,
                    "summary": f"News sentiment analysis for {coin}",
                    "confidence": avg_conf,
                    "reliability_score": reliability_avg,
                    "novelty_score": novelty_avg,
                }
            else:
                print(f"❌ News analysis failed for {coin}: HTTP {response.status_code}")
                return {
                    "sentiment": "neutral",
                    "impact_score": 50,
                    "articles": [],
                    "summary": "No news data available",
                    "confidence": 0.5,
                    "reliability_score": 0.5,
                    "novelty_score": 0.5
                }
        except Exception as e:
            print(f"❌ News analysis request failed for {coin}: {e}")
            return {
                "sentiment": "neutral",
                "impact_score": 50,
                "articles": [],
                "summary": f"News analysis failed: {str(e)}",
                "confidence": 0.5,
                "reliability_score": 0.5,
                "novelty_score": 0.5
            }

# ==============================
# TRADING AGENT MAIN CLASS
# ==============================
class TradingAgent:
    def __init__(self):
        self.db = DatabaseManager(DB_CONFIG)
        self.reasoning_engine = DeepSeekReasoningEngine(DEEPSEEK_MODEL_PATH)
        self.data_integrator = ExternalDataIntegrator(MARKET_AGENT_URL, NEWS_AGENT_URL)
        self.portfolio_value = 100000  # Starting with $100k portfolio
        self.auto_analyze_coins = TRADING_PARAMS["auto_analyze_coins"]
    
    def analyze_and_decide(self, coin: str) -> Dict[str, Any]:
        """Main method to analyze and make trading decision"""
        print(f"🔍 Analyzing {coin} for trading decision...")
        
        # Get market analysis
        market_data = self.data_integrator.get_market_analysis(coin)
        if not market_data:
            return {"error": f"Failed to get market data for {coin}"}
        
        # Get news analysis
        news_data = self.data_integrator.get_news_analysis(coin)

        # Compute core Tier-2 prediction (technical + sentiment hybrid)
        core_prediction = self._compute_core_prediction(market_data, news_data)
        market_data["core_prediction"] = core_prediction
        
        # Use DeepSeek for reasoning
        decision = self.reasoning_engine.analyze_trading_opportunity(coin, market_data, news_data)
        
        # LLM veto system (Tier-3)
        veto = self.reasoning_engine.veto_trade(
            coin=coin,
            action=decision.get("decision", "hold"),
            core_probability=core_prediction.get("prob_up", 0.5),
            news_sentiment=news_data.get("sentiment", "neutral"),
            news_confidence=news_data.get("confidence", 0.0),
            risk_level=decision.get("risk_level", "medium"),
        )
        decision["llm_veto"] = veto
        if veto.get("veto", "execute").lower() == "veto":
            # Convert to HOLD with explicit veto reason
            decision["decision"] = "hold"
            decision["reasoning"] = f"VETO: {veto.get('reasoning', 'Risk agent vetoed the trade')}"

        # Add additional data
        decision.update({
            "coin": coin,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "market_analysis": market_data,
            "news_analysis": news_data,
            "news_sentiment": news_data.get("sentiment", "neutral")
        })
        
        # Calculate position size
        position_size = self._calculate_position_size(decision, market_data)
        decision["position_size"] = position_size

        # Add ATR-based stops/targets if missing
        self._apply_atr_risk_controls(decision, market_data)
        
        # Store decision in database
        decision_id = self.db.insert_trading_decision(decision)
        decision["decision_id"] = decision_id
        
        print(f"✅ Trading decision for {coin}: {decision['decision'].upper()} (Confidence: {decision['confidence']}%)")
        
        return decision
    
    def _calculate_position_size(self, decision: Dict[str, Any], market_data: Dict[str, Any]) -> float:
        """Calculate position size based on confidence, risk, and ATR-based sizing."""
        confidence = decision.get("confidence", 50)
        risk_level = decision.get("risk_level", "medium")
        
        # Adjust position size based on confidence
        if confidence >= 80:
            size_multiplier = TRADING_PARAMS["position_size_multiplier"]["high"]
        elif confidence >= 60:
            size_multiplier = TRADING_PARAMS["position_size_multiplier"]["medium"]
        else:
            size_multiplier = TRADING_PARAMS["position_size_multiplier"]["low"]
        
        # Adjust for risk level
        if risk_level == "high":
            size_multiplier *= 0.5
        elif risk_level == "low":
            size_multiplier *= 1.5

        # ATR-based cap: ensure per-trade risk <= 1% portfolio
        try:
            indicators = (market_data or {}).get("technical_indicators", {})
            atr = float(indicators.get("atr", 0.0))
            price = float((market_data or {}).get("current_price", 0.0))
            if atr > 0 and price > 0:
                atr_multiplier = 2.0
                stop_distance = atr_multiplier * atr
                risk_fraction = 0.01
                f_max_atr = (risk_fraction * price) / max(stop_distance, 1e-9)
                size_multiplier = min(size_multiplier, f_max_atr)
        except Exception:
            pass

        return min(max(size_multiplier, 0.0), 0.2)  # Cap at 20% of portfolio

    def _apply_atr_risk_controls(self, decision: Dict[str, Any], market_data: Dict[str, Any]) -> None:
        """Set ATR-based stop-loss and take-profit if not already present."""
        try:
            indicators = (market_data or {}).get("technical_indicators", {})
            atr = float(indicators.get("atr", 0.0))
            price = float((market_data or {}).get("current_price", 0.0))
            if atr <= 0 or price <= 0:
                return

            atr_mult_sl = 2.0
            atr_mult_tp = 3.0
            action = decision.get("decision", "hold").lower()
            if decision.get("stop_loss") is None or decision.get("take_profit") is None:
                if action == "buy":
                    decision.setdefault("stop_loss", round(price - atr_mult_sl * atr, 2))
                    decision.setdefault("take_profit", round(price + atr_mult_tp * atr, 2))
                elif action == "sell":
                    decision.setdefault("stop_loss", round(price + atr_mult_sl * atr, 2))
                    decision.setdefault("take_profit", round(price - atr_mult_tp * atr, 2))
        except Exception:
            return

    def _map_sentiment_to_score(self, sentiment: str) -> float:
        s = (sentiment or "").strip().lower()
        if s == "positive" or s == "bullish":
            return 1.0
        if s == "negative" or s == "bearish":
            return -1.0
        return 0.0

    def _compute_technical_score(self, market_data: Dict[str, Any]) -> float:
        """Compute a bounded technical score in [-1, 1] from indicators."""
        try:
            indicators = (market_data or {}).get("technical_indicators", {})
            rsi = float(indicators.get("rsi_14", 50.0))
            sma20 = float(indicators.get("sma_20", 0.0))
            sma50 = float(indicators.get("sma_50", 0.0))
            macd_line = float(indicators.get("macd_line", 0.0)) if "macd_line" in indicators else float(indicators.get("macd", (0.0, 0.0, 0.0))[0])
            macd_signal = float(indicators.get("macd_signal", 0.0)) if "macd_signal" in indicators else float(indicators.get("macd", (0.0, 0.0, 0.0))[1])

            # RSI in [-1,1]
            rsi_component = max(-1.0, min(1.0, (rsi - 50.0) / 50.0))

            # SMA crossover
            sma_component = 0.5 if sma20 > sma50 else -0.5

            # MACD alignment
            macd_component = 0.3 if macd_line > macd_signal else -0.3

            raw = 0.6 * rsi_component + 0.25 * sma_component + 0.15 * macd_component
            return max(-1.0, min(1.0, raw))
        except Exception:
            return 0.0

    def _compute_core_prediction(self, market_data: Dict[str, Any], news_data: Dict[str, Any]) -> Dict[str, Any]:
        """Combine technical and sentiment into a Tier-2 probability signal."""
        tech = self._compute_technical_score(market_data)
        sent_score = self._map_sentiment_to_score(news_data.get("sentiment", "neutral"))

        # Weight by sentiment confidence (scale 0-1 into 0.1..0.5 weight share)
        sent_conf = float(news_data.get("confidence", 0.0))
        w_sent = 0.3 + 0.2 * max(0.0, min(1.0, sent_conf))
        w_tech = 1.0 - w_sent

        hybrid = max(-1.0, min(1.0, w_tech * tech + w_sent * sent_score))
        prob_up = 0.5 * (hybrid + 1.0)
        return {
            "technical_score": round(tech, 4),
            "sentiment_score": round(sent_score, 4),
            "weights": {"technical": round(w_tech, 3), "sentiment": round(w_sent, 3)},
            "hybrid_score": round(hybrid, 4),
            "prob_up": round(prob_up, 4),
        }
    
    def auto_analyze_startup_coins(self) -> Dict[str, Any]:
        """Automatically analyze all startup coins and return summary"""
        print("🚀 Starting automatic analysis of key cryptocurrencies...")
        print("=" * 60)
        
        results = {}
        successful_analyses = 0
        total_coins = len(self.auto_analyze_coins)
        
        for i, coin in enumerate(self.auto_analyze_coins, 1):
            print(f"📊 [{i}/{total_coins}] Analyzing {coin}...")
            try:
                decision = self.analyze_and_decide(coin)
                results[coin] = decision
                successful_analyses += 1
                
                # Display quick summary
                decision_type = decision.get('decision', 'unknown').upper()
                confidence = decision.get('confidence', 0)
                print(f"   ✅ {coin}: {decision_type} ({confidence}%)")
                
            except Exception as e:
                print(f"   ❌ {coin}: Analysis failed - {str(e)}")
                results[coin] = {"error": str(e)}
        
        print("=" * 60)
        print(f"📈 Auto-analysis completed: {successful_analyses}/{total_coins} coins analyzed successfully")
        print()
        
        # Display summary
        self._display_analysis_summary(results)
        
        return results
    
    def _display_analysis_summary(self, results: Dict[str, Any]):
        """Display a formatted summary of all analysis results"""
        print("🎯 TRADING RECOMMENDATIONS SUMMARY")
        print("=" * 60)
        
        # Group by decision type
        buy_signals = []
        sell_signals = []
        hold_signals = []
        errors = []
        
        for coin, result in results.items():
            if "error" in result:
                errors.append(coin)
                continue
                
            decision = result.get('decision', 'unknown').lower()
            confidence = result.get('confidence', 0)
            risk = result.get('risk_level', 'unknown')
            
            signal_info = {
                'coin': coin,
                'confidence': confidence,
                'risk': risk,
                'reasoning': result.get('reasoning', '')[:50] + "..." if len(result.get('reasoning', '')) > 50 else result.get('reasoning', '')
            }
            
            if decision == 'buy':
                buy_signals.append(signal_info)
            elif decision == 'sell':
                sell_signals.append(signal_info)
            else:
                hold_signals.append(signal_info)
        
        # Display buy signals
        if buy_signals:
            print(f"🟢 BUY SIGNALS ({len(buy_signals)} coins):")
            for signal in sorted(buy_signals, key=lambda x: x['confidence'], reverse=True):
                print(f"   💰 {signal['coin']}: {signal['confidence']}% confidence, {signal['risk'].upper()} risk")
                print(f"      💡 {signal['reasoning']}")
            print()
        
        # Display sell signals
        if sell_signals:
            print(f"🔴 SELL SIGNALS ({len(sell_signals)} coins):")
            for signal in sorted(sell_signals, key=lambda x: x['confidence'], reverse=True):
                print(f"   💸 {signal['coin']}: {signal['confidence']}% confidence, {signal['risk'].upper()} risk")
                print(f"      💡 {signal['reasoning']}")
            print()
        
        # Display hold signals
        if hold_signals:
            print(f"🟡 HOLD SIGNALS ({len(hold_signals)} coins):")
            for signal in sorted(hold_signals, key=lambda x: x['confidence'], reverse=True):
                print(f"   ⏸️ {signal['coin']}: {signal['confidence']}% confidence, {signal['risk'].upper()} risk")
                print(f"      💡 {signal['reasoning']}")
            print()
        
        # Display errors
        if errors:
            print(f"❌ ANALYSIS ERRORS ({len(errors)} coins):")
            for coin in errors:
                print(f"   🚫 {coin}: Failed to analyze")
            print()
        
        # Overall recommendation
        if buy_signals:
            best_buy = max(buy_signals, key=lambda x: x['confidence'])
            print(f"⭐ TOP BUY RECOMMENDATION: {best_buy['coin']} ({best_buy['confidence']}% confidence)")
        
        print("=" * 60)
        print("🌐 Trading Agent API: http://localhost:8002")
        print("📚 Documentation: http://localhost:8002/docs")
        print("🔄 Run individual analysis: GET /analyze/{coin}")
        print()
    
    def execute_trade(self, decision_id: int, coin: str, action: str, amount: float, price: float):
        """Execute a trade based on decision"""
        total_value = amount * price
        
        # Record trade
        trade_data = {
            "coin": coin,
            "action": action,
            "amount": amount,
            "price": price,
            "total_value": total_value,
            "decision_id": decision_id
        }
        
        trade_id = self.db.record_trade(trade_data)
        
        # Update portfolio
        if action == "buy":
            # Add to portfolio
            current_portfolio = self.db.execute_query(
                "SELECT * FROM portfolio WHERE coin = %s", (coin,)
            )
            
            if current_portfolio:
                # Update existing position
                current_amount = float(current_portfolio[0]['amount'])
                current_avg_cost = float(current_portfolio[0]['avg_cost'])
                new_amount = current_amount + amount
                new_avg_cost = ((current_amount * current_avg_cost) + total_value) / new_amount
                
                self.db.update_portfolio(coin, new_amount, new_avg_cost, price)
            else:
                # New position
                self.db.update_portfolio(coin, amount, price, price)
        elif action == "sell":
            # Remove from portfolio
            current_portfolio = self.db.execute_query(
                "SELECT * FROM portfolio WHERE coin = %s", (coin,)
            )
            
            if current_portfolio:
                current_amount = float(current_portfolio[0]['amount'])
                new_amount = max(0, current_amount - amount)
                
                if new_amount > 0:
                    self.db.update_portfolio(coin, new_amount, current_portfolio[0]['avg_cost'], price)
                else:
                    # Remove from portfolio
                    self.db.execute_query(
                        "DELETE FROM portfolio WHERE coin = %s", (coin,)
                    )
        
        # Mark decision as executed
        self.db.execute_query(
            "UPDATE trading_decisions SET executed = TRUE, execution_price = %s, execution_timestamp = CURRENT_TIMESTAMP WHERE id = %s",
            (price, decision_id)
        )
        
        print(f"✅ Trade executed: {action.upper()} {amount} {coin} at ${price:,.2f}")
        return trade_id
    
    def get_portfolio_summary(self) -> Dict[str, Any]:
        """Get current portfolio summary"""
        portfolio = self.db.execute_query("SELECT * FROM portfolio")
        
        total_value = 0
        total_cost = 0
        positions = []
        
        for position in portfolio:
            current_value = float(position['current_value'])
            cost_basis = float(position['amount']) * float(position['avg_cost'])
            
            total_value += current_value
            total_cost += cost_basis
            
            positions.append({
                "coin": position['coin'],
                "amount": float(position['amount']),
                "avg_cost": float(position['avg_cost']),
                "current_price": float(position['current_price']),
                "current_value": current_value,
                "profit_loss": float(position['profit_loss']),
                "profit_loss_pct": float(position['profit_loss_pct'])
            })
        
        total_return = ((total_value - total_cost) / total_cost * 100) if total_cost > 0 else 0
        
        return {
            "total_value": total_value,
            "total_cost": total_cost,
            "total_return": total_return,
            "positions": positions,
            "position_count": len(positions)
        }
    
    def get_trading_performance(self) -> Dict[str, Any]:
        """Get trading performance metrics"""
        # Get recent trading decisions
        recent_decisions = self.db.execute_query(
            "SELECT * FROM trading_decisions WHERE timestamp >= %s ORDER BY timestamp DESC",
            (datetime.now() - timedelta(days=30),)
        )
        
        # Calculate metrics
        total_decisions = len(recent_decisions)
        executed_decisions = [d for d in recent_decisions if d['executed']]
        
        buy_decisions = [d for d in executed_decisions if d['decision'] == 'buy']
        sell_decisions = [d for d in executed_decisions if d['decision'] == 'sell']
        
        avg_confidence = np.mean([d['confidence'] for d in recent_decisions]) if recent_decisions else 0
        
        return {
            "total_decisions": total_decisions,
            "executed_trades": len(executed_decisions),
            "buy_trades": len(buy_decisions),
            "sell_trades": len(sell_decisions),
            "average_confidence": round(avg_confidence, 2),
            "execution_rate": len(executed_decisions) / total_decisions * 100 if total_decisions > 0 else 0
        }

# ==============================
# FASTAPI APPLICATION
# ==============================
app = FastAPI(title="Advanced Trading Agent", version="1.0.0")

# Initialize trading agent
trading_agent = TradingAgent()

# Pydantic models
class TradingDecision(BaseModel):
    coin: str
    decision: str
    confidence: float
    reasoning: str
    risk_level: str
    position_size: float

class TradeExecution(BaseModel):
    decision_id: int
    coin: str
    action: str
    amount: float
    price: float

@app.get("/")
async def root():
    return {"message": "Advanced Trading Agent", "version": "1.0.0"}

@app.get("/status")
async def status():
    return {
        "status": "operational",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "supported_coins": TRADING_PARAMS["supported_coins"],
        "model": "DeepSeek-R1-Distill-Llama-8B"
    }

@app.get("/analyze/{coin}")
async def analyze_coin(coin: str):
    """Analyze a coin and make trading decision"""
    if coin.upper() not in TRADING_PARAMS["supported_coins"]:
        raise HTTPException(status_code=400, detail=f"Unsupported coin: {coin}")
    
    try:
        decision = trading_agent.analyze_and_decide(coin.upper())
        return decision
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/execute-trade")
async def execute_trade(trade: TradeExecution):
    """Execute a trade"""
    try:
        trade_id = trading_agent.execute_trade(
            trade.decision_id,
            trade.coin,
            trade.action,
            trade.amount,
            trade.price
        )
        return {"trade_id": trade_id, "status": "executed"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/portfolio")
async def get_portfolio():
    """Get current portfolio"""
    try:
        portfolio = trading_agent.get_portfolio_summary()
        return portfolio
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/performance")
async def get_performance():
    """Get trading performance"""
    try:
        performance = trading_agent.get_trading_performance()
        return performance
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/decisions/{coin}")
async def get_coin_decisions(coin: str, limit: int = 10):
    """Get recent trading decisions for a coin"""
    try:
        decisions = trading_agent.db.execute_query(
            "SELECT * FROM trading_decisions WHERE coin = %s ORDER BY timestamp DESC LIMIT %s",
            (coin.upper(), limit)
        )
        return {"decisions": decisions}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze-multiple")
async def analyze_multiple_coins(background_tasks: BackgroundTasks, coins: List[str]):
    """Analyze multiple coins"""
    try:
        results = {}
        for coin in coins:
            if coin.upper() in TRADING_PARAMS["supported_coins"]:
                background_tasks.add_task(trading_agent.analyze_and_decide, coin.upper())
                results[coin] = {"status": "queued"}
            else:
                results[coin] = {"status": "unsupported"}
        
        return {"results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/auto-analyze-startup")
async def auto_analyze_startup_coins(background_tasks: BackgroundTasks):
    """Automatically analyze all startup coins"""
    try:
        background_tasks.add_task(trading_agent.auto_analyze_startup_coins)
        return {
            "status": "started",
            "message": "Auto-analysis of startup coins initiated",
            "coins": TRADING_PARAMS["auto_analyze_coins"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    import asyncio
    import threading
    
    # Start auto-analysis in background after model loads
    def start_auto_analysis():
        import time
        time.sleep(30)  # Wait for model to fully load
        print("\n🚀 Initiating automatic analysis of startup coins...")
        try:
            trading_agent.auto_analyze_startup_coins()
        except Exception as e:
            print(f"❌ Auto-analysis failed: {e}")
    
    # Start auto-analysis thread
    auto_analysis_thread = threading.Thread(target=start_auto_analysis, daemon=True)
    auto_analysis_thread.start()
    
    uvicorn.run(app, host="0.0.0.0", port=8002)
