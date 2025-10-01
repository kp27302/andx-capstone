# market_agent.py
import os, re, gc, json, time, asyncio
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from fastapi import FastAPI, HTTPException
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import torch
import requests
from typing import Dict, List, Optional, Tuple, Any
import warnings
warnings.filterwarnings("ignore")

# ==============================
# JSON SERIALIZATION HELPER
# ==============================
def convert_numpy_types(obj):
    """Convert numpy types to Python native types for JSON serialization"""
    if isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif hasattr(obj, 'item'):  # numpy scalar
        return obj.item()
    else:
        return obj

# ==============================
# CONFIGURATION
# ==============================
API_KEY = os.getenv("LIVECOINWATCH_API_KEY", "e2674a70-4b34-4f79-b3a3-39cb48311d31")
BASE_URL = "https://api.livecoinwatch.com"
CSV_DIR = "/home/ubuntu/andx-capstone/agents/marketing_agent/data"

# Model paths
BASE_MODEL_PATH = "/home/ubuntu/andx-capstone/models/Llama-2-7b-chat-hf"
LORA_MODEL_PATH = "/home/ubuntu/andx-capstone/models/fingpt-forecaster_dow30_llama2-7b_lora"
DEEPSEEK_MODEL_PATH = "/home/ubuntu/andx-capstone/models/DeepSeek-R1-Distill-Llama-8B"
QWEN_MODEL_PATH = "/home/ubuntu/andx-capstone/models/qwen2.5-32b-instruct"

# Supported cryptocurrencies
SUPPORTED_COINS = ["BTC", "ETH", "SOL", "ADA", "DOT", "MATIC", "AVAX", "LINK", "UNI", "ATOM", "DOGE"]

# Model configuration
MODEL_CONFIGS = {
    "fingpt": {
        "path": BASE_MODEL_PATH,
        "lora_path": LORA_MODEL_PATH,
        "type": "financial",
        "weight": 0.6
    },
    "deepseek": {
        "path": DEEPSEEK_MODEL_PATH,
        "type": "reasoning",
        "weight": 0.4
    }
}

# ==============================
# DATA FETCHING UTILITIES
# ==============================
class CryptoDataFetcher:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = BASE_URL
        self.session = requests.Session()
        self.session.headers.update({
            "content-type": "application/json",
            "x-api-key": api_key
        })
    
    def _make_request(self, endpoint: str, payload: Dict = None, max_retries: int = 3) -> Dict:
        """Make API request with retry logic"""
        url = f"{self.base_url}{endpoint}"
        
        for attempt in range(max_retries):
            try:
                response = self.session.post(url, json=payload or {}, timeout=30)
                if response.status_code == 200:
                    return response.json()
                elif response.status_code == 429:  # Rate limited
                    time.sleep(2 ** attempt)
                    continue
                else:
                    print(f"API Error {response.status_code}: {response.text}")
            except Exception as e:
                print(f"Request failed (attempt {attempt + 1}): {e}")
                time.sleep(1)
        
        raise RuntimeError(f"API request failed after {max_retries} retries")
    
    def get_coin_list(self) -> List[Dict]:
        """Get list of all supported coins"""
        return self._make_request("/coins/list")
    
    def get_coin_data(self, coin_code: str, currency: str = "USD") -> Dict:
        """Get current data for a specific coin"""
        payload = {
            "currency": currency,
            "code": coin_code,
            "meta": True
        }
        return self._make_request("/coins/single", payload)
    
    def get_coin_history(self, coin_code: str, days: int = 30, currency: str = "USD") -> pd.DataFrame:
        """Get historical data for a coin"""
        end_time = int(datetime.now(timezone.utc).timestamp() * 1000)
        start_time = end_time - (days * 24 * 60 * 60 * 1000)
        
        payload = {
            "currency": currency,
            "code": coin_code,
            "start": start_time,
            "end": end_time,
            "interval": "day"
        }
        
        data = self._make_request("/coins/single/history", payload)
        df = pd.DataFrame(data["history"])
        df["time"] = pd.to_datetime(df["date"], unit="ms", utc=True)
        df["coin"] = coin_code
        return df[["time", "coin", "rate", "volume", "cap"]].sort_values("time")
    
    def get_multiple_coins_data(self, coin_codes: List[str], currency: str = "USD") -> Dict[str, Dict]:
        """Get current data for multiple coins"""
        results = {}
        for coin in coin_codes:
            try:
                results[coin] = self.get_coin_data(coin, currency)
            except Exception as e:
                print(f"Failed to fetch data for {coin}: {e}")
                results[coin] = None
        return results

# ==============================
# TECHNICAL INDICATORS
# ==============================
class TechnicalIndicators:
    @staticmethod
    def sma(series: pd.Series, window: int) -> pd.Series:
        """Simple Moving Average"""
        return series.rolling(window=window).mean()
    
    @staticmethod
    def ema(series: pd.Series, window: int) -> pd.Series:
        """Exponential Moving Average"""
        return series.ewm(span=window).mean()
    
    @staticmethod
    def rsi(series: pd.Series, window: int = 14) -> pd.Series:
        """Relative Strength Index"""
        delta = series.diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        avg_gain = gain.ewm(alpha=1/window, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/window, adjust=False).mean()
        
        rs = avg_gain / (avg_loss + 1e-10)
        return 100 - (100 / (1 + rs))
    
    @staticmethod
    def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """MACD (Moving Average Convergence Divergence)"""
        ema_fast = TechnicalIndicators.ema(series, fast)
        ema_slow = TechnicalIndicators.ema(series, slow)
        macd_line = ema_fast - ema_slow
        signal_line = TechnicalIndicators.ema(macd_line, signal)
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram
    
    @staticmethod
    def bollinger_bands(series: pd.Series, window: int = 20, std_dev: float = 2) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Bollinger Bands"""
        sma = TechnicalIndicators.sma(series, window)
        std = series.rolling(window=window).std()
        upper = sma + (std * std_dev)
        lower = sma - (std * std_dev)
        return upper, sma, lower
    
    @staticmethod
    def stochastic(series: pd.Series, k_window: int = 14, d_window: int = 3) -> Tuple[pd.Series, pd.Series]:
        """Stochastic Oscillator"""
        low_min = series.rolling(window=k_window).min()
        high_max = series.rolling(window=k_window).max()
        k_percent = 100 * ((series - low_min) / (high_max - low_min + 1e-10))
        d_percent = k_percent.rolling(window=d_window).mean()
        return k_percent, d_percent
    
    @staticmethod
    def williams_r(series: pd.Series, window: int = 14) -> pd.Series:
        """Williams %R"""
        high_max = series.rolling(window=window).max()
        low_min = series.rolling(window=window).min()
        return -100 * ((high_max - series) / (high_max - low_min + 1e-10))
    
    @staticmethod
    def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
        """Average True Range"""
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return true_range.rolling(window=window).mean()
    
    @staticmethod
    def adx(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
        """Average Directional Index"""
        plus_dm = high.diff()
        minus_dm = low.diff()
        
        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm > 0] = 0
        minus_dm = minus_dm.abs()
        
        atr_val = TechnicalIndicators.atr(high, low, close, window)
        
        plus_di = 100 * (plus_dm.rolling(window=window).mean() / atr_val)
        minus_di = 100 * (minus_dm.rolling(window=window).mean() / atr_val)
        
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        return dx.rolling(window=window).mean()

# ==============================
# ON-CHAIN ANALYTICS (Simulated)
# ==============================
class OnChainAnalytics:
    def __init__(self, data_fetcher: CryptoDataFetcher):
        self.data_fetcher = data_fetcher
    
    def get_whale_movements(self, coin_code: str) -> Dict[str, Any]:
        """Simulate whale movement analysis"""
        # In a real implementation, this would connect to blockchain APIs
        # For now, we'll simulate based on volume and price movements
        try:
            coin_data = self.data_fetcher.get_coin_data(coin_code)
            volume_24h = coin_data.get("volume", 0)
            price_change = coin_data.get("delta", {}).get("day", 0)
            
            # Simulate whale activity based on volume spikes
            whale_activity = "high" if volume_24h > 1e9 else "medium" if volume_24h > 1e8 else "low"
            
            return {
                "whale_activity": whale_activity,
                "large_transactions": int(volume_24h / 1e6),  # Simulated count
                "volume_spike": volume_24h > 1e9,
                "price_impact": abs(price_change) > 5
            }
        except:
            return {"whale_activity": "unknown", "large_transactions": 0, "volume_spike": False, "price_impact": False}
    
    def get_exchange_flows(self, coin_code: str) -> Dict[str, Any]:
        """Simulate exchange flow analysis"""
        try:
            coin_data = self.data_fetcher.get_coin_data(coin_code)
            volume_24h = coin_data.get("volume", 0)
            price_change = coin_data.get("delta", {}).get("day", 0)
            
            # Simulate exchange flows based on price and volume
            net_flow = "inflow" if price_change > 0 and volume_24h > 1e8 else "outflow" if price_change < 0 else "neutral"
            
            return {
                "net_flow": net_flow,
                "exchange_inflow": volume_24h * 0.3 if net_flow == "inflow" else volume_24h * 0.1,
                "exchange_outflow": volume_24h * 0.3 if net_flow == "outflow" else volume_24h * 0.1,
                "flow_strength": "strong" if abs(price_change) > 5 else "moderate"
            }
        except:
            return {"net_flow": "unknown", "exchange_inflow": 0, "exchange_outflow": 0, "flow_strength": "unknown"}
    
    def get_network_health(self, coin_code: str) -> Dict[str, Any]:
        """Simulate network health metrics"""
        try:
            coin_data = self.data_fetcher.get_coin_data(coin_code)
            market_cap = coin_data.get("cap", 0)
            volume_24h = coin_data.get("volume", 0)
            
            # Simulate network metrics
            health_score = min(100, max(0, (volume_24h / market_cap) * 1000))
            
            return {
                "health_score": round(health_score, 2),
                "network_activity": "high" if health_score > 50 else "medium" if health_score > 25 else "low",
                "transaction_count": int(volume_24h / 1e4),  # Simulated
                "active_addresses": int(volume_24h / 1e5)  # Simulated
            }
        except:
            return {"health_score": 0, "network_activity": "unknown", "transaction_count": 0, "active_addresses": 0}

# ==============================
# EVALUATION STRATEGIES
# ==============================
class EvaluationStrategies:
    @staticmethod
    def grid_strategy(price_data: pd.Series, grid_size: float = 0.02, grid_levels: int = 10) -> Dict[str, Any]:
        """Grid trading strategy analysis"""
        current_price = price_data.iloc[-1]
        price_range = price_data.max() - price_data.min()
        grid_spacing = price_range * grid_size
        
        grid_prices = []
        for i in range(-grid_levels//2, grid_levels//2 + 1):
            grid_prices.append(current_price + (i * grid_spacing))
        
        # Analyze grid performance
        profitable_levels = 0
        for level in grid_prices:
            if level < current_price:
                # Buy level - check if price went up after
                future_prices = price_data[price_data.index > price_data[price_data <= level].index[-1] if len(price_data[price_data <= level]) > 0 else 0]
                if len(future_prices) > 0 and future_prices.iloc[0] > level * 1.01:  # 1% profit
                    profitable_levels += 1
        
        return {
            "strategy": "grid",
            "grid_levels": len(grid_prices),
            "grid_spacing": round(grid_spacing, 2),
            "profitable_levels": profitable_levels,
            "success_rate": round(profitable_levels / len(grid_prices), 2),
            "recommended": bool(profitable_levels > len(grid_prices) * 0.6)
        }
    
    @staticmethod
    def dca_strategy(price_data: pd.Series, investment_amount: float = 1000, frequency: str = "weekly") -> Dict[str, Any]:
        """Dollar Cost Averaging strategy analysis"""
        if frequency == "weekly":
            periods = len(price_data) // 7
        elif frequency == "daily":
            periods = len(price_data)
        else:
            periods = len(price_data) // 30  # monthly
        
        if periods == 0:
            return {"strategy": "dca", "error": "Insufficient data"}
        
        # Simulate DCA purchases
        investment_per_period = investment_amount / periods
        total_coins = 0
        
        for i in range(0, len(price_data), len(price_data) // periods):
            if i < len(price_data):
                price = price_data.iloc[i]
                coins_bought = investment_per_period / price
                total_coins += coins_bought
        
        current_value = total_coins * price_data.iloc[-1]
        total_invested = investment_amount
        profit_loss = current_value - total_invested
        roi = (profit_loss / total_invested) * 100
        
        return {
            "strategy": "dca",
            "total_invested": total_invested,
            "current_value": round(current_value, 2),
            "profit_loss": round(profit_loss, 2),
            "roi_percent": round(roi, 2),
            "total_coins": round(total_coins, 6),
            "avg_cost": round(total_invested / total_coins, 2),
            "recommended": bool(roi > 0)
        }
    
    @staticmethod
    def mean_reversion_strategy(price_data: pd.Series, lookback: int = 20, threshold: float = 2.0) -> Dict[str, Any]:
        """Mean reversion strategy analysis"""
        if len(price_data) < lookback:
            return {"strategy": "mean_reversion", "error": "Insufficient data"}
        
        recent_prices = price_data.tail(lookback)
        mean_price = recent_prices.mean()
        std_price = recent_prices.std()
        current_price = price_data.iloc[-1]
        
        z_score = (current_price - mean_price) / (std_price + 1e-10)
        
        # Mean reversion signals
        oversold = z_score < -threshold
        overbought = z_score > threshold
        
        # Calculate potential reversal points
        support_level = mean_price - (std_price * threshold)
        resistance_level = mean_price + (std_price * threshold)
        
        return {
            "strategy": "mean_reversion",
            "z_score": round(z_score, 2),
            "mean_price": round(mean_price, 2),
            "std_price": round(std_price, 2),
            "oversold": bool(oversold),
            "overbought": bool(overbought),
            "support_level": round(support_level, 2),
            "resistance_level": round(resistance_level, 2),
            "recommended": bool(oversold or overbought)
        }

# ==============================
# MULTI-MODEL ANALYSIS ENGINE
# ==============================
class MultiModelAnalyzer:
    def __init__(self):
        self.models = {}
        self.tokenizers = {}
        self._load_all_models()
    
    def _load_all_models(self):
        """Load all available models with fallback options"""
        print("🚀 Loading multiple AI models for ensemble analysis...")
        
        # Load FinGPT (Financial specialized)
        try:
            print("Loading FinGPT...")
            self._load_fingpt()
        except Exception as e:
            print(f"⚠️ FinGPT loading failed: {e}")
        
        # Load DeepSeek (Reasoning specialized)
        try:
            print("Loading DeepSeek...")
            self._load_deepseek()
        except Exception as e:
            print(f"⚠️ DeepSeek loading failed: {e}")
        
        
        print(f"✅ Loaded {len(self.models)} models successfully")
    
    def _load_fingpt(self):
        """Load FinGPT model with LoRA adapter"""
        gc.collect()
        torch.cuda.empty_cache()
        
        tokenizer = AutoTokenizer.from_pretrained(MODEL_CONFIGS["fingpt"]["path"], legacy=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        try:
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
            base_model = AutoModelForCausalLM.from_pretrained(
                MODEL_CONFIGS["fingpt"]["path"],
                device_map="auto",
                quantization_config=bnb_config
            )
        except:
            base_model = AutoModelForCausalLM.from_pretrained(
                MODEL_CONFIGS["fingpt"]["path"],
                device_map="auto"
            )
        
        model = PeftModel.from_pretrained(base_model, MODEL_CONFIGS["fingpt"]["lora_path"])
        model.eval()
        
        self.models["fingpt"] = model
        self.tokenizers["fingpt"] = tokenizer
    
    def _load_deepseek(self):
        """Load DeepSeek model"""
        gc.collect()
        torch.cuda.empty_cache()
        
        tokenizer = AutoTokenizer.from_pretrained(MODEL_CONFIGS["deepseek"]["path"])
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        try:
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_CONFIGS["deepseek"]["path"],
                device_map="auto",
                quantization_config=bnb_config
            )
        except:
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_CONFIGS["deepseek"]["path"],
                device_map="auto"
            )
        
        model.eval()
        self.models["deepseek"] = model
        self.tokenizers["deepseek"] = tokenizer
    
    def _load_qwen(self):
        """Load Qwen model"""
        gc.collect()
        torch.cuda.empty_cache()
        
        tokenizer = AutoTokenizer.from_pretrained(MODEL_CONFIGS["qwen"]["path"])
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        try:
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_CONFIGS["qwen"]["path"],
                device_map="auto",
                quantization_config=bnb_config
            )
        except:
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_CONFIGS["qwen"]["path"],
                device_map="auto"
            )
        
        model.eval()
        self.models["qwen"] = model
        self.tokenizers["qwen"] = tokenizer
    
    def analyze_with_model(self, model_name: str, prompt: str, max_tokens: int = 300) -> Dict[str, Any]:
        """Analyze using a specific model"""
        if model_name not in self.models:
            return {"error": f"Model {model_name} not available"}
        
        try:
            model = self.models[model_name]
            tokenizer = self.tokenizers[model_name]
            
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    eos_token_id=tokenizer.eos_token_id
                )
            
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract JSON from response
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            else:
                return {"raw_response": response, "error": "No JSON found"}
                
        except Exception as e:
            return {"error": f"Model {model_name} analysis failed: {str(e)}"}
    
    def ensemble_analysis(self, coin_code: str, indicators: Dict, onchain_data: Dict, current_data: Dict) -> Dict[str, Any]:
        """Perform ensemble analysis using multiple models"""
        results = {}
        
        # Create specialized prompts for each model
        base_data = f"""
        Coin: {coin_code}
        Current Price: ${current_data.get('rate', 0):,.2f}
        Market Cap: ${current_data.get('cap', 0):,.0f}
        Volume 24h: ${current_data.get('volume', 0):,.0f}
        Price Change 24h: {current_data.get('delta', {}).get('day', 0):.2f}%
        
        Technical Indicators:
        RSI: {indicators['rsi_14']:.2f}
        SMA20: ${indicators['sma_20']:.2f}
        SMA50: ${indicators['sma_50']:.2f}
        MACD: {indicators['macd'][0]:.4f}
        Bollinger Position: {((current_data.get('rate', 0) - indicators['bollinger'][2]) / (indicators['bollinger'][0] - indicators['bollinger'][2]) * 100):.1f}%
        
        On-chain Data:
        Whale Activity: {onchain_data['whale_movements']['whale_activity']}
        Exchange Flow: {onchain_data['exchange_flows']['net_flow']}
        Network Health: {onchain_data['network_health']['health_score']}
        """
        
        # FinGPT Analysis (Financial Focus)
        fingpt_prompt = f"""
        As a financial analyst specializing in cryptocurrency technical analysis, analyze the following data:
        {base_data}
        
        Focus on:
        - Technical pattern recognition
        - Market sentiment analysis
        - Risk-reward assessment
        - Trading signal strength
        
        Provide analysis in JSON format:
        {{
            "technical_sentiment": "bullish/bearish/neutral",
            "pattern_analysis": "description of key patterns",
            "signal_strength": 0-100,
            "risk_level": "low/medium/high",
            "key_levels": {{
                "support": price_level,
                "resistance": price_level
            }},
            "trading_recommendation": "buy/sell/hold",
            "confidence": 0-100,
            "reasoning": "detailed technical analysis"
        }}
        """
        
        # DeepSeek Analysis (Reasoning Focus)
        deepseek_prompt = f"""
        As a quantitative analyst with expertise in market reasoning and logic, analyze this cryptocurrency data:
        {base_data}
        
        Focus on:
        - Logical reasoning behind price movements
        - Statistical significance of indicators
        - Market efficiency analysis
        - Probability assessment
        
        Provide analysis in JSON format:
        {{
            "market_logic": "bullish/bearish/neutral",
            "statistical_significance": 0-100,
            "market_efficiency": "efficient/inefficient/mixed",
            "probability_bullish": 0-100,
            "probability_bearish": 0-100,
            "reasoning_chain": "step-by-step logical analysis",
            "confidence": 0-100,
            "recommendation": "buy/sell/hold"
        }}
        """
        
        # Run analysis with each model
        if "fingpt" in self.models:
            results["fingpt"] = self.analyze_with_model("fingpt", fingpt_prompt)
        
        if "deepseek" in self.models:
            results["deepseek"] = self.analyze_with_model("deepseek", deepseek_prompt)
        
        # Ensemble decision making
        ensemble_result = self._combine_model_results(results)
        
        return {
            "individual_models": results,
            "ensemble_analysis": ensemble_result,
            "model_weights": {name: MODEL_CONFIGS[name]["weight"] for name in self.models.keys()}
        }
    
    def _combine_model_results(self, results: Dict[str, Dict]) -> Dict[str, Any]:
        """Combine results from multiple models using weighted voting"""
        if not results:
            return {"error": "No model results available"}
        
        # Initialize weighted scores
        sentiment_scores = {"bullish": 0, "bearish": 0, "neutral": 0}
        action_scores = {"buy": 0, "sell": 0, "hold": 0}
        confidence_scores = []
        reasoning_parts = []
        
        for model_name, result in results.items():
            if "error" in result:
                continue
                
            weight = MODEL_CONFIGS.get(model_name, {}).get("weight", 0.33)
            
            # Extract sentiment
            sentiment_key = None
            if "technical_sentiment" in result:
                sentiment_key = result["technical_sentiment"]
            elif "market_logic" in result:
                sentiment_key = result["market_logic"]
            elif "overall_sentiment" in result:
                sentiment_key = result["overall_sentiment"]
            
            if sentiment_key in sentiment_scores:
                sentiment_scores[sentiment_key] += weight
            
            # Extract action
            action_key = None
            if "trading_recommendation" in result:
                action_key = result["trading_recommendation"]
            elif "recommendation" in result:
                action_key = result["recommendation"]
            
            if action_key in action_scores:
                action_scores[action_key] += weight
            
            # Extract confidence
            if "confidence" in result:
                confidence_scores.append(result["confidence"] * weight)
            
            # Extract reasoning
            if "reasoning" in result:
                reasoning_parts.append(f"{model_name.upper()}: {result['reasoning']}")
            elif "reasoning_chain" in result:
                reasoning_parts.append(f"{model_name.upper()}: {result['reasoning_chain']}")
        
        # Determine final sentiment and action
        final_sentiment = max(sentiment_scores, key=sentiment_scores.get)
        final_action = max(action_scores, key=action_scores.get)
        final_confidence = sum(confidence_scores) if confidence_scores else 50
        
        return {
            "sentiment": final_sentiment,
            "action": final_action,
            "confidence": round(final_confidence, 2),
            "reasoning": reasoning_parts,
            "model_agreement": {
                "sentiment_distribution": sentiment_scores,
                "action_distribution": action_scores
            }
        }

# ==============================
# MARKET ANALYSIS ENGINE
# ==============================
class MarketAnalysisEngine:
    def __init__(self):
        self.data_fetcher = CryptoDataFetcher(API_KEY)
        self.onchain = OnChainAnalytics(self.data_fetcher)
        self.indicators = TechnicalIndicators()
        self.strategies = EvaluationStrategies()
        
        # Load multi-model analyzer
        self.multi_model = MultiModelAnalyzer()
    
    def _load_model(self):
        """Load the FinGPT model with fallback options"""
        gc.collect()
        torch.cuda.empty_cache()
        
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, legacy=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        try:
            print("🚀 Loading model in 8-bit...")
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
            base_model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_PATH,
                device_map="auto",
                quantization_config=bnb_config
            )
        except Exception as e:
            print(f"⚠️ 8-bit failed, using CPU: {e}")
            base_model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_PATH,
                device_map="auto"
            )
        
        model = PeftModel.from_pretrained(base_model, LORA_MODEL_PATH)
        model.eval()
        return model, tokenizer
    
    def analyze_coin(self, coin_code: str, days: int = 30) -> Dict[str, Any]:
        """Comprehensive analysis of a single coin"""
        try:
            # Fetch data
            price_data = self.data_fetcher.get_coin_history(coin_code, days)
            current_data = self.data_fetcher.get_coin_data(coin_code)
            
            if price_data.empty:
                return {"error": f"No data available for {coin_code}"}
            
            # Technical indicators
            close_prices = price_data["rate"]
            high_prices = close_prices * 1.02  # Simulate high prices
            low_prices = close_prices * 0.98   # Simulate low prices
            
            # Calculate indicators and convert to Python native types
            sma_20 = self.indicators.sma(close_prices, 20).iloc[-1]
            sma_50 = self.indicators.sma(close_prices, 50).iloc[-1]
            ema_20 = self.indicators.ema(close_prices, 20).iloc[-1]
            rsi_14 = self.indicators.rsi(close_prices, 14).iloc[-1]
            macd_line, macd_signal, macd_hist = self.indicators.macd(close_prices)
            boll_upper, boll_middle, boll_lower = self.indicators.bollinger_bands(close_prices)
            stoch_k, stoch_d = self.indicators.stochastic(close_prices)
            williams_r = self.indicators.williams_r(close_prices).iloc[-1]
            atr = self.indicators.atr(high_prices, low_prices, close_prices).iloc[-1]
            adx = self.indicators.adx(high_prices, low_prices, close_prices).iloc[-1]
            
            indicators = {
                "sma_20": float(sma_20) if not pd.isna(sma_20) else 0.0,
                "sma_50": float(sma_50) if not pd.isna(sma_50) else 0.0,
                "ema_20": float(ema_20) if not pd.isna(ema_20) else 0.0,
                "rsi_14": float(rsi_14) if not pd.isna(rsi_14) else 50.0,
                "macd": (float(macd_line.iloc[-1]) if not pd.isna(macd_line.iloc[-1]) else 0.0,
                         float(macd_signal.iloc[-1]) if not pd.isna(macd_signal.iloc[-1]) else 0.0,
                         float(macd_hist.iloc[-1]) if not pd.isna(macd_hist.iloc[-1]) else 0.0),
                "bollinger": (float(boll_upper.iloc[-1]) if not pd.isna(boll_upper.iloc[-1]) else 0.0,
                             float(boll_middle.iloc[-1]) if not pd.isna(boll_middle.iloc[-1]) else 0.0,
                             float(boll_lower.iloc[-1]) if not pd.isna(boll_lower.iloc[-1]) else 0.0),
                "stochastic": (float(stoch_k.iloc[-1]) if not pd.isna(stoch_k.iloc[-1]) else 50.0,
                              float(stoch_d.iloc[-1]) if not pd.isna(stoch_d.iloc[-1]) else 50.0),
                "williams_r": float(williams_r) if not pd.isna(williams_r) else -50.0,
                "atr": float(atr) if not pd.isna(atr) else 0.0,
                "adx": float(adx) if not pd.isna(adx) else 0.0
            }
            
            # On-chain analytics
            onchain_data = {
                "whale_movements": self.onchain.get_whale_movements(coin_code),
                "exchange_flows": self.onchain.get_exchange_flows(coin_code),
                "network_health": self.onchain.get_network_health(coin_code)
            }
            
            # Evaluation strategies
            strategy_analysis = {
                "grid": self.strategies.grid_strategy(close_prices),
                "dca": self.strategies.dca_strategy(close_prices),
                "mean_reversion": self.strategies.mean_reversion_strategy(close_prices)
            }
            
            # Multi-model AI analysis
            ai_analysis = self.multi_model.ensemble_analysis(coin_code, indicators, onchain_data, current_data)
            
            result = {
                "coin": coin_code,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "current_price": current_data.get("rate", 0),
                "market_cap": current_data.get("cap", 0),
                "volume_24h": current_data.get("volume", 0),
                "price_change_24h": current_data.get("delta", {}).get("day", 0),
                "technical_indicators": {
                    "sma_20": round(indicators["sma_20"], 2),
                    "sma_50": round(indicators["sma_50"], 2),
                    "ema_20": round(indicators["ema_20"], 2),
                    "rsi_14": round(indicators["rsi_14"], 2),
                    "macd_line": round(indicators["macd"][0], 4),
                    "macd_signal": round(indicators["macd"][1], 4),
                    "macd_histogram": round(indicators["macd"][2], 4),
                    "bollinger_upper": round(indicators["bollinger"][0], 2),
                    "bollinger_middle": round(indicators["bollinger"][1], 2),
                    "bollinger_lower": round(indicators["bollinger"][2], 2),
                    "stochastic_k": round(indicators["stochastic"][0], 2),
                    "stochastic_d": round(indicators["stochastic"][1], 2),
                    "williams_r": round(indicators["williams_r"], 2),
                    "atr": round(indicators["atr"], 2),
                    "adx": round(indicators["adx"], 2)
                },
                "onchain_analytics": onchain_data,
                "evaluation_strategies": strategy_analysis,
                "ai_analysis": ai_analysis,
                "trend_analysis": self._analyze_trend(indicators, onchain_data),
                "risk_assessment": self._assess_risk(indicators, onchain_data),
                "recommendation": self._generate_ensemble_recommendation(ai_analysis, strategy_analysis)
            }
            
            # Convert numpy types to Python native types for JSON serialization
            return convert_numpy_types(result)
            
        except Exception as e:
            return {"error": f"Analysis failed for {coin_code}: {str(e)}"}
    
    def _generate_ensemble_recommendation(self, ai_analysis: Dict, strategy_analysis: Dict) -> Dict[str, Any]:
        """Generate recommendation using ensemble AI analysis and strategies"""
        try:
            # Extract ensemble analysis results
            ensemble = ai_analysis.get("ensemble_analysis", {})
            individual_models = ai_analysis.get("individual_models", {})
            
            # Base recommendation from ensemble
            action = ensemble.get("action", "hold")
            confidence = ensemble.get("confidence", 50)
            sentiment = ensemble.get("sentiment", "neutral")
            reasoning = ensemble.get("reasoning", [])
            
            # Adjust based on strategy analysis
            strategy_adjustments = []
            
            # DCA strategy adjustment
            if strategy_analysis.get("dca", {}).get("recommended", False):
                if action == "buy":
                    confidence += 10
                    strategy_adjustments.append("DCA strategy supports buying")
                elif action == "hold":
                    action = "buy"
                    confidence += 15
                    strategy_adjustments.append("DCA strategy recommends buying")
            
            # Mean reversion strategy adjustment
            mean_rev = strategy_analysis.get("mean_reversion", {})
            if mean_rev.get("recommended", False):
                if mean_rev.get("oversold", False):
                    if action == "hold":
                        action = "buy"
                        confidence += 20
                    strategy_adjustments.append("Mean reversion: oversold condition")
                elif mean_rev.get("overbought", False):
                    if action == "hold":
                        action = "sell"
                        confidence += 20
                    strategy_adjustments.append("Mean reversion: overbought condition")
            
            # Grid strategy adjustment
            grid = strategy_analysis.get("grid", {})
            if grid.get("recommended", False) and action == "buy":
                confidence += 5
                strategy_adjustments.append("Grid strategy supports current trend")
            
            # Model agreement analysis
            model_agreement = ensemble.get("model_agreement", {})
            sentiment_dist = model_agreement.get("sentiment_distribution", {})
            action_dist = model_agreement.get("action_distribution", {})
            
            # Calculate agreement strength
            max_sentiment_score = max(sentiment_dist.values()) if sentiment_dist else 0
            max_action_score = max(action_dist.values()) if action_dist else 0
            agreement_strength = (max_sentiment_score + max_action_score) / 2
            
            # Adjust confidence based on model agreement
            if agreement_strength > 0.7:
                confidence += 10
            elif agreement_strength < 0.4:
                confidence -= 10
            
            # Final confidence bounds
            confidence = max(0, min(100, confidence))
            
            # Determine position size based on confidence and risk
            if confidence >= 80:
                position_size = "large"
            elif confidence >= 60:
                position_size = "medium"
            else:
                position_size = "small"
            
            # Determine timeframe based on strategy signals
            timeframe = "short"
            if any("long" in str(reason).lower() for reason in reasoning):
                timeframe = "long"
            elif any("medium" in str(reason).lower() for reason in reasoning):
                timeframe = "medium"
            
            return {
                "action": action,
                "confidence": round(confidence, 2),
                "sentiment": sentiment,
                "reasoning": reasoning + strategy_adjustments,
                "position_size": position_size,
                "timeframe": timeframe,
                "model_agreement": round(agreement_strength * 100, 2),
                "strategy_support": len(strategy_adjustments),
                "individual_model_views": {
                    name: {
                        "sentiment": result.get("technical_sentiment") or result.get("market_logic") or result.get("overall_sentiment", "unknown"),
                        "action": result.get("trading_recommendation") or result.get("recommendation", "unknown"),
                        "confidence": result.get("confidence", 0)
                    } for name, result in individual_models.items() if "error" not in result
                }
            }
            
        except Exception as e:
            return {
                "action": "hold",
                "confidence": 50,
                "sentiment": "neutral",
                "reasoning": [f"Error in ensemble analysis: {str(e)}"],
                "position_size": "small",
                "timeframe": "short",
                "model_agreement": 0,
                "strategy_support": 0,
                "individual_model_views": {}
            }
    
    def _analyze_trend(self, indicators: Dict, onchain_data: Dict) -> Dict[str, Any]:
        """Analyze market trend based on indicators"""
        rsi = indicators["rsi_14"]
        sma_20 = indicators["sma_20"]
        sma_50 = indicators["sma_50"]
        macd_line = indicators["macd"][0]
        macd_signal = indicators["macd"][1]
        
        trend_signals = []
        trend_strength = 0
        
        # RSI signals
        if rsi > 70:
            trend_signals.append("RSI overbought")
            trend_strength -= 1
        elif rsi < 30:
            trend_signals.append("RSI oversold")
            trend_strength += 1
        elif rsi > 50:
            trend_signals.append("RSI bullish")
            trend_strength += 0.5
        else:
            trend_signals.append("RSI bearish")
            trend_strength -= 0.5
        
        # Moving average signals
        if sma_20 > sma_50:
            trend_signals.append("SMA20 > SMA50 (bullish)")
            trend_strength += 1
        else:
            trend_signals.append("SMA20 < SMA50 (bearish)")
            trend_strength -= 1
        
        # MACD signals
        if macd_line > macd_signal:
            trend_signals.append("MACD bullish")
            trend_strength += 0.5
        else:
            trend_signals.append("MACD bearish")
            trend_strength -= 0.5
        
        # On-chain signals
        whale_activity = onchain_data["whale_movements"]["whale_activity"]
        if whale_activity == "high":
            trend_signals.append("High whale activity")
            trend_strength += 0.5
        
        if trend_strength > 1:
            trend_direction = "bullish"
        elif trend_strength < -1:
            trend_direction = "bearish"
        else:
            trend_direction = "neutral"
        
        return {
            "direction": trend_direction,
            "strength": abs(trend_strength),
            "signals": trend_signals,
            "confidence": min(100, max(0, 50 + (trend_strength * 20)))
        }
    
    def _assess_risk(self, indicators: Dict, onchain_data: Dict) -> Dict[str, Any]:
        """Assess market risk level"""
        rsi = indicators["rsi_14"]
        atr = indicators["atr"]
        adx = indicators["adx"]
        volume_spike = onchain_data["whale_movements"]["volume_spike"]
        
        risk_factors = []
        risk_score = 0
        
        # Volatility risk
        if atr > 1000:  # High ATR indicates high volatility
            risk_factors.append("High volatility")
            risk_score += 2
        elif atr > 500:
            risk_factors.append("Moderate volatility")
            risk_score += 1
        
        # Trend strength risk
        if adx < 20:
            risk_factors.append("Weak trend")
            risk_score += 1
        elif adx > 50:
            risk_factors.append("Strong trend")
            risk_score -= 1
        
        # Volume risk
        if volume_spike:
            risk_factors.append("Volume spike")
            risk_score += 1
        
        # RSI risk
        if rsi > 80 or rsi < 20:
            risk_factors.append("Extreme RSI")
            risk_score += 1
        
        if risk_score >= 3:
            risk_level = "high"
        elif risk_score >= 1:
            risk_level = "medium"
        else:
            risk_level = "low"
        
        return {
            "level": risk_level,
            "score": risk_score,
            "factors": risk_factors,
            "recommendation": "Reduce position" if risk_level == "high" else "Monitor closely" if risk_level == "medium" else "Normal trading"
        }
    
    def _generate_recommendation(self, indicators: Dict, onchain_data: Dict, strategies: Dict) -> Dict[str, Any]:
        """Generate trading recommendation"""
        trend = self._analyze_trend(indicators, onchain_data)
        risk = self._assess_risk(indicators, onchain_data)
        
        # Base recommendation on trend and risk
        if trend["direction"] == "bullish" and risk["level"] != "high":
            action = "buy"
            confidence = trend["confidence"]
        elif trend["direction"] == "bearish" and risk["level"] != "high":
            action = "sell"
            confidence = trend["confidence"]
        else:
            action = "hold"
            confidence = 50
        
        # Adjust based on strategies
        if strategies["dca"]["recommended"] and action == "buy":
            confidence += 10
        if strategies["mean_reversion"]["recommended"]:
            if strategies["mean_reversion"]["oversold"]:
                action = "buy"
                confidence += 15
            elif strategies["mean_reversion"]["overbought"]:
                action = "sell"
                confidence += 15
        
        return {
            "action": action,
            "confidence": min(100, max(0, confidence)),
            "reasoning": trend["signals"],
            "risk_level": risk["level"],
            "timeframe": "short" if risk["level"] == "high" else "medium",
            "position_size": "small" if risk["level"] == "high" else "medium" if risk["level"] == "medium" else "normal"
        }
    
    def analyze_multiple_coins(self, coin_codes: List[str], days: int = 30) -> Dict[str, Any]:
        """Analyze multiple coins and provide market overview"""
        results = {}
        market_summary = {
            "total_coins": len(coin_codes),
            "bullish_coins": 0,
            "bearish_coins": 0,
            "neutral_coins": 0,
            "high_risk_coins": 0,
            "recommended_coins": []
        }
        
        for coin in coin_codes:
            try:
                analysis = self.analyze_coin(coin, days)
                results[coin] = analysis
                
                if "error" not in analysis:
                    trend = analysis.get("trend_analysis", {}).get("direction", "neutral")
                    risk = analysis.get("risk_assessment", {}).get("level", "medium")
                    recommendation = analysis.get("recommendation", {})
                    
                    if trend == "bullish":
                        market_summary["bullish_coins"] += 1
                    elif trend == "bearish":
                        market_summary["bearish_coins"] += 1
                    else:
                        market_summary["neutral_coins"] += 1
                    
                    if risk == "high":
                        market_summary["high_risk_coins"] += 1
                    
                    if recommendation.get("action") == "buy" and recommendation.get("confidence", 0) > 70:
                        market_summary["recommended_coins"].append({
                            "coin": coin,
                            "confidence": recommendation.get("confidence", 0),
                            "reasoning": recommendation.get("reasoning", [])
                        })
                        
            except Exception as e:
                results[coin] = {"error": str(e)}
        
        # Sort recommended coins by confidence
        market_summary["recommended_coins"].sort(key=lambda x: x["confidence"], reverse=True)
        
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "market_summary": market_summary,
            "coin_analyses": results
        }

# ==============================
# FASTAPI APPLICATION
# ==============================
app = FastAPI(title="Crypto Market Analysis Agent", version="2.0.0")

# Initialize the market analysis engine
market_engine = MarketAnalysisEngine()

@app.get("/")
async def root():
    return {"message": "Crypto Market Analysis Agent", "version": "2.0.0"}

@app.get("/status")
async def status():
    return {
        "status": "operational",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "supported_coins": SUPPORTED_COINS,
        "model": "FinGPT LLaMA2 + LoRA"
    }

@app.get("/analyze/{coin_code}")
async def analyze_coin(coin_code: str, days: int = 30):
    """Analyze a specific cryptocurrency"""
    if coin_code.upper() not in SUPPORTED_COINS:
        raise HTTPException(status_code=400, detail=f"Unsupported coin: {coin_code}")
    
    try:
        result = market_engine.analyze_coin(coin_code.upper(), days)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/analyze/multiple")
async def analyze_multiple_coins(coins: str = "BTC,ETH,SOL", days: int = 30):
    """Analyze multiple cryptocurrencies"""
    coin_list = [coin.strip().upper() for coin in coins.split(",")]
    invalid_coins = [coin for coin in coin_list if coin not in SUPPORTED_COINS]
    
    if invalid_coins:
        raise HTTPException(status_code=400, detail=f"Unsupported coins: {invalid_coins}")
    
    try:
        result = market_engine.analyze_multiple_coins(coin_list, days)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/market/overview")
async def market_overview(days: int = 30):
    """Get market overview for all supported coins"""
    try:
        result = market_engine.analyze_multiple_coins(SUPPORTED_COINS, days)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/indicators/{coin_code}")
async def get_indicators(coin_code: str, days: int = 30):
    """Get only technical indicators for a coin"""
    if coin_code.upper() not in SUPPORTED_COINS:
        raise HTTPException(status_code=400, detail=f"Unsupported coin: {coin_code}")
    
    try:
        analysis = market_engine.analyze_coin(coin_code.upper(), days)
        if "error" in analysis:
            raise HTTPException(status_code=500, detail=analysis["error"])
        
        return {
            "coin": coin_code.upper(),
            "timestamp": analysis["timestamp"],
            "technical_indicators": analysis["technical_indicators"],
            "trend_analysis": analysis["trend_analysis"],
            "risk_assessment": analysis["risk_assessment"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/strategies/{coin_code}")
async def get_strategies(coin_code: str, days: int = 30):
    """Get evaluation strategies for a coin"""
    if coin_code.upper() not in SUPPORTED_COINS:
        raise HTTPException(status_code=400, detail=f"Unsupported coin: {coin_code}")
    
    try:
        analysis = market_engine.analyze_coin(coin_code.upper(), days)
        if "error" in analysis:
            raise HTTPException(status_code=500, detail=analysis["error"])
        
        return {
            "coin": coin_code.upper(),
            "timestamp": analysis["timestamp"],
            "evaluation_strategies": analysis["evaluation_strategies"],
            "recommendation": analysis["recommendation"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/ai-analysis/{coin_code}")
async def get_ai_analysis(coin_code: str, days: int = 30):
    """Get AI analysis from all models for a coin"""
    if coin_code.upper() not in SUPPORTED_COINS:
        raise HTTPException(status_code=400, detail=f"Unsupported coin: {coin_code}")
    
    try:
        analysis = market_engine.analyze_coin(coin_code.upper(), days)
        if "error" in analysis:
            raise HTTPException(status_code=500, detail=analysis["error"])
        
        return {
            "coin": coin_code.upper(),
            "timestamp": analysis["timestamp"],
            "ai_analysis": analysis["ai_analysis"],
            "recommendation": analysis["recommendation"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models/status")
async def get_models_status():
    """Get status of all loaded models"""
    try:
        loaded_models = list(market_engine.multi_model.models.keys())
        model_info = {}
        
        for model_name in loaded_models:
            model_info[model_name] = {
                "status": "loaded",
                "type": MODEL_CONFIGS.get(model_name, {}).get("type", "unknown"),
                "weight": MODEL_CONFIGS.get(model_name, {}).get("weight", 0)
            }
        
        return {
            "total_models": len(loaded_models),
            "loaded_models": loaded_models,
            "model_details": model_info,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/ensemble/{coin_code}")
async def get_ensemble_analysis(coin_code: str, days: int = 30):
    """Get detailed ensemble analysis for a coin"""
    if coin_code.upper() not in SUPPORTED_COINS:
        raise HTTPException(status_code=400, detail=f"Unsupported coin: {coin_code}")
    
    try:
        analysis = market_engine.analyze_coin(coin_code.upper(), days)
        if "error" in analysis:
            raise HTTPException(status_code=500, detail=analysis["error"])
        
        ai_analysis = analysis.get("ai_analysis", {})
        
        return {
            "coin": coin_code.upper(),
            "timestamp": analysis["timestamp"],
            "ensemble_analysis": ai_analysis.get("ensemble_analysis", {}),
            "individual_models": ai_analysis.get("individual_models", {}),
            "model_weights": ai_analysis.get("model_weights", {}),
            "final_recommendation": analysis["recommendation"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
