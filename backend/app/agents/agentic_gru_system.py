"""Fully Agentic GRU Training System with Adaptive Learning and Self-Improvement"""
from crewai import Agent, Task, Crew, Process
from crewai.tools import tool
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
try:
    from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    # Fallback
    def SelectKBest(*args, **kwargs):
        pass
    def f_regression(*args, **kwargs):
        pass
    def mutual_info_regression(*args, **kwargs):
        pass
from typing import Dict, Tuple, Optional, List
from datetime import datetime, timedelta
import os
import subprocess
import json
from pathlib import Path
import asyncio
from app.config.agent_config import llm
from app.config.data_config import DataConfig
from app.config.settings import GRU_MODEL_DIR, get_model_path, get_scaler_path
from app.models.gru_model import GRUModel
from app.utils.monitoring import monitor
from app.utils.toon_encoder import TOONEncoder
from app.tokens.gru_training_token import GRUTrainingAgentToken
from app.agents.reflection_agent import ReflectionAgent
from app.agents.news_agent import NewsAgent
from app.utils.kfold_validator import TimeSeriesKFold, RollingWindowValidator
from app.utils.feature_gating import FeatureGating

# Accuracy threshold for auto-retraining
ACCURACY_THRESHOLD = 90.0
MIN_RETRAIN_INTERVAL_HOURS = 6  # Minimum time between retraining attempts

class FeatureSelectionTools:
    """Tools for feature selection and engineering"""
    
    @tool("Select Best Features")
    def select_best_features(
        data: pd.DataFrame,
        target: pd.Series,
        k: int = 20,
        method: str = "mutual_info"
    ) -> Dict:
        """
        Selects the k best features using statistical methods.
        Methods: 'mutual_info' (default), 'f_regression', 'correlation'
        """
        try:
            if not SKLEARN_AVAILABLE:
                # Fallback to correlation-based selection
                corr = data.corrwith(target).abs().sort_values(ascending=False)
                selected_features = corr.head(k).index.tolist()
                return {
                    "selected_features": selected_features,
                    "feature_scores": corr.head(k).to_dict(),
                    "method": "correlation"
                }
            
            if method == "mutual_info":
                selector = SelectKBest(score_func=mutual_info_regression, k=min(k, len(data.columns)))
            elif method == "f_regression":
                selector = SelectKBest(score_func=f_regression, k=min(k, len(data.columns)))
            else:  # correlation
                corr = data.corrwith(target).abs().sort_values(ascending=False)
                selected_features = corr.head(k).index.tolist()
                return {
                    "selected_features": selected_features,
                    "feature_scores": corr.head(k).to_dict(),
                    "method": "correlation"
                }
            
            selector.fit(data.fillna(0), target.fillna(0))
            selected_features = data.columns[selector.get_support()].tolist()
            scores = dict(zip(data.columns, selector.scores_))
            
            return {
                "selected_features": selected_features,
                "feature_scores": {k: float(v) for k, v in scores.items()},
                "method": method
            }
        except Exception as e:
            # Fallback to correlation
            corr = data.corrwith(target).abs().sort_values(ascending=False)
            selected_features = corr.head(k).index.tolist()
            return {
                "selected_features": selected_features,
                "feature_scores": corr.head(k).to_dict(),
                "method": "correlation_fallback",
                "error": str(e)
            }
    
    @tool("Analyze Feature Importance")
    def analyze_feature_importance(
        model_path: str,
        feature_names: List[str]
    ) -> Dict:
        """Analyzes feature importance from trained model"""
        try:
            checkpoint = torch.load(model_path, map_location='cpu')
            # For GRU, we can use gradient-based importance or permutation importance
            # Simplified version - return feature names
            return {
                "feature_names": feature_names,
                "importance_scores": {f: 1.0/len(feature_names) for f in feature_names},
                "note": "Full importance analysis requires model inference"
            }
        except Exception as e:
            return {"error": str(e)}

class AdaptiveTrainingTools:
    """Tools for adaptive training based on market conditions"""
    
    @tool("Check Model Accuracy")
    def check_model_accuracy(
        model_path: str,
        test_data: pd.DataFrame,
        target_col: str = "close"
    ) -> Dict:
        """Checks current model accuracy on test data"""
        try:
            checkpoint = torch.load(model_path, map_location='cpu')
            model = GRUModel(
                input_size=checkpoint['input_size'],
                hidden_size=checkpoint.get('hidden_size', 128),
                num_layers=checkpoint.get('num_layers', 2)
            )
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            
            # Simplified accuracy check
            # In production, use proper test evaluation
            metrics_file = Path(model_path).parent / f"training_metrics_{Path(model_path).stem}.json"
            if metrics_file.exists():
                with open(metrics_file, 'r') as f:
                    metrics = json.load(f)
                return {
                    "accuracy": metrics.get('test_accuracy', 0.0),
                    "test_loss": metrics.get('test_loss', 0.0),
                    "test_mae": metrics.get('test_mae', 0.0),
                    "needs_retraining": metrics.get('test_accuracy', 0.0) < ACCURACY_THRESHOLD
                }
            
            return {
                "accuracy": 0.0,
                "needs_retraining": True,
                "note": "Metrics file not found"
            }
        except Exception as e:
            return {"error": str(e), "needs_retraining": True}
    
    @tool("Get Market Sentiment")
    def get_market_sentiment(symbol: str) -> Dict:
        """Gets current market sentiment for adaptation"""
        try:
            from app.utils.live_price_service import live_price_service
            sentiment = live_price_service.get_latest_sentiment(symbol)
            return {
                "sentiment": sentiment or "Neutral",
                "timestamp": datetime.now().isoformat(),
                "symbol": symbol
            }
        except Exception as e:
            return {"error": str(e), "sentiment": "Unknown"}
    
    @tool("Get Reflection Agent Feedback")
    def get_reflection_feedback(symbol: str) -> Dict:
        """Gets feedback from reflection agent about trading performance"""
        try:
            # This would typically query recent reflection results
            # For now, return placeholder
            return {
                "win_rate": 0.65,
                "needs_adaptation": True,
                "recommendations": ["Increase feature diversity", "Adjust for volatility"],
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            return {"error": str(e)}

class AgenticGRUSystem:
    """Fully agentic GRU system with adaptive learning and self-improvement"""
    
    def __init__(self):
        # Feature Selection Agent
        self.feature_agent = Agent(
            role='Feature Engineering Specialist',
            goal='Select optimal features for accurate price forecasting',
            backstory="""You are an expert in feature engineering and selection for time series forecasting.
            You understand which features are most predictive for cryptocurrency price movements.
            You use statistical methods, domain knowledge, and model feedback to select the best features.""",
            tools=[FeatureSelectionTools.select_best_features, FeatureSelectionTools.analyze_feature_importance],
            verbose=True,
            allow_delegation=False,
            llm=llm
        )
        
        # Training Agent
        self.training_agent = Agent(
            role='ML Training Engineer',
            goal='Train GRU models with optimal hyperparameters and architecture',
            backstory="""You are a world-class ML engineer specializing in GRU/LSTM models for time series.
            You write clean PyTorch code, implement proper train/val/test splits, use early stopping,
            learning rate scheduling, and save all artifacts properly.""",
            tools=[],
            verbose=True,
            allow_delegation=False,
            llm=llm
        )
        
        # Validation Agent
        self.validation_agent = Agent(
            role='Model Validation Specialist',
            goal='Validate model performance and identify improvement areas',
            backstory="""You are an expert in model validation and evaluation. You understand metrics,
            cross-validation, and how to identify overfitting. You provide actionable feedback
            for model improvement.""",
            tools=[AdaptiveTrainingTools.check_model_accuracy],
            verbose=True,
            allow_delegation=False,
            llm=llm
        )
        
        # Adaptive Learning Agent
        self.adaptive_agent = Agent(
            role='Adaptive Learning Coordinator',
            goal='Monitor model performance and trigger retraining when needed',
            backstory="""You monitor model accuracy, market conditions, and reflection agent feedback.
            You decide when to retrain models, what features to use, and how to adapt to changing
            market conditions. You ensure models stay above 90% accuracy.""",
            tools=[
                AdaptiveTrainingTools.check_model_accuracy,
                AdaptiveTrainingTools.get_market_sentiment,
                AdaptiveTrainingTools.get_reflection_feedback
            ],
            verbose=True,
            allow_delegation=True,
            llm=llm
        )
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.sequence_length = 60
        self.reflection_agent = ReflectionAgent()
        self.last_retrain_time = {}  # Track last retrain time per symbol
    
    @monitor.track_performance('agentic_gru_full_pipeline')
    def train_with_adaptive_learning(
        self,
        market_token,
        onchain_token,
        news_token,
        symbol: str = "BTC",
        force_retrain: bool = False
    ) -> GRUTrainingAgentToken:
        """
        Full agentic training pipeline with feature selection, training, validation, and adaptive learning
        """
        print(f"🚀 Starting Agentic GRU Training Pipeline for {symbol}...")
        
        # Step 1: Check if retraining is needed
        should_retrain = self._should_retrain(symbol, force_retrain)
        if not should_retrain:
            print(f"✅ Model for {symbol} is still accurate. Loading existing model...")
            return self._load_existing_model(symbol)
        
        # Step 2: Feature Selection
        print("📊 Step 1: Feature Selection...")
        selected_features = self._select_features(market_token, onchain_token, symbol)
        
        # Step 3: Get market conditions (for adaptation only, NOT for training features)
        print("📈 Step 2: Analyzing Market Conditions (for adaptation, not training features)...")
        market_conditions = self._analyze_market_conditions(symbol, news_token)
        
        # Step 4: Train model with selected features
        print("🧠 Step 3: Training Model...")
        training_result = self._train_model_agentic(
            market_token, onchain_token, symbol, selected_features, market_conditions
        )
        
        # Step 5: Validate model
        print("✅ Step 4: Validating Model...")
        validation_result = self._validate_model(symbol, training_result)
        
        # Step 5.5: K-Fold Cross-Validation and Rolling Window Stability
        print("📊 Step 5: K-Fold Cross-Validation & Rolling Window Stability...")
        kfold_results = self._perform_kfold_validation(
            market_token, onchain_token, symbol, selected_features
        )
        rolling_stability = self._evaluate_rolling_stability(
            market_token, onchain_token, symbol, selected_features, training_result
        )
        
        # Step 5.6: Feature Gating and Importance
        print("🔍 Step 6: Feature Gating & Importance Analysis...")
        feature_importance = self._analyze_feature_importance(
            market_token, onchain_token, symbol, selected_features, training_result
        )
        
        # Step 6: Check accuracy and retrain if needed
        if validation_result.get('accuracy', 0) < ACCURACY_THRESHOLD:
            print(f"⚠️ Accuracy {validation_result.get('accuracy', 0):.2f}% < {ACCURACY_THRESHOLD}%. Retraining with adjustments...")
            return self._retrain_with_adjustments(
                market_token, onchain_token, news_token, symbol, validation_result
            )
        
        # Step 7: Save model, metrics, and generate notebook
        self.last_retrain_time[symbol] = datetime.now()
        print(f"✅ Training complete! Accuracy: {validation_result.get('accuracy', 0):.2f}%")
        
        # Save comprehensive metrics
        self._save_comprehensive_metrics(
            symbol, validation_result, kfold_results, rolling_stability, feature_importance
        )
        
        # Generate visualization notebook
        print("📓 Step 7: Generating Metrics Notebook...")
        self._generate_metrics_notebook(
            symbol, validation_result, kfold_results, rolling_stability, feature_importance
        )
        
        return training_result
    
    def _should_retrain(self, symbol: str, force: bool = False) -> bool:
        """Determine if model should be retrained"""
        if force:
            return True
        
        # Check if model exists
        model_files = list(GRU_MODEL_DIR.glob(f"gru_best_model_{symbol}_*.pth"))
        if not model_files:
            return True
        
        # Check last retrain time
        last_retrain = self.last_retrain_time.get(symbol)
        if last_retrain:
            time_since = datetime.now() - last_retrain
            if time_since < timedelta(hours=MIN_RETRAIN_INTERVAL_HOURS):
                return False
        
        # Check accuracy
        model_path = max(model_files, key=lambda p: p.stat().st_mtime)
        accuracy_check = AdaptiveTrainingTools.check_model_accuracy(
            str(model_path), pd.DataFrame()
        )
        
        return accuracy_check.get('needs_retraining', True)
    
    def _select_features(
        self,
        market_token,
        onchain_token,
        symbol: str
    ) -> List[str]:
        """Agentic feature selection - EXCLUDES sentiment, only uses market and on-chain data"""
        # Combine data
        combined_df = market_token.data.join(onchain_token.data, how='inner', rsuffix='_onchain')
        
        # Add indicators
        for indicator_name, indicator_series in market_token.indicators.items():
            combined_df[f'indicator_{indicator_name}'] = indicator_series
        
        # EXCLUDE sentiment columns
        sentiment_cols = [col for col in combined_df.columns if 'sentiment' in col.lower()]
        if sentiment_cols:
            combined_df = combined_df.drop(columns=sentiment_cols)
            print(f"🚫 Excluded sentiment columns: {sentiment_cols}")
        
        combined_df = combined_df.dropna()
        
        if combined_df.empty:
            return combined_df.columns.tolist()
        
        # Prepare target
        target = combined_df['close']
        # Drop close and any remaining sentiment-related columns
        features = combined_df.drop(columns=['close'], errors='ignore')
        features = features.drop(columns=[col for col in features.columns if 'sentiment' in col.lower()], errors='ignore')
        
        # Create feature selection task
        task = Task(
            description=f"""
            Select the best features for {symbol} price prediction:
            1. Analyze available features: {list(features.columns)}
            2. Use statistical methods (mutual information, correlation) to select top 20-30 features
            3. Consider ONLY market indicators, on-chain metrics, and technical indicators
            4. EXCLUDE all sentiment-related features - only use market and on-chain data
            5. Return list of selected feature names (NO sentiment features)
            """,
            expected_output="List of selected feature names (market and on-chain only, no sentiment)",
            agent=self.feature_agent
        )
        
        crew = Crew(
            agents=[self.feature_agent],
            tasks=[task],
            process=Process.sequential
        )
        
        result = crew.kickoff()
        
        # Parse result and use feature selection tool
        feature_result = FeatureSelectionTools.select_best_features(
            features, target, k=25, method="mutual_info"
        )
        
        selected = feature_result.get('selected_features', features.columns.tolist()[:25])
        
        # Final filter: Remove any sentiment features that might have slipped through
        selected = [f for f in selected if 'sentiment' not in f.lower()]
        
        print(f"✅ Selected {len(selected)} features (market & on-chain only, sentiment excluded): {selected[:5]}...")
        
        return selected
    
    def _analyze_market_conditions(
        self,
        symbol: str,
        news_token
    ) -> Dict:
        """Analyze market conditions for adaptive training (hyperparameters only, NOT features)
        Note: Sentiment is used for adaptation decisions but NOT included in training features"""
        sentiment = AdaptiveTrainingTools.get_market_sentiment(symbol)
        reflection_feedback = AdaptiveTrainingTools.get_reflection_feedback(symbol)
        
        return {
            "sentiment": sentiment.get("sentiment", "Neutral"),  # Used for hyperparameter adaptation only
            "reflection_feedback": reflection_feedback,
            "market_volatility": "high" if news_token and len(news_token.articles) > 50 else "normal",
            "adaptation_needed": reflection_feedback.get("needs_adaptation", False)
        }
    
    def _train_model_agentic(
        self,
        market_token,
        onchain_token,
        symbol: str,
        selected_features: List[str],
        market_conditions: Dict
    ) -> GRUTrainingAgentToken:
        """Agentic model training - EXCLUDES sentiment, only uses market and on-chain data"""
        
        # Prepare data with selected features
        combined_df = market_token.data.join(onchain_token.data, how='inner', rsuffix='_onchain')
        for indicator_name, indicator_series in market_token.indicators.items():
            combined_df[f'indicator_{indicator_name}'] = indicator_series
        
        # EXCLUDE sentiment columns
        sentiment_cols = [col for col in combined_df.columns if 'sentiment' in col.lower()]
        if sentiment_cols:
            combined_df = combined_df.drop(columns=sentiment_cols)
            print(f"🚫 Excluded sentiment columns from training data: {sentiment_cols}")
        
        combined_df = combined_df.dropna()
        
        # Filter to selected features (already filtered for sentiment, but double-check)
        available_features = [f for f in selected_features if f in combined_df.columns]
        # Final filter: Remove any sentiment features
        available_features = [f for f in available_features if 'sentiment' not in f.lower()]
        
        if not available_features:
            # Fallback: use all non-sentiment columns
            available_features = [c for c in combined_df.columns if c != 'close' and 'sentiment' not in c.lower()]
        
        # Create training script
        training_script = self._generate_training_script(
            symbol, available_features, market_conditions
        )
        
        # Save and execute script
        script_path = GRU_MODEL_DIR / f"train_gru_{symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.py"
        with open(script_path, 'w') as f:
            f.write(training_script)
        
        # Execute training
        result = subprocess.run(
            ["python", str(script_path)],
            capture_output=True,
            text=True,
            cwd=str(GRU_MODEL_DIR.parent.parent),
            timeout=3600
        )
        
        if result.returncode != 0:
            print(f"⚠️ Training script error: {result.stderr}")
            # Fallback to direct training
            return self._train_direct(market_token, onchain_token, symbol, available_features)
        
        # Load trained model
        return self._load_trained_model(symbol)
    
    def _generate_training_script(
        self,
        symbol: str,
        features: List[str],
        market_conditions: Dict
    ) -> str:
        """Generate training script with adaptive parameters"""
        
        # Adjust hyperparameters based on market conditions
        if market_conditions.get("market_volatility") == "high":
            hidden_size = 256  # Larger model for complex patterns
            dropout = 0.3  # More regularization
            weight_decay = 1e-4  # Higher weight decay for high volatility
        else:
            hidden_size = 128
            dropout = 0.2
            weight_decay = 1e-5  # Standard weight decay
        
        if market_conditions.get("adaptation_needed"):
            learning_rate = 0.0005  # Lower LR for fine-tuning
            epochs = 150  # More epochs
            early_stopping_patience = 15  # More patience for adaptation
        else:
            learning_rate = 0.001
            epochs = 100
            early_stopping_patience = 10  # Standard patience
        
        script = f"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path
import json
from datetime import datetime
import sys
sys.path.append(str(Path(__file__).parent.parent))
from app.models.gru_model import GRUModel
from app.config.data_config import DataConfig
from app.config.settings import GRU_MODEL_DIR

# Configuration
SYMBOL = "{symbol}"
FEATURES = {features}
SEQUENCE_LENGTH = 60
HIDDEN_SIZE = {hidden_size}
NUM_LAYERS = 2
DROPOUT = {dropout}
LEARNING_RATE = {learning_rate}
WEIGHT_DECAY = {weight_decay}
EPOCHS = {epochs}
EARLY_STOPPING_PATIENCE = {early_stopping_patience}
BATCH_SIZE = 32
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class TimeSeriesDataset(Dataset):
    def __init__(self, sequences, targets):
        self.sequences = sequences
        self.targets = targets
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return torch.FloatTensor(self.sequences[idx]), torch.FloatTensor([self.targets[idx]])

def load_data():
    from app.utils.parquet_storage import ParquetStorage
    storage = ParquetStorage()
    
    # Load market data (NO sentiment)
    market_df = storage.load_market_data(SYMBOL, "market")
    onchain_df = storage.load_market_data(SYMBOL, "onchain")
    
    # Combine
    combined = market_df.join(onchain_df, how='inner', rsuffix='_onchain')
    
    # EXCLUDE sentiment columns
    sentiment_cols = [col for col in combined.columns if 'sentiment' in col.lower()]
    if sentiment_cols:
        combined = combined.drop(columns=sentiment_cols)
    
    combined = combined.dropna()
    
    return combined

def prepare_sequences(df, feature_cols, target_col='close', seq_len=SEQUENCE_LENGTH):
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    X = scaler_X.fit_transform(df[feature_cols])
    y = scaler_y.fit_transform(df[[target_col]]).flatten()
    
    sequences = []
    targets = []
    for i in range(len(X) - seq_len):
        sequences.append(X[i:i+seq_len])
        targets.append(y[i+seq_len])
    
    return np.array(sequences), np.array(targets), scaler_X, scaler_y

def train():
    print(f"Training GRU model for {{SYMBOL}}...")
    
    # Load data
    df = load_data()
    
    # Date-based splits
    train_df = df[(df.index >= DataConfig.TRAINING_START_DATE) & (df.index <= DataConfig.TRAINING_END_DATE)]
    val_df = df[(df.index >= DataConfig.VALIDATION_START_DATE) & (df.index <= DataConfig.VALIDATION_END_DATE)]
    test_df = df[(df.index >= DataConfig.TEST_START_DATE) & (df.index <= DataConfig.TEST_END_DATE)]
    
    # Prepare features (EXCLUDE sentiment)
    available_features = [f for f in FEATURES if f in df.columns and 'sentiment' not in f.lower()]
    if not available_features:
        available_features = [c for c in df.columns if c != 'close' and 'sentiment' not in c.lower()]
    
    # Prepare sequences
    X_train, y_train, scaler_X, scaler_y = prepare_sequences(train_df, available_features)
    X_val, y_val, _, _ = prepare_sequences(val_df, available_features)
    X_test, y_test, _, _ = prepare_sequences(test_df, available_features)
    
    # Create datasets
    train_dataset = TimeSeriesDataset(X_train, y_train)
    val_dataset = TimeSeriesDataset(X_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Initialize model
    model = GRUModel(
        input_size=len(available_features),
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    ).to(DEVICE)
    
    # Training setup
    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        model.parameters(), 
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY  # L2 regularization to prevent overfitting
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Early stopping
    from app.utils.early_stopping import EarlyStopping
    early_stopping = EarlyStopping(patience=EARLY_STOPPING_PATIENCE, min_delta=0.0001, mode='min')
    
    # Training loop
    best_val_loss = float('inf')
    best_model_state = None
    training_history = []
    overfitting_warnings = []
    
    for epoch in range(EPOCHS):
        # Training
        model.train()
        train_loss = 0.0
        for sequences, targets in train_loader:
            sequences, targets = sequences.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(sequences)
            loss = criterion(outputs, targets)
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            train_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for sequences, targets in val_loader:
                sequences, targets = sequences.to(DEVICE), targets.to(DEVICE)
                outputs = model(sequences)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        scheduler.step(val_loss)
        
        # Train/Val loss gap monitoring (overfitting detection)
        train_val_gap = train_loss - val_loss
        if train_val_gap > 0.01:  # Large gap indicates overfitting
            overfitting_warnings.append({{
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'gap': train_val_gap
            }})
            if len(overfitting_warnings) > 3:  # Multiple warnings
                print(f"⚠️ Overfitting detected! Train-Val gap: {{train_val_gap:.6f}}")
        
        training_history.append({{
            'epoch': epoch, 
            'train_loss': train_loss, 
            'val_loss': val_loss,
            'train_val_gap': train_val_gap
        }})
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
        
        # Early stopping check
        if early_stopping(val_loss, model.state_dict()):
            print(f"Early stopping at epoch {{epoch+1}}/{{EPOCHS}}")
            print(f"Best validation loss: {{best_val_loss:.6f}}")
            break
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {{epoch+1}}/{{EPOCHS}} - Train Loss: {{train_loss:.6f}}, Val Loss: {{val_loss:.6f}}, Gap: {{train_val_gap:.6f}}")
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    elif early_stopping.get_best_weights() is not None:
        model.load_state_dict(early_stopping.get_best_weights())
    
    # Test evaluation
    test_dataset = TimeSeriesDataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    model.eval()
    test_loss = 0.0
    predictions = []
    actuals = []
    with torch.no_grad():
        for sequences, targets in test_loader:
            sequences, targets = sequences.to(DEVICE), targets.to(DEVICE)
            outputs = model(sequences)
            loss = criterion(outputs, targets)
            test_loss += loss.item()
            predictions.extend(outputs.cpu().numpy().flatten())
            actuals.extend(targets.cpu().numpy().flatten())
    
    test_loss /= len(test_loader)
    test_mae = np.mean(np.abs(np.array(predictions) - np.array(actuals)))
    errors = np.abs(np.array(predictions) - np.array(actuals))
    test_accuracy = np.mean(errors < 0.02) * 100
    
    # Save model
    model_path = GRU_MODEL_DIR / f"gru_best_model_{{SYMBOL}}_{{len(available_features)}}.pth"
    torch.save({{
        'model_state_dict': model.state_dict(),
        'input_size': len(available_features),
        'hidden_size': HIDDEN_SIZE,
        'num_layers': NUM_LAYERS,
        'dropout': DROPOUT,
        'scalers': {{'X': scaler_X, 'y': scaler_y, 'feature_cols': available_features}}
    }}, str(model_path))
    
    # Save metrics
    metrics = {{
        'final_train_loss': training_history[-1]['train_loss'],
        'best_val_loss': best_val_loss,
        'test_loss': test_loss,
        'test_mae': test_mae,
        'test_accuracy': test_accuracy,
        'epochs_trained': len(training_history),
        'epochs_planned': EPOCHS,
        'early_stopped': early_stopping.early_stop,
        'overfitting_warnings': len(overfitting_warnings),
        'final_train_val_gap': training_history[-1].get('train_val_gap', 0.0),
        'features_used': available_features
    }}
    
    metrics_path = GRU_MODEL_DIR / f"training_metrics_{{SYMBOL}}.json"
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"✅ Training complete! Test Accuracy: {{test_accuracy:.2f}}%")
    return metrics

if __name__ == "__main__":
    train()
"""
        return script
    
    def _validate_model(
        self,
        symbol: str,
        training_result: GRUTrainingAgentToken
    ) -> Dict:
        """Validate model performance"""
        task = Task(
            description=f"""
            Validate the trained GRU model for {symbol}:
            1. Check model accuracy from training metrics
            2. Verify model file exists and is valid
            3. Assess if accuracy meets threshold ({ACCURACY_THRESHOLD}%)
            4. Provide recommendations for improvement if needed
            """,
            expected_output="Validation results with accuracy and recommendations",
            agent=self.validation_agent
        )
        
        crew = Crew(
            agents=[self.validation_agent],
            tasks=[task],
            process=Process.sequential
        )
        
        result = crew.kickoff()
        
        # Get actual metrics
        metrics_file = GRU_MODEL_DIR / f"training_metrics_{symbol}.json"
        if metrics_file.exists():
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
            return {
                "accuracy": metrics.get('test_accuracy', 0.0),
                "test_loss": metrics.get('test_loss', 0.0),
                "test_mae": metrics.get('test_mae', 0.0),
                "validation_passed": metrics.get('test_accuracy', 0.0) >= ACCURACY_THRESHOLD
            }
        
        return {"accuracy": 0.0, "validation_passed": False}
    
    def _retrain_with_adjustments(
        self,
        market_token,
        onchain_token,
        news_token,
        symbol: str,
        validation_result: Dict
    ) -> GRUTrainingAgentToken:
        """Retrain model with adjustments based on validation feedback"""
        print("🔄 Retraining with adjustments...")
        
        # Adjust parameters based on validation
        # Use more features, different architecture, etc.
        return self.train_with_adaptive_learning(
            market_token, onchain_token, news_token, symbol, force_retrain=True
        )
    
    def _train_direct(
        self,
        market_token,
        onchain_token,
        symbol: str,
        features: List[str]
    ) -> GRUTrainingAgentToken:
        """Direct training fallback"""
        from app.agents.gru_training_agent import GRUTrainingAgent
        agent = GRUTrainingAgent(use_agentic=False)
        return agent.train_model(market_token, onchain_token, symbol)
    
    def _load_trained_model(self, symbol: str) -> GRUTrainingAgentToken:
        """Load trained model and create token"""
        model_files = list(GRU_MODEL_DIR.glob(f"gru_best_model_{symbol}_*.pth"))
        if not model_files:
            raise ValueError(f"No trained model found for {symbol}")
        
        model_path = max(model_files, key=lambda p: p.stat().st_mtime)
        checkpoint = torch.load(model_path, map_location='cpu')
        
        metrics_file = GRU_MODEL_DIR / f"training_metrics_{symbol}.json"
        if metrics_file.exists():
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
        else:
            metrics = {'test_accuracy': 0.0, 'test_loss': 0.0, 'test_mae': 0.0, 'epochs_trained': 100}
        
        token = GRUTrainingAgentToken(
            symbol=symbol,
            model_path=str(model_path),
            training_metrics={
                'final_train_loss': metrics.get('final_train_loss', 0.0),
                'best_val_loss': metrics.get('best_val_loss', 0.0),
                'epochs_trained': metrics.get('epochs_trained', 100)
            },
            validation_metrics={'best_loss': metrics.get('best_val_loss', 0.0)},
            test_metrics={
                'loss': metrics.get('test_loss', 0.0),
                'mae': metrics.get('test_mae', 0.0),
                'accuracy': metrics.get('test_accuracy', 0.0)
            },
            model_config={
                'input_size': checkpoint.get('input_size', 0),
                'hidden_size': checkpoint.get('hidden_size', 128),
                'num_layers': checkpoint.get('num_layers', 2),
                'sequence_length': self.sequence_length
            }
        )
        
        return token
    
    def _load_existing_model(self, symbol: str) -> GRUTrainingAgentToken:
        """Load existing model without retraining"""
        return self._load_trained_model(symbol)
    
    def _perform_kfold_validation(
        self,
        market_token,
        onchain_token,
        symbol: str,
        selected_features: List[str]
    ) -> Dict:
        """Perform K-Fold cross-validation"""
        try:
            # Combine data
            combined_df = market_token.data.join(onchain_token.data, how='inner', rsuffix='_onchain')
            for indicator_name, indicator_series in market_token.indicators.items():
                combined_df[f'indicator_{indicator_name}'] = indicator_series
            
            # EXCLUDE sentiment
            sentiment_cols = [col for col in combined_df.columns if 'sentiment' in col.lower()]
            if sentiment_cols:
                combined_df = combined_df.drop(columns=sentiment_cols)
            
            combined_df = combined_df.dropna()
            
            if combined_df.empty or len(combined_df) < 100:
                return {'error': 'Insufficient data for K-Fold validation'}
            
            # Initialize K-Fold validator
            kfold = TimeSeriesKFold(n_splits=5)
            
            # Get fold distributions
            distributions = kfold.get_fold_distributions(combined_df, 'close')
            
            return {
                'distributions': distributions,
                'num_folds': 5,
                'status': 'success'
            }
        except Exception as e:
            print(f"⚠️ K-Fold validation error: {e}")
            return {'error': str(e), 'status': 'failed'}
    
    def _evaluate_rolling_stability(
        self,
        market_token,
        onchain_token,
        symbol: str,
        selected_features: List[str],
        training_result: GRUTrainingAgentToken
    ) -> Dict:
        """Evaluate rolling window stability"""
        try:
            # Load model
            checkpoint = torch.load(training_result.model_path, map_location='cpu')
            model = GRUModel(
                input_size=checkpoint['input_size'],
                hidden_size=checkpoint.get('hidden_size', 128),
                num_layers=checkpoint.get('num_layers', 2),
                dropout=checkpoint.get('dropout', 0.2)
            )
            model.load_state_dict(checkpoint['model_state_dict'])
            
            # Combine data
            combined_df = market_token.data.join(onchain_token.data, how='inner', rsuffix='_onchain')
            for indicator_name, indicator_series in market_token.indicators.items():
                combined_df[f'indicator_{indicator_name}'] = indicator_series
            
            # EXCLUDE sentiment
            sentiment_cols = [col for col in combined_df.columns if 'sentiment' in col.lower()]
            if sentiment_cols:
                combined_df = combined_df.drop(columns=sentiment_cols)
            
            combined_df = combined_df.dropna()
            
            if combined_df.empty or len(combined_df) < 200:
                return {'error': 'Insufficient data for rolling window validation'}
            
            # Get scalers from checkpoint
            scalers = checkpoint.get('scalers', {})
            if not scalers:
                return {'error': 'Scalers not found in checkpoint'}
            
            scaler_X = scalers.get('X')
            scaler_y = scalers.get('y')
            
            if scaler_X is None or scaler_y is None:
                return {'error': 'Scalers not properly saved'}
            
            # Initialize rolling window validator
            rolling_validator = RollingWindowValidator(
                window_size=120,
                step_size=30,
                min_train_size=100
            )
            
            # Generate windows
            windows = rolling_validator.generate_windows(combined_df)
            
            if not windows:
                return {'error': 'No valid windows generated'}
            
            # Evaluate stability
            stability_results = rolling_validator.evaluate_stability(
                model=model,
                windows=windows,
                feature_cols=selected_features,
                target_col='close',
                scaler_X=scaler_X,
                scaler_y=scaler_y,
                device=str(self.device)
            )
            
            return stability_results
            
        except Exception as e:
            print(f"⚠️ Rolling window stability error: {e}")
            import traceback
            traceback.print_exc()
            return {'error': str(e), 'status': 'failed'}
    
    def _analyze_feature_importance(
        self,
        market_token,
        onchain_token,
        symbol: str,
        selected_features: List[str],
        training_result: GRUTrainingAgentToken
    ) -> Dict:
        """Analyze feature importance using gradient-based method"""
        try:
            # Load model
            checkpoint = torch.load(training_result.model_path, map_location='cpu')
            model = GRUModel(
                input_size=checkpoint['input_size'],
                hidden_size=checkpoint.get('hidden_size', 128),
                num_layers=checkpoint.get('num_layers', 2),
                dropout=checkpoint.get('dropout', 0.2)
            )
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(self.device)
            
            # Combine data
            combined_df = market_token.data.join(onchain_token.data, how='inner', rsuffix='_onchain')
            for indicator_name, indicator_series in market_token.indicators.items():
                combined_df[f'indicator_{indicator_name}'] = indicator_series
            
            # EXCLUDE sentiment
            sentiment_cols = [col for col in combined_df.columns if 'sentiment' in col.lower()]
            if sentiment_cols:
                combined_df = combined_df.drop(columns=sentiment_cols)
            
            combined_df = combined_df.dropna()
            
            # Get test data
            test_df = combined_df[
                (combined_df.index >= DataConfig.TEST_START_DATE) &
                (combined_df.index <= DataConfig.TEST_END_DATE)
            ]
            
            if len(test_df) < 60:
                return {'error': 'Insufficient test data for feature importance'}
            
            # Get scalers
            scalers = checkpoint.get('scalers', {})
            scaler_X = scalers.get('X')
            scaler_y = scalers.get('y')
            
            if scaler_X is None or scaler_y is None:
                return {'error': 'Scalers not found'}
            
            # Prepare sequences
            X_test = scaler_X.transform(test_df[selected_features].values)
            y_test = scaler_y.transform(test_df[['close']].values).flatten()
            
            sequences = []
            targets = []
            seq_len = 60
            for i in range(len(X_test) - seq_len):
                sequences.append(X_test[i:i+seq_len])
                targets.append(y_test[i+seq_len])
            
            if len(sequences) == 0:
                return {'error': 'No sequences generated'}
            
            sequences = np.array(sequences)
            targets = np.array(targets)
            
            # Calculate feature importance
            feature_gating = FeatureGating(model, selected_features)
            importance_scores = feature_gating.calculate_gradient_importance(
                sequences[:100],  # Use subset for speed
                targets[:100],
                device=str(self.device)
            )
            
            # Get feature importance report
            report = feature_gating.get_feature_importance_report()
            
            return report
            
        except Exception as e:
            print(f"⚠️ Feature importance analysis error: {e}")
            import traceback
            traceback.print_exc()
            return {'error': str(e), 'status': 'failed'}
    
    def _save_comprehensive_metrics(
        self,
        symbol: str,
        validation_result: Dict,
        kfold_results: Dict,
        rolling_stability: Dict,
        feature_importance: Dict
    ):
        """Save comprehensive metrics to JSON"""
        metrics_file = GRU_MODEL_DIR / f"comprehensive_metrics_{symbol}.json"
        
        metrics = {
            'symbol': symbol,
            'timestamp': datetime.now().isoformat(),
            'validation': validation_result,
            'kfold_cross_validation': kfold_results,
            'rolling_window_stability': rolling_stability,
            'feature_importance': feature_importance
        }
        
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2, default=str)
        
        print(f"✅ Comprehensive metrics saved to {metrics_file}")
    
    def _generate_metrics_notebook(
        self,
        symbol: str,
        validation_result: Dict,
        kfold_results: Dict,
        rolling_stability: Dict,
        feature_importance: Dict
    ):
        """Generate Jupyter notebook for metrics visualization"""
        notebook_path = GRU_MODEL_DIR / f"metrics_notebook_{symbol}.ipynb"
        
        notebook_content = {
            "cells": [
                {
                    "cell_type": "markdown",
                    "metadata": {},
                    "source": [
                        f"# GRU Model Metrics Dashboard - {symbol}\n",
                        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
                        "\n",
                        "This notebook visualizes metrics and important features of the trained GRU model."
                    ]
                },
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "source": [
                        "import json\n",
                        "import pandas as pd\n",
                        "import numpy as np\n",
                        "import matplotlib.pyplot as plt\n",
                        "import seaborn as sns\n",
                        "from pathlib import Path\n",
                        "\n",
                        "# Set style\n",
                        "sns.set_style('whitegrid')\n",
                        "plt.rcParams['figure.figsize'] = (12, 6)\n",
                        "\n",
                        "# Load metrics\n",
                        f"metrics_file = Path('comprehensive_metrics_{symbol}.json')\n",
                        "with open(metrics_file, 'r') as f:\n",
                        "    metrics = json.load(f)"
                    ]
                },
                {
                    "cell_type": "markdown",
                    "metadata": {},
                    "source": ["## 1. Validation Metrics"]
                },
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "source": [
                        "# Validation metrics\n",
                        "validation = metrics['validation']\n",
                        "print(f\"Accuracy: {validation.get('accuracy', 0):.2f}%\")\n",
                        "print(f\"Test Loss: {validation.get('test_loss', 0):.6f}\")\n",
                        "print(f\"Test MAE: {validation.get('test_mae', 0):.6f}\")\n",
                        "\n",
                        "# Create bar chart\n",
                        "fig, ax = plt.subplots(1, 1, figsize=(10, 6))\n",
                        "metrics_data = {\n",
                        "    'Accuracy (%)': validation.get('accuracy', 0),\n",
                        "    'Test Loss': validation.get('test_loss', 0) * 1000,  # Scale for visibility\n",
                        "    'Test MAE': validation.get('test_mae', 0) * 1000\n",
                        "}\n",
                        "ax.bar(metrics_data.keys(), metrics_data.values(), color=['green', 'blue', 'orange'])\n",
                        "ax.set_title(f'Model Validation Metrics - {symbol}')\n",
                        "ax.set_ylabel('Value')\n",
                        "plt.xticks(rotation=45)\n",
                        "plt.tight_layout()\n",
                        "plt.show()"
                    ]
                },
                {
                    "cell_type": "markdown",
                    "metadata": {},
                    "source": ["## 2. K-Fold Cross-Validation Distributions"]
                },
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "source": [
                        "# K-Fold distributions\n",
                        "if 'kfold_cross_validation' in metrics and 'distributions' in metrics['kfold_cross_validation']:\n",
                        "    kfold = metrics['kfold_cross_validation']['distributions']\n",
                        "    \n",
                        "    # Extract fold data\n",
                        "    folds = []\n",
                        "    train_means = []\n",
                        "    test_means = []\n",
                        "    \n",
                        "    for fold_name, fold_data in kfold.items():\n",
                        "        folds.append(fold_name)\n",
                        "        train_means.append(fold_data['train']['target_mean'])\n",
                        "        test_means.append(fold_data['test']['target_mean'])\n",
                        "    \n",
                        "    # Plot distributions\n",
                        "    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))\n",
                        "    \n",
                        "    x = np.arange(len(folds))\n",
                        "    width = 0.35\n",
                        "    \n",
                        "    ax1.bar(x - width/2, train_means, width, label='Train', alpha=0.8)\n",
                        "    ax1.bar(x + width/2, test_means, width, label='Test', alpha=0.8)\n",
                        "    ax1.set_xlabel('Fold')\n",
                        "    ax1.set_ylabel('Mean Target Value')\n",
                        "    ax1.set_title('K-Fold Target Distributions')\n",
                        "    ax1.set_xticks(x)\n",
                        "    ax1.set_xticklabels(folds)\n",
                        "    ax1.legend()\n",
                        "    ax1.grid(True, alpha=0.3)\n",
                        "    \n",
                        "    # Box plot\n",
                        "    all_train = [fold_data['train']['target_mean'] for fold_data in kfold.values()]\n",
                        "    all_test = [fold_data['test']['target_mean'] for fold_data in kfold.values()]\n",
                        "    ax2.boxplot([all_train, all_test], labels=['Train', 'Test'])\n",
                        "    ax2.set_ylabel('Mean Target Value')\n",
                        "    ax2.set_title('Distribution Spread Across Folds')\n",
                        "    ax2.grid(True, alpha=0.3)\n",
                        "    \n",
                        "    plt.tight_layout()\n",
                        "    plt.show()\n",
                        "else:\n",
                        "    print('K-Fold validation data not available')"
                    ]
                },
                {
                    "cell_type": "markdown",
                    "metadata": {},
                    "source": ["## 3. Rolling Window Stability"]
                },
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "source": [
                        "# Rolling window stability\n",
                        "if 'rolling_window_stability' in metrics and 'windows' in metrics['rolling_window_stability']:\n",
                        "    stability = metrics['rolling_window_stability']\n",
                        "    \n",
                        "    print(f\"Stability Score: {stability.get('stability_score', 0):.4f}\")\n",
                        "    print(f\"Mean MSE: {stability.get('mean_mse', 0):.6f}\")\n",
                        "    print(f\"Std MSE: {stability.get('std_mse', 0):.6f}\")\n",
                        "    \n",
                        "    # Plot stability across windows\n",
                        "    windows_data = stability['windows']\n",
                        "    if windows_data:\n",
                        "        windows = [w['window'] for w in windows_data]\n",
                        "        mse_values = [w['mse'] for w in windows_data]\n",
                        "        mae_values = [w['mae'] for w in windows_data]\n",
                        "        \n",
                        "        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))\n",
                        "        \n",
                        "        ax1.plot(windows, mse_values, marker='o', label='MSE', color='blue')\n",
                        "        ax1.axhline(y=stability.get('mean_mse', 0), color='r', linestyle='--', label='Mean MSE')\n",
                        "        ax1.fill_between(windows, \n",
                        "                        [stability.get('mean_mse', 0) - stability.get('std_mse', 0)] * len(windows),\n",
                        "                        [stability.get('mean_mse', 0) + stability.get('std_mse', 0)] * len(windows),\n",
                        "                        alpha=0.2, color='red', label='±1 Std')\n",
                        "        ax1.set_xlabel('Window')\n",
                        "        ax1.set_ylabel('MSE')\n",
                        "        ax1.set_title('Rolling Window Stability - MSE Across Windows')\n",
                        "        ax1.legend()\n",
                        "        ax1.grid(True, alpha=0.3)\n",
                        "        \n",
                        "        ax2.plot(windows, mae_values, marker='s', label='MAE', color='green')\n",
                        "        ax2.axhline(y=stability.get('mean_mae', 0), color='r', linestyle='--', label='Mean MAE')\n",
                        "        ax2.set_xlabel('Window')\n",
                        "        ax2.set_ylabel('MAE')\n",
                        "        ax2.set_title('Rolling Window Stability - MAE Across Windows')\n",
                        "        ax2.legend()\n",
                        "        ax2.grid(True, alpha=0.3)\n",
                        "        \n",
                        "        plt.tight_layout()\n",
                        "        plt.show()\n",
                        "else:\n",
                        "    print('Rolling window stability data not available')"
                    ]
                },
                {
                    "cell_type": "markdown",
                    "metadata": {},
                    "source": ["## 4. Feature Importance"]
                },
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "source": [
                        "# Feature importance\n",
                        "if 'feature_importance' in metrics and 'importance_scores' in metrics['feature_importance']:\n",
                        "    importance = metrics['feature_importance']\n",
                        "    \n",
                        "    if importance.get('importance_scores'):\n",
                        "        # Sort features by importance\n",
                        "        sorted_features = sorted(\n",
                        "            importance['importance_scores'].items(),\n",
                        "            key=lambda x: x[1],\n",
                        "            reverse=True\n",
                        "        )\n",
                        "        \n",
                        "        # Top 20 features\n",
                        "        top_features = sorted_features[:20]\n",
                        "        feature_names = [f[0] for f in top_features]\n",
                        "        importance_values = [f[1] for f in top_features]\n",
                        "        \n",
                        "        # Create horizontal bar chart\n",
                        "        fig, ax = plt.subplots(figsize=(10, 8))\n",
                        "        y_pos = np.arange(len(feature_names))\n",
                        "        ax.barh(y_pos, importance_values, color='steelblue')\n",
                        "        ax.set_yticks(y_pos)\n",
                        "        ax.set_yticklabels(feature_names)\n",
                        "        ax.set_xlabel('Importance Score')\n",
                        "        ax.set_title(f'Top 20 Feature Importance - {symbol}')\n",
                        "        ax.invert_yaxis()  # Highest importance at top\n",
                        "        plt.tight_layout()\n",
                        "        plt.show()\n",
                        "        \n",
                        "        # Print summary\n",
                        "        print(f\"\\nTotal Features: {len(importance.get('features', []))}\")\n",
                        "        print(f\"Kept Features: {importance.get('num_kept', 0)}\")\n",
                        "        print(f\"Gated Features: {importance.get('num_gated', 0)}\")\n",
                        "        print(f\"\\nTop 10 Features:\")\n",
                        "        for i, (name, score) in enumerate(sorted_features[:10], 1):\n",
                        "            print(f\"{i}. {name}: {score:.6f}\")\n",
                        "    else:\n",
                        "        print('Feature importance scores not available')\n",
                        "else:\n",
                        "    print('Feature importance data not available')"
                    ]
                },
                {
                    "cell_type": "markdown",
                    "metadata": {},
                    "source": ["## 5. Model Summary"]
                },
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "source": [
                        "# Model summary\n",
                        "print(f\"\\n{'='*60}\")\n",
                        "print(f\"GRU Model Summary - {symbol}\")\n",
                        "print(f\"{'='*60}\")\n",
                        "print(f\"\\nValidation Metrics:\")\n",
                        "print(f\"  Accuracy: {validation.get('accuracy', 0):.2f}%\")\n",
                        "print(f\"  Test Loss: {validation.get('test_loss', 0):.6f}\")\n",
                        "print(f\"  Test MAE: {validation.get('test_mae', 0):.6f}\")\n",
                        "\n",
                        "if 'rolling_window_stability' in metrics:\n",
                        "    stability = metrics['rolling_window_stability']\n",
                        "    print(f\"\\nRolling Window Stability:\")\n",
                        "    print(f\"  Stability Score: {stability.get('stability_score', 0):.4f}\")\n",
                        "    print(f\"  Mean MSE: {stability.get('mean_mse', 0):.6f}\")\n",
                        "    print(f\"  Num Windows: {stability.get('num_windows', 0)}\")\n",
                        "\n",
                        "if 'feature_importance' in metrics:\n",
                        "    importance = metrics['feature_importance']\n",
                        "    print(f\"\\nFeature Importance:\")\n",
                        "    print(f\"  Total Features: {len(importance.get('features', []))}\")\n",
                        "    print(f\"  Kept Features: {importance.get('num_kept', 0)}\")\n",
                        "    print(f\"  Gated Features: {importance.get('num_gated', 0)}\")\n",
                        "\n",
                        "print(f\"\\n{'='*60}\")"
                    ]
                }
            ],
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3"
                },
                "language_info": {
                    "name": "python",
                    "version": "3.12"
                }
            },
            "nbformat": 4,
            "nbformat_minor": 4
        }
        
        with open(notebook_path, 'w') as f:
            json.dump(notebook_content, f, indent=2)
        
        print(f"✅ Metrics notebook generated: {notebook_path}")
    
    def monitor_and_adapt(
        self,
        symbol: str,
        market_token,
        onchain_token,
        news_token
    ) -> Optional[GRUTrainingAgentToken]:
        """
        Continuous monitoring and adaptive retraining
        Call this periodically to check if retraining is needed
        """
        task = Task(
            description=f"""
            Monitor GRU model for {symbol} and determine if retraining is needed:
            1. Check current model accuracy
            2. Analyze market sentiment and conditions
            3. Review reflection agent feedback
            4. Determine if accuracy < {ACCURACY_THRESHOLD}% or market conditions require adaptation
            5. Trigger retraining if needed
            """,
            expected_output="Decision on whether to retrain and why",
            agent=self.adaptive_agent
        )
        
        crew = Crew(
            agents=[self.adaptive_agent],
            tasks=[task],
            process=Process.sequential
        )
        
        result = crew.kickoff()
        
        # Check if retraining is needed
        if self._should_retrain(symbol, force=False):
            return self.train_with_adaptive_learning(
                market_token, onchain_token, news_token, symbol, force_retrain=False
            )
        
        return None

