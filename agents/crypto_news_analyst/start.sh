#!/bin/bash

# Crypto Sentiment Analysis Agent Startup Script

echo "Starting Crypto Sentiment Analysis Agent..."

# Create logs directory
mkdir -p logs

# Set environment variables
export FINBERT_MODEL_PATH="/home/ubuntu/andx-capstone/models/finbert"
export DEEPSEEK_MODEL_PATH="/home/ubuntu/andx-capstone/models/DeepSeek-R1-Distill-Llama-8B"
export DATABASE_URL="postgresql+psycopg://kartik:test@127.0.0.1:5433/andx"
export REDIS_URL="redis://:test@127.0.0.1:6379/0"
export API_HOST="0.0.0.0"
export API_PORT="8001"
export SCRAPING_INTERVAL_MINUTES="30"
export LOG_LEVEL="INFO"
export TWITTER_BEARER_TOKEN="AAAAAAAAAAAAAAAAAAAAACYH4gEAAAAAKFrnARjB0UZpYnuV9KtS052wn9s%3Dg17Z2xnYWcWMBuGyPs1GJ0e0G8gxb4m23Ua7s5fkoi738dtQ4y"

# Check if models exist
if [ ! -d "$FINBERT_MODEL_PATH" ]; then
    echo "Warning: FinBERT model not found at $FINBERT_MODEL_PATH"
fi

if [ ! -d "$DEEPSEEK_MODEL_PATH" ]; then
    echo "Warning: DeepSeek model not found at $DEEPSEEK_MODEL_PATH"
fi

# Start the application
python main.py
