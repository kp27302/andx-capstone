#!/bin/bash
export CUDA_VISIBLE_DEVICES=0
export MODEL_DAEMON_PORT=8001
export MODEL_DAEMON_PRELOAD=true

# Kill existing processes
pkill -f "vllm" || true
pkill -f "model_daemon.py" || true

echo "Starting Custom OpenAI Daemon..."
python3 backend/app/services/model_daemon.py > daemon.log 2>&1 &
echo "Daemon started with PID $!"
echo "Logs available in daemon.log"

echo "vLLM Server started with PID $!"
echo "Logs available in vllm.log"
