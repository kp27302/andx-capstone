#!/bin/bash
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/home/ubuntu/.cache/huggingface
mkdir -p $HF_HOME

# Kill existing processes
pkill -f "vllm serve" || true
pkill -f "VLLM::EngineCore" || true

# Force disable V1 engine (experimental)
export VLLM_USE_V1=0

# Fix for potential crashing on fork
export VLLM_WORKER_MULTIPROC_METHOD=spawn

echo "Starting vLLM Server..."
/home/ubuntu/tf/bin/vllm serve /home/ubuntu/Xore/backend/llm-models/DeepSeek-R1-Distill-Llama-8B \
    --port 8001 \
    --dtype float16 \
    --max-model-len 8192 \
    --served-model-name deepseek-r1-8b \
    --gpu-memory-utilization 0.9 \
    --enforce-eager \
    > logs/vllm.log 2>&1 &

echo "vLLM Server starting with PID $!"
echo "Logs: logs/vllm.log"
echo "Wait ~30s for model loading..."
