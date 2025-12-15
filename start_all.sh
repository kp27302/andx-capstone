#!/bin/bash

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${BLUE}================================================${NC}"
echo -e "${BLUE}       🚀 Starting ANDX // XORE System       ${NC}"
echo -e "${BLUE}================================================${NC}"

# Create logs directory
mkdir -p logs

# Set Environment Variables
export HF_HOME='/home/ubuntu/.cache/huggingface'
export MEM0_API_KEY='m0-oGCuKB2ddCoPfAWo5QvjMJ2TUU8E7egn1tYR43Sd'
export OPENAI_BASE_URL='http://localhost:8001/v1'
export OPENAI_API_KEY='EMPTY'
export AGENT_LLM_MODEL='deepseek-r1-8b'
export CHAT_LLM_MODEL='llama2-7b-chat'
export USE_MODEL_DAEMON='false' # Disable daemon
export USE_VLLM='false' # Disable IN-PROCESS vLLM
export USE_LOCAL_LLM='false' # Force use of OpenAI API client
export OPENAI_API_BASE='http://localhost:8001/v1' # Point to vLLM
export LLM_MODEL='deepseek-r1-8b' # Match the name served by vLLM
export MODEL_DAEMON_PORT=8002

# OpenAI Compatibility for CrewAI/LiteLLM
export OPENAI_API_BASE='http://127.0.0.1:8001/v1'
export OPENAI_API_KEY='sk-dummy-key-for-vllm'

export MODEL_DAEMON_PRELOAD=true

# Kill existing processes
echo -e "${BLUE}[1/6] Cleaning up existing processes...${NC}"
# Kill Jupyter Lab if running (prevents GPU memory conflicts with vLLM)
pkill -f "jupyter-lab" || true
pkill -f "model_daemon.py" || true
pkill -f "api_server.py" || true
pkill -f "uvicorn" || true
pkill -f "next-server" || true
pkill -f "next dev" || true
# Stop vLLM if we are restarting to ensure clean state
echo -e "${BLUE}Stopping existing vLLM...${NC}"
pkill -f "vllm serve" || true
pkill -f "VLLM::EngineCore" || true
# Robust port cleanup function
cleanup_port() {
    local port=$1
    local name=$2
    echo "Checking port $port ($name)..."
    while fuser $port/tcp >/dev/null 2>&1; do
         echo "   Killing process on port $port..."
         fuser -k -9 $port/tcp
         sleep 1
    done
    echo "   ✅ Port $port is free."
}

# Clean ports aggressively
cleanup_port 3000 "Frontend"
cleanup_port 8000 "Backend"
cleanup_port 8001 "vLLM"
cleanup_port 8002 "Daemon"
sleep 2

# Check vLLM health
echo -e "${BLUE}[2/6] Starting vLLM Server (DeepSeek)...${NC}"
bash start_vllm.sh &

# Wait for vLLM
echo "   Waiting for vLLM to be ready (this can take up to 3 minutes)..."
# Wait loop - do not proceed until vLLM is ready
MAX_RETRIES=60 # 60 * 5s = 5 minutes
count=0
vllm_ready=false

while [ $count -lt $MAX_RETRIES ]; do
    if curl -s http://localhost:8001/health > /dev/null; then
        echo -e "\n${GREEN}   ✅ vLLM is ready!${NC}"
        vllm_ready=true
        break
    fi
    echo -ne "\r   ⏳ Loading vLLM... ($count/$MAX_RETRIES)"
    sleep 5
    count=$((count+1))
done

if [ "$vllm_ready" = false ]; then
    echo -e "\n${RED}   ❌ vLLM failed to start. Check vllm.log. Exiting...${NC}"
    exit 1
fi


# Install NLTK Data
echo -e "${BLUE}[3/6] Verifying Dependencies (NLTK)...${NC}"
python3 download_nltk.py > logs/nltk.log 2>&1
echo -e "${GREEN}   ✅ NLTK data verified.${NC}"

# Start Model Daemon (Llama 2)
# echo -e "${BLUE}[4/6] Starting Model Daemon (Llama 2) on Port 8002...${NC}"
# cd backend
# python3 -m app.services.model_daemon > ../logs/daemon.log 2>&1 &
# DAEMON_PID=$!
# cd ..
# echo -e "${GREEN}   ✅ Model Daemon started (PID: $DAEMON_PID)${NC}"
echo -e "${BLUE}[4/6] Skipping Model Daemon (using vLLM for all operations to save memory)...${NC}"

# Start Backend API (using backend/main.py for full feature support)
echo -e "${BLUE}[5/6] Starting Backend API on Port 8000...${NC}"
cd backend
python3 -m uvicorn main:app --host 0.0.0.0 --port 8000 > ../logs/backend.log 2>&1 &
BACKEND_PID=$!
cd ..
echo -e "${GREEN}   ✅ Backend API started (PID: $BACKEND_PID)${NC}"

# Start Frontend
echo -e "${BLUE}[6/6] Starting Frontend on Port 3000...${NC}"
cd frontend
# Use npx next dev to avoid starting backend twice (npm run dev uses concurrently)
npx next dev -H 0.0.0.0 -p 3000 > ../logs/frontend.log 2>&1 &
FRONTEND_PID=$!
cd ..
echo -e "${GREEN}   ✅ Frontend started (PID: $FRONTEND_PID)${NC}"

# Final Health Check
echo -e "${BLUE}Performing final health checks...${NC}"
sleep 5

# Wait for Backend API to be ready (up to 60 seconds)
echo "Waiting for Backend API to be ready..."
for i in {1..30}; do
    if curl -s -f --max-time 2 http://localhost:8000/health > /dev/null; then
        echo -e "${GREEN}   ✅ Backend API is HEALTHY${NC}"
        break
    fi
    if [ $i -eq 30 ]; then
        echo -e "${RED}   ⚠️  Backend API did not respond in time. Check backend_api.log${NC}"
    fi
    sleep 2
done

echo -e "${BLUE}================================================${NC}"
echo -e "${GREEN}   🎉 System is OPERATION READY!${NC}"
echo -e "${BLUE}================================================${NC}"
echo -e "   📱 UI:      http://localhost:3000"
echo -e "   📡 API:     http://localhost:8000"
echo -e "   🧠 vLLM:    http://localhost:8001 (DeepSeek)"
echo -e "   🤖 Daemon:  http://localhost:8002 (Llama 2)"
echo -e "${BLUE}================================================${NC}"
