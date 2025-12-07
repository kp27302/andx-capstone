#!/bin/bash
# Restart script for ANDX backend server with Live Price Service

echo "Stopping existing server..."
pkill -f "uvicorn main:app"
sleep 2

echo "Freeing GPU memory..."
cd /home/ubuntu/Xore/backend
if [ -f scripts/free_gpu_memory.sh ]; then
    bash scripts/free_gpu_memory.sh
else
    echo "   WARNING: GPU cleanup script not found, skipping..."
fi

echo "Starting server with Live Price Service..."

# Load environment variables from .env file if it exists
if [ -f .env ]; then
    echo "Loading environment variables from .env file..."
    # Properly parse .env file, handling comments and empty lines
    while IFS= read -r line || [ -n "$line" ]; do
        # Skip empty lines and comments
        if [[ -z "$line" || "$line" =~ ^[[:space:]]*# ]]; then
            continue
        fi
        # Remove inline comments and trim whitespace
        line=$(echo "$line" | sed 's/#.*$//' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        # Skip if line is empty after processing
        if [[ -z "$line" ]]; then
            continue
        fi
        # Export the variable
        export "$line"
    done < .env
else
    echo "WARNING: .env file not found. Using defaults..."
    export USE_LOCAL_LLM=true
    export LOCAL_LLM_MODEL=llama2-7b-chat
    export OPENAI_API_KEY=""
fi

# Check if Redis is running
if redis-cli ping > /dev/null 2>&1; then
    echo "Redis is running"
else
    echo "WARNING: Redis not running. Live prices will use API directly."
    echo "   Start Redis with: sudo systemctl start redis-server"
fi

nohup python -m uvicorn main:app --host 0.0.0.0 --port 8000 > /tmp/uvicorn.log 2>&1 &

echo ""
echo "Server starting in background..."
echo "   - Live Price Service: Updates BTC/ETH every 60 seconds"
echo "   - Redis Storage: Fast price retrieval"
echo "   - Background Tasks: Automatic price updates"
echo ""
echo "Check logs: tail -f /tmp/uvicorn.log"
echo "Check status: curl http://localhost:8000/"
echo ""

echo "Waiting for server to start..."
sleep 10

if curl -s http://localhost:8000/ > /dev/null 2>&1; then
    echo "Server is running on http://localhost:8000/"
    echo "Live Price Service should be active"
    echo ""
    echo "Test live prices:"
    echo "   curl http://localhost:8000/api/market_status"
else
    echo "WARNING: Server may still be starting. Check logs:"
    echo "   tail -f /tmp/uvicorn.log"
fi

