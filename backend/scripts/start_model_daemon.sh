#!/bin/bash
# Start Model Daemon Service
# Pre-loads models in background for faster server startup

cd /home/ubuntu/Xore/backend

echo "🚀 Starting Model Daemon Service..."

# Check if daemon is already running
if pgrep -f "model_daemon.py" > /dev/null; then
    echo "⚠️  Model daemon is already running"
    echo "   To restart: pkill -f model_daemon.py && bash scripts/start_model_daemon.sh"
    exit 0
fi

# Load environment variables
if [ -f .env ]; then
    while IFS= read -r line || [ -n "$line" ]; do
        if [[ -z "$line" || "$line" =~ ^[[:space:]]*# ]]; then
            continue
        fi
        line=$(echo "$line" | sed 's/#.*$//' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        if [[ -n "$line" ]]; then
            export "$line"
        fi
    done < .env
fi

# Free GPU memory before starting
if [ -f scripts/free_gpu_memory.sh ]; then
    bash scripts/free_gpu_memory.sh
fi

# Start daemon
MODEL_DAEMON_PORT=${MODEL_DAEMON_PORT:-8001}
MODEL_DAEMON_PRELOAD=${MODEL_DAEMON_PRELOAD:-true}

nohup python3 -m app.services.model_daemon > /tmp/model_daemon.log 2>&1 &

DAEMON_PID=$!
echo "✅ Model daemon started (PID: $DAEMON_PID)"
echo "   Port: $MODEL_DAEMON_PORT"
echo "   Pre-load: $MODEL_DAEMON_PRELOAD"
echo ""
echo "📝 Check logs: tail -f /tmp/model_daemon.log"
echo "🌐 Check status: curl http://localhost:$MODEL_DAEMON_PORT/health"
echo ""
echo "⏳ Waiting for daemon to initialize..."
sleep 5

if curl -s http://localhost:$MODEL_DAEMON_PORT/health > /dev/null 2>&1; then
    echo "✅ Model daemon is running"
else
    echo "⚠️  Daemon may still be starting. Check logs:"
    echo "   tail -f /tmp/model_daemon.log"
fi

