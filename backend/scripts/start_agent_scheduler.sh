#!/bin/bash
# Start the Agent Scheduler as a background service
# This script runs the agent scheduler independently of the FastAPI server

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PID_FILE="$BACKEND_DIR/logs/agent_scheduler.pid"
LOG_FILE="$BACKEND_DIR/logs/agent_scheduler.log"

cd "$BACKEND_DIR"

# Check if already running
if [ -f "$PID_FILE" ]; then
    PID=$(cat "$PID_FILE")
    if ps -p $PID > /dev/null 2>&1; then
        echo "Agent Scheduler is already running (PID: $PID)"
        exit 1
    else
        echo "Removing stale PID file"
        rm -f "$PID_FILE"
    fi
fi

# Start the scheduler
echo "Starting Agent Scheduler..."
nohup python3 "$BACKEND_DIR/agent_scheduler.py" >> "$LOG_FILE" 2>&1 &
PID=$!

# Save PID
echo $PID > "$PID_FILE"
echo "Agent Scheduler started (PID: $PID)"
echo "Logs: $LOG_FILE"
echo "PID file: $PID_FILE"

# Wait a moment to check if it started successfully
sleep 2
if ps -p $PID > /dev/null 2>&1; then
    echo "✅ Agent Scheduler is running"
else
    echo "❌ Agent Scheduler failed to start. Check logs: $LOG_FILE"
    rm -f "$PID_FILE"
    exit 1
fi




