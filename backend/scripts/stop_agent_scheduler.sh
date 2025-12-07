#!/bin/bash
# Stop the Agent Scheduler service

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PID_FILE="$BACKEND_DIR/logs/agent_scheduler.pid"

if [ ! -f "$PID_FILE" ]; then
    echo "Agent Scheduler is not running (no PID file found)"
    exit 1
fi

PID=$(cat "$PID_FILE")

if ! ps -p $PID > /dev/null 2>&1; then
    echo "Agent Scheduler is not running (stale PID file)"
    rm -f "$PID_FILE"
    exit 1
fi

echo "Stopping Agent Scheduler (PID: $PID)..."
kill $PID

# Wait for process to stop
for i in {1..10}; do
    if ! ps -p $PID > /dev/null 2>&1; then
        break
    fi
    sleep 1
done

if ps -p $PID > /dev/null 2>&1; then
    echo "Force killing Agent Scheduler..."
    kill -9 $PID
fi

rm -f "$PID_FILE"
echo "✅ Agent Scheduler stopped"




