#!/bin/bash
# Restart script for ANDX backend server with Live Price Service

echo "🛑 Stopping existing server..."
pkill -f "uvicorn main:app"
sleep 2

echo "🚀 Starting server with Live Price Service..."
cd /home/ubuntu/Xore/backend
export USE_LOCAL_LLM=true
export LOCAL_LLM_MODEL=llama2-7b-chat
export OPENAI_API_KEY="sk-dummy"

# Check if Redis is running
if redis-cli ping > /dev/null 2>&1; then
    echo "✅ Redis is running"
else
    echo "⚠️  Redis not running. Live prices will use API directly."
    echo "   Start Redis with: sudo systemctl start redis-server"
fi

nohup python -m uvicorn main:app --host 0.0.0.0 --port 8000 > /tmp/uvicorn.log 2>&1 &

echo ""
echo "📊 Server starting in background..."
echo "   - Live Price Service: Updates BTC/ETH every 60 seconds"
echo "   - Redis Storage: Fast price retrieval"
echo "   - Background Tasks: Automatic price updates"
echo ""
echo "📝 Check logs: tail -f /tmp/uvicorn.log"
echo "🌐 Check status: curl http://localhost:8000/"
echo ""

echo "⏳ Waiting for server to start..."
sleep 10

if curl -s http://localhost:8000/ > /dev/null 2>&1; then
    echo "✅ Server is running on http://localhost:8000/"
    echo "✅ Live Price Service should be active"
    echo ""
    echo "🧪 Test live prices:"
    echo "   curl http://localhost:8000/api/market_status"
else
    echo "⚠️  Server may still be starting. Check logs:"
    echo "   tail -f /tmp/uvicorn.log"
fi

