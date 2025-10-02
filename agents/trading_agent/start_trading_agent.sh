#!/bin/bash
# Trading Agent Startup Script

echo "🤖 Starting Advanced Trading Agent..."
echo "====================================="

# Check if PostgreSQL is running
if ! pg_isready -h localhost -p 5432 > /dev/null 2>&1; then
    echo "❌ PostgreSQL is not running. Please start it first:"
    echo "   sudo systemctl start postgresql"
    exit 1
fi

# Check if database exists and setup if needed
echo "🔍 Checking database setup..."
python3 setup_database.py

if [ $? -eq 0 ]; then
    echo "✅ Database ready"
else
    echo "❌ Database setup failed"
    exit 1
fi

# Check if required services are running
echo "🔍 Checking external services..."

# Check Market Agent
if curl -s http://localhost:8000/status > /dev/null 2>&1; then
    echo "✅ Market Agent: Running"
else
    echo "⚠️ Market Agent: Not running (will use fallback)"
fi

# Check News Agent
if curl -s http://localhost:8001/status > /dev/null 2>&1; then
    echo "✅ News Agent: Running"
else
    echo "⚠️ News Agent: Not running (will use fallback)"
fi

echo ""
# Kill any existing trading agent processes
echo "🔧 Stopping any existing trading agent processes..."
pkill -f trading_agent.py
sleep 2

echo "🚀 Starting Trading Agent..."
echo "📊 API will be available at: http://localhost:8002"
echo "📚 Documentation: http://localhost:8002/docs"
echo ""
echo "🪙 Auto-analyzing coins: BTC, ETH, DOGE, SOL, ADA, LINK, USDT"
echo "📈 Analysis will start automatically after model loads (30 seconds)"
echo ""
echo "Press Ctrl+C to stop"
echo ""

# Start the trading agent
python3 trading_agent.py
