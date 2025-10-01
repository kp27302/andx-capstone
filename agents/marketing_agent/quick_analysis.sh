#!/bin/bash
# Enhanced Quick Crypto Analysis Script with Risk, Reasoning & On-chain Analytics

# Colors for highlighting
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
CYAN='\033[0;36m'
WHITE='\033[1;37m'
BOLD='\033[1m'
NC='\033[0m' # No Color

echo -e "${BOLD}${CYAN}🚀 Market Analysis Agent - Enhanced Dashboard${NC}"
echo -e "${BOLD}${CYAN}============================================${NC}"

# Check if agent is running
if curl -s http://localhost:8000/status > /dev/null 2>&1; then
    echo -e "${GREEN}✅ Agent is running!${NC}"
else
    echo -e "${YELLOW}⏳ Starting agent...${NC}"
    cd /home/ubuntu/andx-capstone/agents/marketing_agent
    python3 market_agent.py &
    sleep 15
fi

echo ""
echo -e "${BOLD}${WHITE}📊 Analyzing BTC, ETH, SOL, DOGE, ADA...${NC}"
echo -e "${BOLD}${WHITE}==========================================${NC}"

# Function to get risk color
get_risk_color() {
    case $1 in
        "high") echo -e "${RED}🔴 HIGH${NC}" ;;
        "medium") echo -e "${YELLOW}🟡 MEDIUM${NC}" ;;
        "low") echo -e "${GREEN}🟢 LOW${NC}" ;;
        *) echo -e "${WHITE}⚪ UNKNOWN${NC}" ;;
    esac
}

# Function to get action color
get_action_color() {
    case $1 in
        "buy") echo -e "${GREEN}🟢 BUY${NC}" ;;
        "sell") echo -e "${RED}🔴 SELL${NC}" ;;
        "hold") echo -e "${YELLOW}🟡 HOLD${NC}" ;;
        *) echo -e "${WHITE}⚪ $1${NC}" ;;
    esac
}

# Function to get trend emoji
get_trend_emoji() {
    case $1 in
        "bullish") echo -e "${GREEN}📈 BULLISH${NC}" ;;
        "bearish") echo -e "${RED}📉 BEARISH${NC}" ;;
        "neutral") echo -e "${YELLOW}➡️ NEUTRAL${NC}" ;;
        *) echo -e "${WHITE}⚪ $1${NC}" ;;
    esac
}

# Function to analyze a coin with enhanced details
analyze_coin() {
    local coin=$1
    local data=$(curl -s "http://localhost:8000/analyze/$coin?days=7" 2>/dev/null)
    
    if [ $? -eq 0 ] && echo "$data" | grep -q "current_price"; then
        # Extract basic data
        local price=$(echo "$data" | python3 -c "import json,sys; data=json.load(sys.stdin); print(f'{data[\"current_price\"]:,.2f}')" 2>/dev/null)
        local change=$(echo "$data" | python3 -c "import json,sys; data=json.load(sys.stdin); print(f'{data[\"price_change_24h\"]:+.2f}')" 2>/dev/null)
        local rsi=$(echo "$data" | python3 -c "import json,sys; data=json.load(sys.stdin); print(f'{data[\"technical_indicators\"][\"rsi_14\"]:.1f}')" 2>/dev/null)
        local action=$(echo "$data" | python3 -c "import json,sys; data=json.load(sys.stdin); print(data[\"recommendation\"][\"action\"])" 2>/dev/null)
        local confidence=$(echo "$data" | python3 -c "import json,sys; data=json.load(sys.stdin); print(data[\"recommendation\"][\"confidence\"])" 2>/dev/null)
        local trend=$(echo "$data" | python3 -c "import json,sys; data=json.load(sys.stdin); print(data[\"trend_analysis\"][\"direction\"])" 2>/dev/null)
        local risk=$(echo "$data" | python3 -c "import json,sys; data=json.load(sys.stdin); print(data[\"risk_assessment\"][\"level\"])" 2>/dev/null)
        local reasoning=$(echo "$data" | python3 -c "import json,sys; data=json.load(sys.stdin); print(' | '.join(data[\"recommendation\"][\"reasoning\"][:2]))" 2>/dev/null)
        
        # On-chain analytics
        local whale_activity=$(echo "$data" | python3 -c "import json,sys; data=json.load(sys.stdin); print(data[\"onchain_analytics\"][\"whale_movements\"][\"whale_activity\"])" 2>/dev/null)
        local exchange_flow=$(echo "$data" | python3 -c "import json,sys; data=json.load(sys.stdin); print(data[\"onchain_analytics\"][\"exchange_flows\"][\"net_flow\"])" 2>/dev/null)
        local network_health=$(echo "$data" | python3 -c "import json,sys; data=json.load(sys.stdin); print(data[\"onchain_analytics\"][\"network_health\"][\"health_score\"])" 2>/dev/null)
        local volume_spike=$(echo "$data" | python3 -c "import json,sys; data=json.load(sys.stdin); print(data[\"onchain_analytics\"][\"whale_movements\"][\"volume_spike\"])" 2>/dev/null)
        
        # Display main info
        echo -e "${BOLD}${WHITE}💰 ${coin}${NC} | ${BOLD}$${price}${NC} (${change:+}%) | RSI: ${BOLD}${rsi}${NC}"
        echo -e "   🎯 Action: $(get_action_color $action) (${confidence}%) | $(get_trend_emoji $trend) | Risk: $(get_risk_color $risk)"
        
        # On-chain analytics highlighting
        echo -e "   ${PURPLE}🔗 On-chain:${NC}"
        if [ "$whale_activity" = "high" ]; then
            echo -e "      🐋 Whale Activity: ${RED}${BOLD}HIGH${NC} ${YELLOW}⚠️${NC}"
        else
            echo -e "      🐋 Whale Activity: ${GREEN}${whale_activity^}${NC}"
        fi
        
        if [ "$exchange_flow" = "inflow" ]; then
            echo -e "      💸 Exchange Flow: ${GREEN}📈 INFLOW${NC} (Buying pressure)"
        elif [ "$exchange_flow" = "outflow" ]; then
            echo -e "      💸 Exchange Flow: ${RED}📉 OUTFLOW${NC} (Selling pressure)"
        else
            echo -e "      💸 Exchange Flow: ${YELLOW}${exchange_flow^}${NC}"
        fi
        
        if [ "$volume_spike" = "true" ]; then
            echo -e "      📊 Volume: ${RED}${BOLD}SPIKE DETECTED${NC} ${YELLOW}⚠️${NC}"
        else
            echo -e "      📊 Volume: ${GREEN}Normal${NC}"
        fi
        
        echo -e "      🏥 Network Health: ${BOLD}${network_health}${NC}/100"
        
        # Reasoning
        if [ -n "$reasoning" ] && [ "$reasoning" != "None" ]; then
            echo -e "   ${BLUE}💡 Reasoning:${NC} ${reasoning}"
        fi
        
        echo ""
    else
        echo -e "${RED}❌ ${coin} | Error fetching data${NC}"
        echo ""
    fi
}

# Analyze each coin
analyze_coin "BTC"
analyze_coin "ETH" 
analyze_coin "SOL"
analyze_coin "DOGE"
analyze_coin "ADA"

echo -e "${BOLD}${CYAN}🌐 Agent URL: http://localhost:8000${NC}"
echo -e "${BOLD}${CYAN}🔄 Run this script again for fresh data!${NC}"
echo ""
echo -e "${YELLOW}📋 Legend:${NC}"
echo -e "   ${GREEN}🟢 BUY${NC} | ${RED}🔴 SELL${NC} | ${YELLOW}🟡 HOLD${NC}"
echo -e "   ${GREEN}📈 BULLISH${NC} | ${RED}📉 BEARISH${NC} | ${YELLOW}➡️ NEUTRAL${NC}"
echo -e "   ${GREEN}🟢 LOW${NC} | ${YELLOW}🟡 MEDIUM${NC} | ${RED}🔴 HIGH${NC} Risk"
echo -e "   ${YELLOW}⚠️${NC} = High Alert | ${PURPLE}🔗${NC} = On-chain Data"
