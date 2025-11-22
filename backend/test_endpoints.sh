#!/bin/bash
echo "Testing all endpoints..."
for endpoint in price_chart tech_indicators onchain_indicators sentiment recommendation analysis; do
    echo -n "$endpoint: "
    result=$(curl -s -X POST http://localhost:8000/api/$endpoint \
        -H "Content-Type: application/json" \
        -d '{"symbol":"BTC","user_level":"intermediate"}')
    if echo "$result" | grep -q '"response"'; then
        if echo "$result" | grep -q "Error"; then
            echo "❌ ERROR"
        else
            echo "✅ OK"
        fi
    else
        echo "❌ FAILED"
    fi
done

