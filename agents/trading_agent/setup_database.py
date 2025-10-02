#!/usr/bin/env python3
"""
Database Setup Script for Trading Agent
Creates PostgreSQL database and tables for trading operations
"""

import psycopg2
import sys
import os

# Database configuration
DB_CONFIG = {
    "host": "127.0.0.1",
    "database": "andx",
    "user": "kartik",
    "password": "test",
    "port": 5433
}

DATABASE_NAME = "andx"

def create_database():
    """Check if the andx database exists and is accessible"""
    try:
        # Connect to the existing andx database
        conn = psycopg2.connect(**DB_CONFIG)
        conn.close()
        print(f"✅ Database '{DATABASE_NAME}' is accessible")
        return True
        
    except Exception as e:
        print(f"❌ Failed to connect to database '{DATABASE_NAME}': {e}")
        return False

def create_tables():
    """Create all necessary tables"""
    try:
        # Connect to the andx database
        conn = psycopg2.connect(**DB_CONFIG)
        cursor = conn.cursor()
        
        # Trading decisions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trading_decisions (
                id SERIAL PRIMARY KEY,
                coin VARCHAR(10) NOT NULL,
                decision VARCHAR(10) NOT NULL, -- buy, sell, hold
                confidence DECIMAL(5,2) NOT NULL,
                reasoning TEXT NOT NULL,
                news_sentiment VARCHAR(20),
                market_analysis JSONB,
                news_analysis JSONB,
                risk_level VARCHAR(20),
                position_size DECIMAL(5,4),
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                executed BOOLEAN DEFAULT FALSE,
                execution_price DECIMAL(20,8),
                execution_timestamp TIMESTAMP
            )
        """)
        
        # Portfolio tracking table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS portfolio (
                id SERIAL PRIMARY KEY,
                coin VARCHAR(10) NOT NULL,
                amount DECIMAL(20,8) NOT NULL,
                avg_cost DECIMAL(20,8) NOT NULL,
                current_price DECIMAL(20,8),
                current_value DECIMAL(20,8),
                profit_loss DECIMAL(20,8),
                profit_loss_pct DECIMAL(5,2),
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Trading history table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trading_history (
                id SERIAL PRIMARY KEY,
                coin VARCHAR(10) NOT NULL,
                action VARCHAR(10) NOT NULL, -- buy, sell
                amount DECIMAL(20,8) NOT NULL,
                price DECIMAL(20,8) NOT NULL,
                total_value DECIMAL(20,8) NOT NULL,
                decision_id INTEGER REFERENCES trading_decisions(id),
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Performance metrics table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS performance_metrics (
                id SERIAL PRIMARY KEY,
                date DATE NOT NULL,
                total_value DECIMAL(20,8) NOT NULL,
                daily_return DECIMAL(5,4),
                total_return DECIMAL(5,4),
                win_rate DECIMAL(5,2),
                sharpe_ratio DECIMAL(5,4),
                max_drawdown DECIMAL(5,4),
                total_trades INTEGER,
                winning_trades INTEGER,
                losing_trades INTEGER
            )
        """)
        
        # Market data cache table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS market_data_cache (
                id SERIAL PRIMARY KEY,
                coin VARCHAR(10) NOT NULL,
                data JSONB NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # News data cache table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS news_data_cache (
                id SERIAL PRIMARY KEY,
                coin VARCHAR(10) NOT NULL,
                data JSONB NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Create indexes for better performance
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_trading_decisions_coin_timestamp ON trading_decisions(coin, timestamp DESC)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_trading_history_coin_timestamp ON trading_history(coin, timestamp DESC)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_portfolio_coin ON portfolio(coin)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_market_cache_coin_timestamp ON market_data_cache(coin, timestamp DESC)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_news_cache_coin_timestamp ON news_data_cache(coin, timestamp DESC)")
        
        conn.commit()
        cursor.close()
        conn.close()
        
        print("✅ All tables created successfully")
        return True
        
    except Exception as e:
        print(f"❌ Failed to create tables: {e}")
        return False

def setup_initial_data():
    """Insert initial sample data"""
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cursor = conn.cursor()
        
        # Insert sample portfolio entries (optional)
        sample_portfolio = [
            ("BTC", 0.1, 50000.0, 50000.0),
            ("ETH", 1.0, 3000.0, 3000.0),
            ("SOL", 10.0, 100.0, 100.0)
        ]
        
        for coin, amount, avg_cost, current_price in sample_portfolio:
            cursor.execute("""
                INSERT INTO portfolio (coin, amount, avg_cost, current_price, current_value, profit_loss, profit_loss_pct)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT DO NOTHING
            """, (
                coin, amount, avg_cost, current_price, 
                amount * current_price, 0.0, 0.0
            ))
        
        conn.commit()
        cursor.close()
        conn.close()
        
        print("✅ Initial sample data inserted")
        return True
        
    except Exception as e:
        print(f"❌ Failed to insert initial data: {e}")
        return False

def main():
    """Main setup function"""
    print("🚀 Setting up Trading Agent Database...")
    print("=" * 50)
    
    # Check if PostgreSQL is running
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        conn.close()
        print("✅ PostgreSQL connection successful")
    except Exception as e:
        print(f"❌ PostgreSQL connection failed: {e}")
        print("Please ensure PostgreSQL is running and credentials are correct")
        sys.exit(1)
    
    # Create database
    if not create_database():
        sys.exit(1)
    
    # Create tables
    if not create_tables():
        sys.exit(1)
    
    # Insert initial data
    setup_initial_data()
    
    print("=" * 50)
    print("✅ Database setup completed successfully!")
    print(f"📊 Database: {DATABASE_NAME}")
    print("📋 Tables created:")
    print("   - trading_decisions")
    print("   - portfolio")
    print("   - trading_history")
    print("   - performance_metrics")
    print("   - market_data_cache")
    print("   - news_data_cache")
    print("\n🚀 Ready to start the Trading Agent!")

if __name__ == "__main__":
    main()
