"""
Database configuration and models
"""
from sqlalchemy import create_engine, Column, Integer, String, DateTime, Float, Text, Boolean, JSON, BigInteger
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.dialects.postgresql import UUID
import uuid
from datetime import datetime
from typing import Optional

Base = declarative_base()

class NewsArticle(Base):
    __tablename__ = "news_articles"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title = Column(Text, nullable=False)
    content = Column(Text)
    url = Column(String(1000), unique=True, nullable=False)
    source = Column(String(200), nullable=False)
    published_at = Column(DateTime, nullable=False)
    scraped_at = Column(DateTime, default=datetime.utcnow)
    
    # Sentiment analysis results
    sentiment = Column(String(50))  # positive, negative, neutral
    confidence_score = Column(Float)
    model_used = Column(String(100))  # finbert, deepseek
    
    # Classification metadata
    coin_type = Column(String(50))
    reliability_score = Column(Float)
    novelty_score = Column(Float)
    spam_score = Column(Float)
    is_spam = Column(Boolean, default=False)
    
    # Additional metadata
    raw_data = Column(JSON)
    processing_metadata = Column(JSON)

class SocialPost(Base):
    __tablename__ = "social_posts"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    post_id = Column(BigInteger, unique=True, nullable=False)
    content = Column(Text, nullable=False)
    author = Column(String(200))
    platform = Column(String(50), default="twitter")
    posted_at = Column(DateTime, nullable=False)
    scraped_at = Column(DateTime, default=datetime.utcnow)
    
    # Sentiment analysis results
    sentiment = Column(String(50))
    confidence_score = Column(Float)
    model_used = Column(String(100))
    
    # Classification metadata
    coin_type = Column(String(50))
    reliability_score = Column(Float)
    novelty_score = Column(Float)
    spam_score = Column(Float)
    is_spam = Column(Boolean, default=False)
    
    # Additional metadata
    raw_data = Column(JSON)
    processing_metadata = Column(JSON)

class SentimentCache(Base):
    __tablename__ = "sentiment_cache"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    cache_key = Column(String(500), unique=True, nullable=False)
    coin_type = Column(String(50))
    sentiment_data = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)
    expires_at = Column(DateTime)

# Database connection
class DatabaseManager:
    def __init__(self, database_url: str):
        self.engine = create_engine(database_url)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
    
    def create_tables(self):
        Base.metadata.create_all(bind=self.engine)
    
    def get_session(self):
        return self.SessionLocal()
