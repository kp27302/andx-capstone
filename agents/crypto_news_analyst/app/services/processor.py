"""
Main data processing pipeline
"""
import asyncio
import logging
from typing import List, Dict, Optional
from datetime import datetime, timedelta

from .scraper import news_scraper, social_scraper
from .classifier import quality_classifier
from ..infra.cache import cache_manager
from ..infra.database import NewsArticle, SocialPost, DatabaseManager

logger = logging.getLogger(__name__)

class DataProcessor:
    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager
        self.processed_count = 0
        self.error_count = 0
    
    async def process_news_articles(self, articles: List[Dict]) -> List[Dict]:
        """Process news articles through the complete pipeline"""
        processed_articles = []
        
        for article in articles:
            try:
                # Check if article already exists
                if await self._article_exists(article['url']):
                    logger.debug(f"Article already exists: {article['url']}")
                    continue
                
                # Perform sentiment analysis
                from .sentiment_analyzer import sentiment_analyzer
                sentiment_result = await sentiment_analyzer.analyze(
                    article['title'] + ' ' + article.get('content', '')
                )
                
                # Perform quality classification
                classification = quality_classifier.classify_article(article)
                
                # Combine results
                processed_article = {
                    **article,
                    'sentiment': sentiment_result['sentiment'],
                    'confidence_score': sentiment_result['confidence'],
                    'model_used': sentiment_result['model'],
                    **classification
                }
                
                # Save to database
                await self._save_news_article(processed_article)
                
                processed_articles.append(processed_article)
                self.processed_count += 1
                
                logger.info(f"Processed article: {article['title'][:50]}...")
                
            except Exception as e:
                logger.error(f"Error processing article {article.get('url', 'unknown')}: {e}")
                self.error_count += 1
        
        return processed_articles
    
    async def process_social_posts(self, posts: List[Dict]) -> List[Dict]:
        """Process social media posts through the complete pipeline"""
        processed_posts = []
        
        for post in posts:
            try:
                # Check if post already exists
                if await self._post_exists(post['post_id']):
                    logger.debug(f"Post already exists: {post['post_id']}")
                    continue
                
                # Perform sentiment analysis
                from .sentiment_analyzer import sentiment_analyzer
                sentiment_result = await sentiment_analyzer.analyze(post['content'])
                
                # Perform quality classification
                classification = quality_classifier.classify_article(post)
                
                # Combine results
                processed_post = {
                    **post,
                    'sentiment': sentiment_result['sentiment'],
                    'confidence_score': sentiment_result['confidence'],
                    'model_used': sentiment_result['model'],
                    **classification
                }
                
                # Save to database
                await self._save_social_post(processed_post)
                
                processed_posts.append(processed_post)
                self.processed_count += 1
                
                logger.info(f"Processed post: {post['content'][:50]}...")
                
            except Exception as e:
                logger.error(f"Error processing post {post.get('post_id', 'unknown')}: {e}")
                self.error_count += 1
        
        return processed_posts
    
    async def run_full_pipeline(self) -> Dict:
        """Run the complete data processing pipeline"""
        logger.info("Starting full data processing pipeline")
        start_time = datetime.utcnow()
        
        try:
            # Scrape news articles
            logger.info("Scraping news articles...")
            async with news_scraper as scraper:
                news_articles = await scraper.scrape_news_sources()
            
            # Process news articles
            processed_news = await self.process_news_articles(news_articles)
            
            # Scrape social media posts
            logger.info("Scraping social media posts...")
            social_posts = await social_scraper.scrape_twitter_posts(max_results=50)
            social_posts.extend(await social_scraper.scrape_reddit_posts())
            
            # Process social posts
            processed_social = await self.process_social_posts(social_posts)
            
            # Update cache
            await self._update_cache(processed_news, processed_social)
            
            end_time = datetime.utcnow()
            duration = (end_time - start_time).total_seconds()
            
            result = {
                'status': 'success',
                'processed_news': len(processed_news),
                'processed_social': len(processed_social),
                'total_processed': self.processed_count,
                'errors': self.error_count,
                'duration_seconds': duration,
                'timestamp': end_time.isoformat()
            }
            
            logger.info(f"Pipeline completed: {result}")
            return result
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            return {
                'status': 'error',
                'error': str(e),
                'timestamp': datetime.utcnow().isoformat()
            }
    
    async def _article_exists(self, url: str) -> bool:
        """Check if article already exists in database"""
        session = self.db_manager.get_session()
        try:
            article = session.query(NewsArticle).filter(NewsArticle.url == url).first()
            return article is not None
        finally:
            session.close()
    
    async def _post_exists(self, post_id: str) -> bool:
        """Check if social post already exists in database"""
        session = self.db_manager.get_session()
        try:
            post = session.query(SocialPost).filter(SocialPost.post_id == post_id).first()
            return post is not None
        finally:
            session.close()
    
    async def _save_news_article(self, article: Dict):
        """Save processed news article to database"""
        session = self.db_manager.get_session()
        try:
            db_article = NewsArticle(
                title=article['title'],
                content=article.get('content', ''),
                url=article['url'],
                source=article['source'],
                published_at=article['published_at'],
                sentiment=article['sentiment'],
                confidence_score=article['confidence_score'],
                model_used=article['model_used'],
                coin_type=article['coin_type'],
                reliability_score=article['reliability_score'],
                novelty_score=article['novelty_score'],
                spam_score=article['spam_score'],
                is_spam=article['is_spam'],
                raw_data=article.get('raw_data', {}),
                processing_metadata={
                    'classification_timestamp': article['classification_timestamp'],
                    'processed_at': datetime.utcnow().isoformat()
                }
            )
            session.add(db_article)
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Failed to save news article: {e}")
            raise
        finally:
            session.close()
    
    async def _save_social_post(self, post: Dict):
        """Save processed social post to database"""
        session = self.db_manager.get_session()
        try:
            db_post = SocialPost(
                post_id=post['post_id'],
                content=post['content'],
                author=post.get('author', ''),
                platform=post.get('platform', 'twitter'),
                posted_at=post['posted_at'],
                sentiment=post['sentiment'],
                confidence_score=post['confidence_score'],
                model_used=post['model_used'],
                coin_type=post['coin_type'],
                reliability_score=post['reliability_score'],
                novelty_score=post['novelty_score'],
                spam_score=post['spam_score'],
                is_spam=post['is_spam'],
                raw_data=post.get('raw_data', {}),
                processing_metadata={
                    'classification_timestamp': post['classification_timestamp'],
                    'processed_at': datetime.utcnow().isoformat()
                }
            )
            session.add(db_post)
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Failed to save social post: {e}")
            raise
        finally:
            session.close()
    
    async def _update_cache(self, news_articles: List[Dict], social_posts: List[Dict]):
        """Update Redis cache with processed data"""
        try:
            # Cache news by source
            news_by_source = {}
            for article in news_articles:
                source = article['source']
                if source not in news_by_source:
                    news_by_source[source] = []
                news_by_source[source].append(article)
            
            for source, articles in news_by_source.items():
                await cache_manager.set_news_cache(source, articles)
            
            # Cache social posts by platform
            social_by_platform = {}
            for post in social_posts:
                platform = post.get('platform', 'twitter')
                if platform not in social_by_platform:
                    social_by_platform[platform] = []
                social_by_platform[platform].append(post)
            
            for platform, posts in social_by_platform.items():
                await cache_manager.set_social_cache(platform, posts)
            
            logger.info("Cache updated successfully")
            
        except Exception as e:
            logger.error(f"Failed to update cache: {e}")
    
    def get_processing_stats(self) -> Dict:
        """Get processing statistics"""
        return {
            'processed_count': self.processed_count,
            'error_count': self.error_count,
            'success_rate': self.processed_count / (self.processed_count + self.error_count) if (self.processed_count + self.error_count) > 0 else 0
        }
