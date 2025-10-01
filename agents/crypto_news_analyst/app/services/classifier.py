"""
Data classification and quality assessment services
"""
import re
import hashlib
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import numpy as np
from loguru import logger
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('vader_lexicon', quiet=True)
except:
    pass

class QualityClassifier:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.spam_patterns = [
            r'click here', r'free money', r'guaranteed profit', r'get rich quick',
            r'limited time', r'act now', r'no risk', r'100% profit',
            r'crypto giveaway', r'free bitcoin', r'pump and dump'
        ]
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.processed_texts = []
        self.text_vectors = None
    
    def calculate_reliability_score(self, article: Dict) -> float:
        """Calculate reliability score based on various factors"""
        score = 0.0
        
        # Source reputation (basic scoring)
        source_scores = {
            'coindesk': 0.9,
            'cointelegraph': 0.85,
            'decrypt': 0.8,
            'theblock': 0.85,
            'twitter': 0.6,
            'reddit': 0.5
        }
        
        source = article.get('source', '').lower()
        score += source_scores.get(source, 0.5) * 0.3
        
        # Content length (longer articles tend to be more reliable)
        content_length = len(article.get('content', ''))
        if content_length > 1000:
            score += 0.2
        elif content_length > 500:
            score += 0.1
        
        # Author presence
        if article.get('raw_data', {}).get('author'):
            score += 0.1
        
        # URL quality
        url = article.get('url', '')
        if any(domain in url for domain in ['coindesk.com', 'cointelegraph.com', 'decrypt.co']):
            score += 0.2
        
        # Publication recency (newer articles might be less reliable initially)
        published_at = article.get('published_at')
        if published_at:
            hours_old = (datetime.utcnow() - published_at).total_seconds() / 3600
            if 1 < hours_old < 24:  # Sweet spot for reliability
                score += 0.1
            elif hours_old > 24:
                score += 0.05
        
        # Content quality indicators
        content = article.get('content', '')
        if len(content.split('.')) > 5:  # Multiple sentences
            score += 0.1
        
        return min(score, 1.0)
    
    def calculate_novelty_score(self, article: Dict, existing_articles: List[Dict]) -> float:
        """Calculate novelty score based on content similarity"""
        if not existing_articles:
            return 1.0
        
        current_text = self._preprocess_text(article.get('title', '') + ' ' + article.get('content', ''))
        
        # Prepare texts for similarity calculation
        all_texts = [current_text]
        for existing in existing_articles[-50:]:  # Compare with last 50 articles
            existing_text = self._preprocess_text(existing.get('title', '') + ' ' + existing.get('content', ''))
            all_texts.append(existing_text)
        
        try:
            # Calculate TF-IDF vectors
            vectors = self.vectorizer.fit_transform(all_texts)
            current_vector = vectors[0:1]
            existing_vectors = vectors[1:]
            
            # Calculate cosine similarity
            similarities = cosine_similarity(current_vector, existing_vectors)[0]
            max_similarity = np.max(similarities) if len(similarities) > 0 else 0
            
            # Novelty is inverse of similarity
            novelty = 1.0 - max_similarity
            return max(novelty, 0.0)
        
        except Exception as e:
            logger.error(f"Error calculating novelty: {e}")
            return 0.5  # Default moderate novelty
    
    def calculate_spam_score(self, article: Dict) -> Tuple[float, bool]:
        """Calculate spam score and determine if content is spam"""
        spam_score = 0.0
        content = (article.get('title', '') + ' ' + article.get('content', '')).lower()
        
        # Check for spam patterns
        for pattern in self.spam_patterns:
            if re.search(pattern, content, re.IGNORECASE):
                spam_score += 0.3
        
        # Check for excessive promotional language
        promotional_words = ['free', 'guaranteed', 'profit', 'click', 'limited', 'act now']
        promotional_count = sum(1 for word in promotional_words if word in content)
        spam_score += min(promotional_count * 0.1, 0.4)
        
        # Check for excessive repetition
        words = content.split()
        if len(words) > 0:
            word_freq = {}
            for word in words:
                word_freq[word] = word_freq.get(word, 0) + 1
            
            max_freq = max(word_freq.values())
            repetition_ratio = max_freq / len(words)
            if repetition_ratio > 0.1:  # More than 10% repetition
                spam_score += 0.2
        
        # Check for suspicious URL patterns
        url = article.get('url', '')
        if any(suspicious in url for suspicious in ['bit.ly', 'tinyurl', 'goo.gl']):
            spam_score += 0.1
        
        # Check content length (very short content might be spam)
        if len(content) < 100:
            spam_score += 0.2
        
        # Check for excessive caps
        if len(content) > 0:
            caps_ratio = sum(1 for c in content if c.isupper()) / len(content)
            if caps_ratio > 0.3:  # More than 30% caps
                spam_score += 0.1
        
        is_spam = spam_score > 0.5
        return min(spam_score, 1.0), is_spam
    
    def extract_coin_type(self, article: Dict) -> Optional[str]:
        """Extract primary cryptocurrency mentioned in the article"""
        content = (article.get('title', '') + ' ' + article.get('content', '')).lower()
        
        # Common cryptocurrency patterns
        coin_patterns = {
            'bitcoin': ['bitcoin', 'btc', 'bit coin'],
            'ethereum': ['ethereum', 'eth', 'ether'],
            'binance': ['binance', 'bnb', 'binance coin'],
            'cardano': ['cardano', 'ada'],
            'solana': ['solana', 'sol'],
            'polkadot': ['polkadot', 'dot'],
            'chainlink': ['chainlink', 'link'],
            'litecoin': ['litecoin', 'ltc'],
            'ripple': ['ripple', 'xrp'],
            'dogecoin': ['dogecoin', 'doge']
        }
        
        coin_scores = {}
        for coin, patterns in coin_patterns.items():
            score = 0
            for pattern in patterns:
                score += len(re.findall(pattern, content))
            coin_scores[coin] = score
        
        # Return coin with highest score
        if coin_scores:
            best_coin = max(coin_scores, key=coin_scores.get)
            if coin_scores[best_coin] > 0:
                return best_coin
        
        return None
    
    def _preprocess_text(self, text: str) -> str:
        """Preprocess text for analysis"""
        # Remove URLs and special characters
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        text = re.sub(r'[^\w\s]', ' ', text)
        
        # Tokenize and lemmatize
        tokens = word_tokenize(text.lower())
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens if token not in self.stop_words]
        
        return ' '.join(tokens)
    
    def classify_article(self, article: Dict, existing_articles: List[Dict] = None) -> Dict:
        """Perform complete classification of an article"""
        if existing_articles is None:
            existing_articles = []
        
        # Calculate all scores
        reliability = self.calculate_reliability_score(article)
        novelty = self.calculate_novelty_score(article, existing_articles)
        spam_score, is_spam = self.calculate_spam_score(article)
        coin_type = self.extract_coin_type(article)
        
        return {
            'reliability_score': reliability,
            'novelty_score': novelty,
            'spam_score': spam_score,
            'is_spam': is_spam,
            'coin_type': coin_type,
            'classification_timestamp': datetime.utcnow().isoformat()
        }

# Global classifier instance
quality_classifier = QualityClassifier()
