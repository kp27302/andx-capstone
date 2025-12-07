"""Redis storage for agent data with 6-hour retention"""
import redis
import json
import pickle
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import os
from pathlib import Path

class AgentDataStore:
    """Store and retrieve agent data from Redis with 6-hour retention"""
    
    def __init__(self, redis_host: str = 'localhost', redis_port: int = 6379, redis_db: int = 0):
        try:
            self.redis_client = redis.Redis(
                host=redis_host,
                port=redis_port,
                db=redis_db,
                decode_responses=False  # Keep binary for pickle
            )
            # Test connection
            self.redis_client.ping()
            self.redis_available = True
        except Exception as e:
            print(f"WARNING: Redis not available: {e}. Agent data storage disabled.")
            self.redis_available = False
        
        # 6 hours in seconds
        self.retention_seconds = 6 * 60 * 60
        self.key_prefix = "agent_data"
    
    def _get_key(self, agent_name: str, symbol: str, timestamp: datetime) -> str:
        """Generate Redis key for agent data"""
        # Format: agent_data:{agent_name}:{symbol}:{timestamp}
        ts_str = timestamp.strftime("%Y%m%d%H%M%S")
        return f"{self.key_prefix}:{agent_name}:{symbol}:{ts_str}"
    
    def _get_list_key(self, agent_name: str, symbol: str) -> str:
        """Get sorted set key for time-ordered data"""
        return f"{self.key_prefix}:{agent_name}:{symbol}:timeline"
    
    def store_agent_data(
        self,
        agent_name: str,
        symbol: str,
        data: Dict[str, Any],
        timestamp: Optional[datetime] = None
    ) -> bool:
        """
        Store agent data in Redis with 6-hour TTL
        
        Args:
            agent_name: Name of the agent (market, onchain, news, trading)
            symbol: Symbol being analyzed (BTC, ETH, etc.)
            data: Data dictionary to store
            timestamp: Timestamp for this data (defaults to now)
        
        Returns:
            True if stored successfully, False otherwise
        """
        if not self.redis_available:
            return False
        
        if timestamp is None:
            timestamp = datetime.now()
        
        try:
            # Serialize data
            try:
                serialized = pickle.dumps(data)
            except:
                serialized = json.dumps(data, default=str).encode('utf-8')
            
            # Store with timestamp key
            key = self._get_key(agent_name, symbol, timestamp)
            self.redis_client.setex(key, self.retention_seconds, serialized)
            
            # Also store in sorted set for time-based queries
            timeline_key = self._get_list_key(agent_name, symbol)
            score = timestamp.timestamp()  # Use timestamp as score for sorting
            self.redis_client.zadd(timeline_key, {key: score})
            
            # Set TTL on sorted set as well
            self.redis_client.expire(timeline_key, self.retention_seconds)
            
            # Clean up old entries (older than 6 hours)
            cutoff_time = datetime.now() - timedelta(seconds=self.retention_seconds)
            cutoff_score = cutoff_time.timestamp()
            self.redis_client.zremrangebyscore(timeline_key, 0, cutoff_score)
            
            return True
        except Exception as e:
            print(f"WARNING: Error storing agent data: {e}")
            return False
    
    def get_agent_data(
        self,
        agent_name: str,
        symbol: str,
        hours: float = 6.0,
        limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve agent data from the past N hours
        
        Args:
            agent_name: Name of the agent
            symbol: Symbol to retrieve
            hours: Number of hours to look back (default: 6)
            limit: Maximum number of records to return (None = all)
        
        Returns:
            List of data dictionaries, sorted by timestamp (oldest first)
        """
        if not self.redis_available:
            return []
        
        try:
            timeline_key = self._get_list_key(agent_name, symbol)
            
            # Calculate time range
            cutoff_time = datetime.now() - timedelta(hours=hours)
            cutoff_score = cutoff_time.timestamp()
            now_score = datetime.now().timestamp()
            
            # Get keys in time range
            keys = self.redis_client.zrangebyscore(
                timeline_key,
                min=cutoff_score,
                max=now_score,
                withscores=False
            )
            
            if limit:
                keys = keys[-limit:]  # Get most recent N
            
            # Retrieve data for each key
            results = []
            for key_bytes in keys:
                key = key_bytes.decode('utf-8') if isinstance(key_bytes, bytes) else key_bytes
                data_bytes = self.redis_client.get(key)
                
                if data_bytes:
                    try:
                        data = pickle.loads(data_bytes)
                    except:
                        data = json.loads(data_bytes.decode('utf-8'))
                    
                    # Add timestamp from key if not present
                    if 'timestamp' not in data:
                        # Extract timestamp from key
                        parts = key.split(':')
                        if len(parts) >= 4:
                            ts_str = parts[-1]
                            try:
                                data['timestamp'] = datetime.strptime(ts_str, "%Y%m%d%H%M%S").isoformat()
                            except:
                                pass
                    
                    results.append(data)
            
            # Sort by timestamp (oldest first)
            results.sort(key=lambda x: x.get('timestamp', ''))
            
            return results
        except Exception as e:
            print(f"WARNING: Error retrieving agent data: {e}")
            return []
    
    def get_latest_agent_data(
        self,
        agent_name: str,
        symbol: str
    ) -> Optional[Dict[str, Any]]:
        """Get the most recent data for an agent"""
        results = self.get_agent_data(agent_name, symbol, hours=6.0, limit=1)
        return results[-1] if results else None
    
    def get_all_agents_data(
        self,
        symbol: str,
        hours: float = 6.0
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Get data from all agents for a symbol
        
        Returns:
            Dictionary mapping agent names to their data lists
        """
        agents = ['market', 'onchain', 'news', 'trading']
        result = {}
        
        for agent_name in agents:
            result[agent_name] = self.get_agent_data(agent_name, symbol, hours=hours)
        
        return result
    
    def get_data_summary(
        self,
        symbol: str,
        hours: float = 6.0
    ) -> Dict[str, Any]:
        """Get summary of all agent data for a symbol"""
        all_data = self.get_all_agents_data(symbol, hours=hours)
        
        summary = {
            'symbol': symbol,
            'time_range_hours': hours,
            'timestamp': datetime.now().isoformat(),
            'agents': {}
        }
        
        for agent_name, data_list in all_data.items():
            summary['agents'][agent_name] = {
                'count': len(data_list),
                'latest': data_list[-1] if data_list else None,
                'oldest_timestamp': data_list[0].get('timestamp') if data_list else None,
                'newest_timestamp': data_list[-1].get('timestamp') if data_list else None
            }
        
        return summary
    
    def cleanup_old_data(self, hours: float = 6.0):
        """Manually cleanup data older than specified hours"""
        if not self.redis_available:
            return
        
        try:
            cutoff_time = datetime.now() - timedelta(hours=hours)
            cutoff_score = cutoff_time.timestamp()
            
            # Find all timeline keys
            pattern = f"{self.key_prefix}:*:timeline"
            timeline_keys = self.redis_client.keys(pattern)
            
            for timeline_key in timeline_keys:
                # Remove old entries
                removed = self.redis_client.zremrangebyscore(
                    timeline_key.decode('utf-8') if isinstance(timeline_key, bytes) else timeline_key,
                    0,
                    cutoff_score
                )
                if removed > 0:
                    print(f"Cleaned up {removed} old entries from {timeline_key}")
        except Exception as e:
            print(f"WARNING: Error cleaning up old data: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about stored data"""
        if not self.redis_available:
            return {'redis_available': False}
        
        try:
            pattern = f"{self.key_prefix}:*:timeline"
            timeline_keys = self.redis_client.keys(pattern)
            
            stats = {
                'redis_available': True,
                'total_timelines': len(timeline_keys),
                'timelines': {}
            }
            
            for timeline_key in timeline_keys:
                key_str = timeline_key.decode('utf-8') if isinstance(timeline_key, bytes) else timeline_key
                count = self.redis_client.zcard(key_str)
                stats['timelines'][key_str] = count
            
            return stats
        except Exception as e:
            return {'redis_available': True, 'error': str(e)}


# Global instance
_agent_data_store: Optional[AgentDataStore] = None

def get_agent_data_store() -> AgentDataStore:
    """Get or create the global AgentDataStore instance"""
    global _agent_data_store
    if _agent_data_store is None:
        _agent_data_store = AgentDataStore()
    return _agent_data_store




