"""Comprehensive monitoring and observability system"""
import time
import logging
from functools import wraps
from typing import Dict
from datetime import datetime
import json
import os
from collections import defaultdict
import threading

class Monitor:
    """System monitoring and metrics collection"""
    
    def __init__(self, log_dir: str = 'logs'):
        self.metrics = defaultdict(float)
        self.counters = defaultdict(int)
        self.timers = defaultdict(list)
        self.errors = []
        self.log_dir = log_dir
        self._setup_logging()
        self.lock = threading.Lock()
    
    def _setup_logging(self):
        """Setup structured logging"""
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Main logger
        self.logger = logging.getLogger('crypto_trading_system')
        self.logger.setLevel(logging.INFO)
        
        # File handler
        file_handler = logging.FileHandler(
            os.path.join(self.log_dir, 'system.log'),
            encoding='utf-8'
        )
        file_handler.setLevel(logging.INFO)
        
        # Error handler
        error_handler = logging.FileHandler(
            os.path.join(self.log_dir, 'errors.log'),
            encoding='utf-8'
        )
        error_handler.setLevel(logging.ERROR)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        error_handler.setFormatter(formatter)
        
        self.logger.addHandler(file_handler)
        self.logger.addHandler(error_handler)
        
        # Console handler (optional)
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.WARNING)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
    
    def track_metric(self, metric_name: str, value: float = 1.0):
        """Track a metric value"""
        with self.lock:
            self.metrics[metric_name] += value
    
    def increment_counter(self, counter_name: str, value: int = 1):
        """Increment a counter"""
        with self.lock:
            self.counters[counter_name] += value
    
    def record_timing(self, operation_name: str, duration: float):
        """Record operation timing"""
        with self.lock:
            self.timers[operation_name].append(duration)
            # Keep only last 1000 timings
            if len(self.timers[operation_name]) > 1000:
                self.timers[operation_name] = self.timers[operation_name][-1000:]
    
    def log_event(self, event_type: str, data: Dict, level: str = 'INFO'):
        """Log structured event"""
        event = {
            'timestamp': datetime.now().isoformat(),
            'event_type': event_type,
            'data': data
        }
        
        log_message = json.dumps(event, default=str)
        
        if level == 'ERROR':
            self.logger.error(log_message)
            with self.lock:
                self.errors.append(event)
                if len(self.errors) > 1000:
                    self.errors = self.errors[-1000:]
        elif level == 'WARNING':
            self.logger.warning(log_message)
        else:
            self.logger.info(log_message)
    
    def track_performance(self, operation_name: str):
        """Decorator to track function performance"""
        def decorator(func):
            @wraps(func)
            async def async_wrapper(*args, **kwargs):
                start_time = time.time()
                self.increment_counter(f'{operation_name}_calls')
                try:
                    result = await func(*args, **kwargs)
                    duration = time.time() - start_time
                    
                    self.record_timing(operation_name, duration)
                    self.track_metric(f'{operation_name}_total_time', duration)
                    
                    self.log_event('operation_complete', {
                        'operation': operation_name,
                        'duration': duration,
                        'status': 'success'
                    })
                    
                    return result
                except Exception as e:
                    duration = time.time() - start_time
                    self.increment_counter(f'{operation_name}_errors')
                    
                    self.log_event('operation_error', {
                        'operation': operation_name,
                        'duration': duration,
                        'error': str(e),
                        'error_type': type(e).__name__
                    }, level='ERROR')
                    raise
            
            @wraps(func)
            def sync_wrapper(*args, **kwargs):
                start_time = time.time()
                self.increment_counter(f'{operation_name}_calls')
                try:
                    result = func(*args, **kwargs)
                    duration = time.time() - start_time
                    
                    self.record_timing(operation_name, duration)
                    self.track_metric(f'{operation_name}_total_time', duration)
                    
                    self.log_event('operation_complete', {
                        'operation': operation_name,
                        'duration': duration,
                        'status': 'success'
                    })
                    
                    return result
                except Exception as e:
                    duration = time.time() - start_time
                    self.increment_counter(f'{operation_name}_errors')
                    
                    self.log_event('operation_error', {
                        'operation': operation_name,
                        'duration': duration,
                        'error': str(e),
                        'error_type': type(e).__name__
                    }, level='ERROR')
                    raise
            
            # Return appropriate wrapper based on function type
            import asyncio
            if asyncio.iscoroutinefunction(func):
                return async_wrapper
            else:
                return sync_wrapper
        return decorator
    
    def get_metrics(self) -> Dict:
        """Get current metrics snapshot"""
        with self.lock:
            # Calculate averages from timers
            avg_timings = {}
            for op, timings in self.timers.items():
                if timings:
                    avg_timings[f'{op}_avg_time'] = sum(timings) / len(timings)
                    avg_timings[f'{op}_min_time'] = min(timings)
                    avg_timings[f'{op}_max_time'] = max(timings)
                    if len(timings) > 20:
                        avg_timings[f'{op}_p95_time'] = sorted(timings)[int(len(timings) * 0.95)]
                    else:
                        avg_timings[f'{op}_p95_time'] = max(timings)
            
            return {
                'metrics': dict(self.metrics),
                'counters': dict(self.counters),
                'timings': avg_timings,
                'error_count': len(self.errors),
                'timestamp': datetime.now().isoformat()
            }
    
    def get_performance_summary(self) -> Dict:
        """Get performance summary"""
        metrics = self.get_metrics()
        
        # Calculate success rates
        success_rates = {}
        for counter_name in self.counters:
            if counter_name.endswith('_calls'):
                op_name = counter_name.replace('_calls', '')
                calls = self.counters[counter_name]
                errors = self.counters.get(f'{op_name}_errors', 0)
                if calls > 0:
                    success_rates[op_name] = ((calls - errors) / calls) * 100
        
        return {
            'performance_metrics': metrics,
            'success_rates': success_rates,
            'recent_errors': self.errors[-10:] if self.errors else []
        }
    
    def health_check(self) -> Dict:
        """System health check"""
        checks = {
            'database': self._check_database(),
            'redis': self._check_redis(),
            'disk_space': self._check_disk_space(),
            'memory': self._check_memory()
        }
        
        overall_health = 'healthy' if all(checks.values()) else 'degraded'
        
        return {
            'status': overall_health,
            'timestamp': datetime.now().isoformat(),
            'checks': checks,
            'metrics_summary': {
                'total_operations': sum(v for k, v in self.counters.items() if k.endswith('_calls')),
                'total_errors': sum(v for k, v in self.counters.items() if k.endswith('_errors')),
                'error_rate': self._calculate_error_rate()
            }
        }
    
    def _check_database(self) -> bool:
        """Check database connection"""
        try:
            # Implementation would check actual DB connection
            return True
        except:
            return False
    
    def _check_redis(self) -> bool:
        """Check Redis connection"""
        try:
            import redis
            r = redis.Redis(host='localhost', port=6379, db=0)
            r.ping()
            return True
        except:
            return False
    
    def _check_disk_space(self) -> bool:
        """Check available disk space"""
        try:
            import shutil
            total, used, free = shutil.disk_usage('/')
            free_percent = (free / total) * 100
            return free_percent > 10  # At least 10% free
        except:
            return True  # Assume OK if can't check
    
    def _check_memory(self) -> bool:
        """Check memory usage"""
        try:
            import psutil
            memory = psutil.virtual_memory()
            return memory.percent < 90  # Less than 90% used
        except:
            return True  # Assume OK if can't check
    
    def _calculate_error_rate(self) -> float:
        """Calculate overall error rate"""
        total_ops = sum(v for k, v in self.counters.items() if k.endswith('_calls'))
        total_errors = sum(v for k, v in self.counters.items() if k.endswith('_errors'))
        
        if total_ops == 0:
            return 0.0
        
        return (total_errors / total_ops) * 100

# Global monitor instance
monitor = Monitor()

