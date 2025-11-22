"""Async task queue for parallel processing"""
from typing import Dict, Any, Callable
import asyncio
from datetime import datetime
import uuid

class TaskQueue:
    """Simple async task queue for parallel agent execution"""
    
    def __init__(self):
        self.tasks = {}
        self.results = {}
    
    async def enqueue(self, task_name: str, task_data: Dict) -> str:
        """Enqueue a task and return task ID"""
        task_id = str(uuid.uuid4())
        self.tasks[task_id] = {
            'name': task_name,
            'data': task_data,
            'status': 'pending',
            'created_at': datetime.now()
        }
        return task_id
    
    async def execute_parallel(self, tasks: Dict[str, Dict]) -> Dict[str, Any]:
        """Execute multiple tasks in parallel"""
        task_coroutines = []
        task_ids = []
        
        for task_name, task_data in tasks.items():
            task_id = await self.enqueue(task_name, task_data)
            task_ids.append((task_id, task_name))
            # Create coroutine for task execution
            task_coroutines.append(self._execute_task(task_id, task_name, task_data))
        
        # Execute all tasks in parallel
        results = await asyncio.gather(*task_coroutines, return_exceptions=True)
        
        # Combine results
        result_dict = {}
        for (task_id, task_name), result in zip(task_ids, results):
            if isinstance(result, Exception):
                result_dict[task_name] = {'error': str(result)}
            else:
                result_dict[task_name] = result
        
        return result_dict
    
    async def _execute_task(self, task_id: str, task_name: str, task_data: Dict) -> Any:
        """Execute a single task"""
        try:
            self.tasks[task_id]['status'] = 'running'
            
            # Route to appropriate handler
            if task_name == 'market_agent':
                from app.agents.market_agent import MarketAgent
                agent = MarketAgent()
                result = agent.collect_and_process_data(**task_data)
                return result.to_dict() if hasattr(result, 'to_dict') else result
            
            elif task_name == 'onchain_agent':
                from app.agents.onchain_agent import OnChainAgent
                agent = OnChainAgent()
                result = agent.collect_onchain_data(**task_data)
                return result.to_dict() if hasattr(result, 'to_dict') else result
            
            elif task_name == 'news_agent':
                from app.agents.news_agent import NewsAgent
                agent = NewsAgent()
                result = agent.collect_and_analyze_news(**task_data)
                return result.to_dict() if hasattr(result, 'to_dict') else result
            
            else:
                raise ValueError(f"Unknown task: {task_name}")
        
        except Exception as e:
            self.tasks[task_id]['status'] = 'failed'
            self.tasks[task_id]['error'] = str(e)
            raise
        finally:
            self.tasks[task_id]['status'] = 'completed'
            self.tasks[task_id]['completed_at'] = datetime.now()
    
    def get_task_status(self, task_id: str) -> Dict:
        """Get status of a task"""
        return self.tasks.get(task_id, {})

