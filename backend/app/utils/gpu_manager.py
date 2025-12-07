"""GPU Memory Management Utilities"""
import os
import subprocess
import torch
from typing import Dict, Optional, List
import logging

logger = logging.getLogger(__name__)

class GPUMemoryManager:
    """Manage GPU memory for model loading"""
    
    @staticmethod
    def get_gpu_memory_info() -> Dict[str, int]:
        """Get current GPU memory usage"""
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                used, total = map(int, result.stdout.strip().split(', '))
                return {
                    'used_mb': used,
                    'total_mb': total,
                    'free_mb': total - used,
                    'used_percent': (used / total) * 100
                }
        except Exception as e:
            logger.warning(f"Could not get GPU memory info: {e}")
        
        return {'used_mb': 0, 'total_mb': 0, 'free_mb': 0, 'used_percent': 0}
    
    @staticmethod
    def clear_cuda_cache() -> bool:
        """Clear PyTorch CUDA cache"""
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                logger.info(" CUDA cache cleared")
                return True
        except Exception as e:
            logger.warning(f"Could not clear CUDA cache: {e}")
        return False
    
    @staticmethod
    def get_gpu_processes() -> List[Dict]:
        """Get list of processes using GPU"""
        processes = []
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                for line in result.stdout.strip().split('\n'):
                    if line.strip():
                        parts = line.split(', ')
                        if len(parts) >= 3:
                            processes.append({
                                'pid': int(parts[0]),
                                'name': parts[1],
                                'memory_mb': int(parts[2].replace(' MiB', ''))
                            })
        except Exception as e:
            logger.warning(f"Could not get GPU processes: {e}")
        return processes
    
    @staticmethod
    def free_gpu_memory(clear_cache: bool = True, min_free_gb: float = 10.0) -> Dict:
        """Free GPU memory before model loading"""
        info = GPUMemoryManager.get_gpu_memory_info()
        result = {
            'before': info.copy(),
            'cache_cleared': False,
            'free_gb': info['free_mb'] / 1024,
            'sufficient': (info['free_mb'] / 1024) >= min_free_gb
        }
        
        if clear_cache:
            result['cache_cleared'] = GPUMemoryManager.clear_cuda_cache()
            # Get updated info after clearing cache
            info = GPUMemoryManager.get_gpu_memory_info()
            result['after'] = info.copy()
            result['free_gb'] = info['free_mb'] / 1024
        
        if not result['sufficient']:
            logger.warning(
                f"WARNING:  Low GPU memory: {result['free_gb']:.1f}GB free "
                f"(recommended: {min_free_gb}GB)"
            )
        
        return result

