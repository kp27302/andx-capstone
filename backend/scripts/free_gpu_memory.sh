#!/bin/bash
# GPU Memory Cleanup Script
# Frees GPU memory before server startup

echo "🧹 Freeing GPU memory..."

# Set PyTorch CUDA allocation config for better memory management
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Check if nvidia-smi is available
if ! command -v nvidia-smi &> /dev/null; then
    echo "⚠️  nvidia-smi not found. Skipping GPU cleanup."
    exit 0
fi

# Get GPU memory info
GPU_INFO=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null)
if [ -z "$GPU_INFO" ]; then
    echo "⚠️  Could not query GPU. Skipping cleanup."
    exit 0
fi

USED=$(echo $GPU_INFO | cut -d',' -f1 | tr -d ' ')
TOTAL=$(echo $GPU_INFO | cut -d',' -f2 | tr -d ' ')
FREE=$((TOTAL - USED))
FREE_GB=$((FREE / 1024))

echo "   GPU Memory: ${USED}MB / ${TOTAL}MB used (${FREE_GB}GB free)"

# Check if we have enough free memory
MIN_FREE_GB=10
if [ $FREE_GB -lt $MIN_FREE_GB ]; then
    echo "   ⚠️  Low GPU memory (${FREE_GB}GB free, recommended: ${MIN_FREE_GB}GB)"
    echo "   Clearing CUDA cache..."
    
    # Try to clear CUDA cache using Python
    python3 -c "
import torch
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    print('   ✅ CUDA cache cleared')
else:
    print('   ⚠️  CUDA not available')
" 2>/dev/null || echo "   ⚠️  Could not clear CUDA cache"
else
    echo "   ✅ Sufficient GPU memory available"
fi

# List processes using GPU (informational)
echo ""
echo "   GPU Processes:"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | head -5 || echo "   (none or unable to query)"

echo "✅ GPU memory check complete"

