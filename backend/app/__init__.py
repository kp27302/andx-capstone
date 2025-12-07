"""Crypto GRU Trading Agent Application"""
__version__ = "0.1.0"

# Fix HuggingFace cache permissions (Global fix)
# This must run before any other imports that might use transformers/vllm
import os
from pathlib import Path

hf_home = os.environ.get("HF_HOME", "")
if not hf_home or not os.access(hf_home, os.W_OK) or not os.path.exists(hf_home):
    # If path doesn't exist, check if parent is writable
    if not os.path.exists(hf_home) and os.access(os.path.dirname(hf_home), os.W_OK):
        pass # Path doesn't exist but we can create it
    else:
        os.environ["HF_HOME"] = str(Path.home() / ".cache" / "huggingface")

hf_modules = os.environ.get("HF_MODULES_CACHE", "")
if not hf_modules or not os.access(hf_modules, os.W_OK) or not os.path.exists(hf_modules):
     # If path doesn't exist, check if parent is writable
    if not os.path.exists(hf_modules) and os.access(os.path.dirname(hf_modules), os.W_OK):
        pass
    else:
        os.environ["HF_MODULES_CACHE"] = str(Path.home() / ".cache" / "huggingface" / "modules")

# Ensure directories exist
try:
    Path(os.environ["HF_HOME"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["HF_MODULES_CACHE"]).mkdir(parents=True, exist_ok=True)
except Exception as e:
    print(f"WARNING: Failed to create HF cache directories: {e}")

