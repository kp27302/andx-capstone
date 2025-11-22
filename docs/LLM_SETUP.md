# Local LLM Setup Guide

This guide explains how to use local LLM models for faster inference without API calls.

## Available Models

The following models are available in `/home/ubuntu/Xore/backend/llm-models/`:

1. **Llama-2-7b-chat-hf** (43GB)
   - Use case: General chat, conversational AI
   - Best for: Chatbot interface, general queries
   - Model name: `llama2-7b-chat`

2. **DeepSeek-R1-Distill-Llama-8B** (30GB)
   - Use case: Reasoning, analysis
   - Best for: Trading analysis, complex reasoning
   - Model name: `deepseek-r1-8b`

3. **Qwen2.5-32B-Instruct** (184GB)
   - Use case: Instruction following, complex tasks
   - Best for: Advanced analysis, detailed responses
   - Model name: `qwen2.5-32b`

4. **FinBERT** (1.3GB)
   - Use case: Sentiment analysis
   - Best for: News sentiment, market sentiment
   - Model name: `finbert`

5. **FinGPT-Forecaster** (154MB)
   - Use case: Financial forecasting
   - Best for: Price predictions, market forecasting
   - Model name: `fingpt-forecaster_dow30_llama2-7b_lora`

## Configuration

### Environment Variables

Set these in your `.env` file:

```bash
# Enable local LLM (default: true)
USE_LOCAL_LLM=true

# Select default model
LOCAL_LLM_MODEL=llama2-7b-chat

# Model assignments by use case
CHAT_MODEL=llama2-7b-chat
REASONING_MODEL=deepseek-r1-8b
INSTRUCTION_MODEL=qwen2.5-32b
SENTIMENT_MODEL=finbert
TRADING_MODEL=deepseek-r1-8b
ANALYSIS_MODEL=qwen2.5-32b

# Performance settings
ENABLE_QUANTIZATION=true
USE_8BIT=true
USE_4BIT=false  # Only for large models like Qwen 32B

# Generation settings
LLM_TEMPERATURE=0.7
LLM_MAX_TOKENS=2048

# Fallback to OpenAI if local fails
FALLBACK_TO_OPENAI=true
OPENAI_API_KEY=your-key-here  # Only needed if fallback is enabled
```

## Usage

### In Code

```python
from app.utils.local_llm_manager import get_local_llm_manager

manager = get_local_llm_manager()

# Generate text
response = manager.generate(
    model_name="llama2-7b-chat",
    prompt="What is Bitcoin?",
    max_tokens=200,
    temperature=0.7
)

# Chat interface
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello!"}
]
response = manager.chat(
    model_name="llama2-7b-chat",
    messages=messages
)
```

### With LangChain

The local LLM is automatically used in `agent_config.py` when `USE_LOCAL_LLM=true`.

### In Chat Endpoint

The chat endpoint automatically uses local models via `DeepSeekR1Client`.

## Performance Tips

1. **Use Quantization**: Enable 8-bit quantization for faster inference and lower memory usage
2. **Model Selection**: Use smaller models (Llama-2-7B) for chat, larger models (Qwen-32B) only when needed
3. **GPU Memory**: Ensure sufficient GPU memory for larger models
4. **Model Caching**: Models are cached in memory after first load

## Testing

Run the test script:

```bash
cd /home/ubuntu/Xore/backend
python scripts/test_local_llm.py
```

## Troubleshooting

### Out of Memory Errors

- Use smaller models (Llama-2-7B instead of Qwen-32B)
- Enable quantization (8-bit or 4-bit)
- Reduce `max_tokens` parameter

### Slow Inference

- Ensure GPU is available: `nvidia-smi`
- Use quantization
- Use smaller models for faster responses

### Model Not Found

- Check model path in `llm-models/` directory
- Verify model files are complete
- Check `available_models` in manager

## Model Recommendations by Use Case

| Use Case | Recommended Model | Reason |
|----------|------------------|--------|
| Chatbot UI | `llama2-7b-chat` | Fast, good quality, balanced |
| Trading Analysis | `deepseek-r1-8b` | Better reasoning, analysis |
| Complex Instructions | `qwen2.5-32b` | Best quality, detailed responses |
| Sentiment Analysis | `finbert` | Specialized for sentiment |
| Quick Responses | `llama2-7b-chat` | Fastest inference |

## Switching Models

To switch models, update your `.env`:

```bash
# For faster chat responses
LOCAL_LLM_MODEL=llama2-7b-chat

# For better analysis
LOCAL_LLM_MODEL=deepseek-r1-8b

# For best quality (slower)
LOCAL_LLM_MODEL=qwen2.5-32b
```

Then restart the server.

