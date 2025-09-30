import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from ..config import settings

_tokenizer = None
_model = None

def _ensure():
    global _tokenizer, _model
    if _model is not None:
        return
    _tokenizer = AutoTokenizer.from_pretrained(settings.FINBERT_MODEL_ID)
    _model = AutoModelForSequenceClassification.from_pretrained(
        settings.FINBERT_MODEL_ID, torch_dtype="auto", device_map="auto"
    )

def score(text: str) -> float:
    _ensure()
    inputs = _tokenizer(text[:2048], truncation=True, return_tensors="pt").to(_model.device)
    with torch.no_grad():
        logits = _model(**inputs).logits[0]
    probs = torch.softmax(logits, dim=-1).tolist()
    neg, neu, pos = probs  # ProsusAI/finbert label order
    return float(pos - neg)  # map to [-1, 1]
