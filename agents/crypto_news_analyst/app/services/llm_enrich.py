import json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from ..config import settings

_primary_tok = None; _primary = None
_secondary_tok = None; _secondary = None

SYSTEM = (
  "You are a crypto news analyst. Return STRICT JSON with keys: "
  "sentiment:{score,confidence}, topics:[{label,weight}], "
  "entities:[{name,type,salience,linked_tickers}], impact_notes, "
  "novelty:{is_novel,cluster_id,similarity_max}, "
  "reliability_flags:{claims_cited,sensational_terms,hedging}. "
  "No text outside JSON."
)

def _dtype(s: str):
    s = s.lower()
    return "auto" if s == "auto" else getattr(torch, s, "auto")

def _load(model_id: str):
    kw = {"use_fast": True}
    if settings.HF_TOKEN:
        kw["token"] = settings.HF_TOKEN
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, **kw)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=_dtype(settings.TORCH_DTYPE),
        device_map=settings.DEVICE_MAP,
        token=settings.HF_TOKEN
    )
    return tok, mdl

def _ensure_primary():
    global _primary_tok, _primary
    if _primary is None:
        _primary_tok, _primary = _load(settings.LLM_PRIMARY_ID)

def _ensure_secondary():
    global _secondary_tok, _secondary
    if _secondary is None:
        _secondary_tok, _secondary = _load(settings.LLM_SECONDARY_ID)

def _chat_prompt(tok, messages):
    if hasattr(tok, "apply_chat_template"):
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # generic fallback
    s = []
    for m in messages: s.append(f"<{m['role']}> {m['content']}")
    s.append("<assistant>")
    return "\n".join(s)

def enrich(title: str, domain: str, source_type: str, published_at: str,
           text: str, sim_scores: list[float], known_tickers: list[str],
           *, deep: bool = False) -> dict:
    if deep and settings.USE_SECONDARY_FOR_BATCH:
        _ensure_secondary(); tok, mdl = _secondary_tok, _secondary
    else:
        _ensure_primary(); tok, mdl = _primary_tok, _primary

    user = (
      f"TITLE: {title}\nSOURCE: {domain} ({source_type})\nPUBLISHED_AT: {published_at}\n"
      f"TEXT: {text[:6000]}\nSIMILARITY_SCORES_LAST_7D: {sim_scores}\n"
      f"KNOWN_TICKERS_IN_TEXT: {known_tickers}\nJSON ONLY:"
    )
    prompt = _chat_prompt(tok, [{"role":"system","content":SYSTEM},{"role":"user","content":user}])
    inputs = tok(prompt, return_tensors="pt").to(mdl.device)
    gen = mdl.generate(
        **inputs,
        max_new_tokens=int(settings.MAX_NEW_TOKENS),
        temperature=float(settings.TEMPERATURE),
        top_p=float(settings.TOP_P),
        do_sample=True,
        pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id
    )
    raw = tok.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    try:
        start, end = raw.find("{"), raw.rfind("}")
        return json.loads(raw[start:end+1]) if start!=-1 and end!=-1 else {}
    except Exception:
        return {}
