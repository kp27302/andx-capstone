import hashlib
def url_id(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()
