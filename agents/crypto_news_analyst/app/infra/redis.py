import redis
from ..config import settings
r = redis.from_url(settings.REDIS_URL)
