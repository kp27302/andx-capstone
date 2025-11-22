"""Base TOON token class"""
from abc import ABC, abstractmethod
from typing import Dict, Any
from datetime import datetime
from app.utils.toon_encoder import TOONEncoder

class BaseToken(ABC):
    """Base class for all agent tokens in TOON format"""
    
    def __init__(self, agent_name: str, timestamp: datetime = None):
        self.agent_name = agent_name
        self.timestamp = timestamp or datetime.now()
        self.data = {}
    
    @abstractmethod
    def to_dict(self) -> Dict[str, Any]:
        """Convert token to dictionary"""
        pass
    
    def to_toon(self) -> str:
        """Convert token to TOON format string"""
        data_dict = self.to_dict()
        return TOONEncoder.encode(data_dict, name=f"{self.agent_name}Token")
    
    def to_json(self) -> str:
        """Convert token to JSON string"""
        import json
        return json.dumps(self.to_dict(), default=str, indent=2)
    
    def __str__(self) -> str:
        return self.to_toon()
    
    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(agent={self.agent_name}, timestamp={self.timestamp})>"

